"""Speaks with the account-state program, which keeps what is known."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import replace
from types import MappingProxyType
from typing import Literal, NamedTuple, cast

from cliproxycli.model import AccountHealth, QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.programs import Program

PROGRAM = Program("cliproxycli-account-state", "CLIPROXYCLI_ACCOUNT_STATE_BIN")

type Question = Literal["poll", "login"]
type Reach = Literal["nothing", "windows", "quota", "login", "account"]


class Look(NamedTuple):
    """What a question looks at; `family` names the quota of a probe."""

    reach: Reach = "nothing"
    family: str = ""


class AccountStates(MutableMapping[str, UsageSnapshot]):
    """Reads as one `UsageSnapshot` per account. The caller holds the pool lock.

    Usage and health count for `max_age` seconds. Setting an account starts it
    again from that snapshot alone, as for a new login.
    """

    def __init__(
        self, clock: Callable[[], float], max_age: Callable[[], float]
    ) -> None:
        self._clock = clock
        self._max_age = max_age
        self._program = PROGRAM.start()
        self._blanks: dict[str, UsageSnapshot] = {}

    @property
    def program(self):
        """Shared long-running `account-state` process backing accounts and leases."""
        return self._program

    def check(self) -> None:
        """Raise `ProgramError` if the program, and so what is known, is gone."""
        self._program.check()

    def ticket(self) -> str:
        """Return a ticket for a question that is asked next. Needs no pool lock."""
        return self._ask("ticket")

    def learn(self, snap: UsageSnapshot, ticket: str, look: Look | None = None) -> None:
        """Take in the answer to the question that was asked with `ticket`."""
        reach, family = look or Look()
        aid = _text(snap.account_id)
        self._ask("learn", aid, ticket, reach, _text(family), *_answer(snap))

    def cool_down(self, account_id: str, ticket: str, until: float) -> None:
        """Take in that the request sent with `ticket` was turned away."""
        self._ask("cool_down", _text(account_id), ticket, repr(until))

    def tried(
        self, account_id: str, ticket: str, question: Question, *, worked: bool
    ) -> None:
        """Take in whether the question that was asked with `ticket` worked."""
        outcome = "worked" if worked else "failed"
        self._ask("tried", _text(account_id), ticket, question, outcome)

    def poll_due(self, account_id: str, ttl: float) -> float:
        """Return when to poll next; an answer is good for `ttl` seconds."""
        return float(self._ask("poll_due", _text(account_id), repr(ttl)))

    def login_due(self, account_id: str) -> float:
        """Return the earliest time to refresh the login again."""
        return float(self._ask("login_due", _text(account_id)))

    def offer_token(
        self, account_id: str, ticket: str, *, same: bool = False
    ) -> str | None:
        """Offer the token brought by `ticket`; return its held generation or `None`."""
        kind = "same" if same else "new"
        reply = self._ask("token", _text(account_id), ticket, kind)
        head, _, stamp = reply.partition("\t")
        return stamp if head == "take" and stamp else None

    def holds_token(self, account_id: str, stamp: str) -> bool:
        """Return whether `account_id` still holds the token generation `stamp`."""
        return (
            bool(stamp) and self._ask("holds_token", _text(account_id), stamp) == "yes"
        )

    def cooldown_until(self, account_id: str) -> float | None:
        """Return when the present upstream cooldown ends, if there is one."""
        return _number(self._ask("cooldown", _text(account_id)))

    def for_use(self, account_id: str) -> UsageSnapshot:
        """Return the snapshot with a cooldown as a limit of the account."""
        return self._show("show_for_use", account_id)

    def __getitem__(self, account_id: str) -> UsageSnapshot:
        return self._show("show", account_id)

    def __setitem__(self, account_id: str, snap: UsageSnapshot) -> None:
        self._ask("open", _text(account_id), *_answer(snap))
        self._blanks[account_id] = UsageSnapshot(account_id, snap.provider)

    def __delitem__(self, account_id: str) -> None:
        del self._blanks[account_id]
        self._ask("close", _text(account_id))

    def __contains__(self, account_id: object) -> bool:
        return account_id in self._blanks

    def __iter__(self) -> Iterator[str]:
        return iter(self._blanks)

    def __len__(self) -> int:
        return len(self._blanks)

    def _ask(self, verb: str, *words: str) -> str:
        times = repr(self._clock()), repr(self._max_age())
        return self._program.ask("\t".join((verb, *times, *words)))

    def _show(self, verb: str, account_id: str) -> UsageSnapshot:
        blank = self._blanks[account_id]
        words = iter(self._ask(verb, _text(account_id)).split("\t"))
        health, persistent, detail, read_at = (next(words) for _ in range(4))
        limits: dict[str, float] = {}
        usage: defaultdict[str, dict[str, WindowUsage]] = defaultdict(dict)
        for kind in words:
            family = json.loads(next(words) or '""')
            if kind == "limit":
                limits[family] = float(next(words))
            else:
                window, used, reset = (next(words) for _ in range(3))
                usage[family][window] = WindowUsage(float(used), _number(reset))
        families = {family: QuotaWindows(**use) for family, use in usage.items()}
        return replace(
            blank,
            health=cast(AccountHealth, health),
            read_at=_number(read_at),
            windows=families.pop("", QuotaWindows()),
            families=MappingProxyType(families),
            limited_until=limits.pop("", None),
            family_limited_until=MappingProxyType(limits),
            error_detail=json.loads(detail) if detail else None,
            persistent_error=bool(persistent),
        )


def _text(text: str | None) -> str:
    return json.dumps(text) if text else ""


def _time(at: float | None) -> str:
    return "" if at is None else repr(at)


def _number(text: str) -> float | None:
    return float(text) if text else None


def _answer(snap: UsageSnapshot) -> list[str]:
    persistent = "persistent" if snap.persistent_error else ""
    words = [snap.health, persistent, _text(snap.error_detail), _time(snap.read_at)]
    if snap.limited_until is not None:
        words += "limit", "", _time(snap.limited_until)
    for family, until in snap.family_limited_until.items():
        words += "limit", _text(family), _time(until)
    for family, windows in (("", snap.windows), *snap.families.items()):
        for name in ("five_hour", "seven_day"):
            use: WindowUsage | None = getattr(windows, name)
            if use is not None:
                used = repr(use.used_fraction), _time(use.reset_at)
                words += ("usage", _text(family), name, *used)
    return words
