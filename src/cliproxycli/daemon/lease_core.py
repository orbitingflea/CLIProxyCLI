"""Thin Python bridge and SQLite store for the proven lease table."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import NamedTuple, cast

from cliproxycli.model import ForcedSwitch, ForcedSwitchReason, Lease
from cliproxycli.programs import Resident

type LeaseKey = tuple[str, str]

LEASE_TABLE_FILENAME = "leases.sqlite"
_LEASE_FIELDS = frozenset(field.name for field in fields(Lease))

_SCHEMA = """
create table if not exists sessions (
    client text not null,
    lease_id text not null,
    epoch text not null,
    seq text not null,
    expires_ns text not null,
    leave_by_ns text not null,
    ended_at real,
    lease text not null,
    leave_reason text not null default '',
    primary key (client, lease_id)
) without rowid;
create table if not exists epochs (last text not null);
"""


class Record(NamedTuple):
    """What the table holds for one session. Times are whole nanoseconds."""

    epoch: int
    seq: int
    expires: int | None = None
    leave_by: int | None = None
    leave_reason: ForcedSwitchReason | None = None

    @property
    def leave_by_s(self) -> float | None:
        return None if self.leave_by is None else self.leave_by / 1e9


class Offer(NamedTuple):
    """A lease that an acquire asks for."""

    epoch: int
    seq: int
    expires_at: float
    fits: bool
    has_room: bool


class Visit(NamedTuple):
    """A use of a lease at `now`."""

    epoch: int
    now: float


class SwitchAsk(NamedTuple):
    """A forced-switch evaluation against a live lease."""

    reason: ForcedSwitchReason | None
    grace_s: float


class SwitchOutcome(NamedTuple):
    """Effective switch reason, deadline, new log ID (if any), and end flag."""

    reason: ForcedSwitchReason | None
    deadline_at: float | None
    log_id: int | None
    over: bool


class PendingWake(NamedTuple):
    """One proxy tunnel wake obligation held by the proven core."""

    client_name: str
    lease_id: str
    lease_epoch: int
    ver: int


class Standing(NamedTuple):
    """Whether a lease goes on, must leave, or is over, and until when."""

    kind: str
    until: float

    @property
    def over(self) -> bool:
        return self.kind == "over"


class LeaseCore:
    """Asks the proven table, and keeps a copy of its records to save and to read."""

    def __init__(self, program: Resident, clock: Callable[[], float]) -> None:
        self._program = program
        self._clock = clock
        self.last = 0
        self.records: dict[LeaseKey, Record] = {}
        self.ended: dict[LeaseKey, float] = {}
        self.dirty: set[LeaseKey] = set()
        self.pending_logs: dict[int, str] = {}
        self.log_acker: Callable[[int], None] | None = None
        self._wake_only_logs: set[int] = set()
        self._dispatch_logs: dict[int, tuple[ForcedSwitch, list[int]]] = {}

    def start(
        self,
        records: Mapping[LeaseKey, Record],
        ended: Mapping[LeaseKey, float],
        last: int,
    ) -> None:
        """Start with the saved `records`. Later grants use epochs above `last`."""
        for key, record in records.items():
            words = tuple("" if value is None else str(value) for value in record)
            self._ask("lease_load", _key(key), *words)
        self._ask("lease_start", str(last))
        self.last = last
        self.records = dict(records)
        self.ended = dict(ended)
        self.pending_logs.clear()
        self._wake_only_logs.clear()
        self._dispatch_logs.clear()

    def begin(self, key: LeaseKey, seq: int) -> int | None:
        """Return a new epoch for an acquire, or None if `seq` is not new."""
        kind, epoch = self._step(key, "lease_begin", str(seq))
        if kind != "begun":
            return None
        self.last = int(epoch)
        return self.last

    def grant(self, key: LeaseKey, offer: Offer) -> float | None:
        """Make `offer` the lease of the session, and return when it ends."""
        words = (
            str(offer.epoch),
            str(offer.seq),
            _nanos(offer.expires_at),
            _flag(offer.fits),
            _flag(offer.has_room),
        )
        kind, until = self._step(key, "lease_grant", *words)
        return int(until) / 1e9 if kind == "goes" else None

    def renew(self, key: LeaseKey, visit: Visit, expires_at: float) -> Standing:
        """Extend the lease to `expires_at` if not in switch grace."""
        return self._visit(key, "lease_renew", visit, _nanos(expires_at))

    def serve(self, key: LeaseKey, visit: Visit) -> Standing:
        """Return whether the lease may be used now."""
        return self._visit(key, "lease_serve", visit)

    def switch(self, key: LeaseKey, visit: Visit, ask: SwitchAsk) -> SwitchOutcome:
        """Apply a forced switch and return reason, deadline, log ID, and end flag."""
        words = (
            str(visit.epoch),
            ask.reason or "",
            _nanos(ask.grace_s),
        )
        parts = self._ask("lease_switch", _key(key), *words, now=visit.now).split("\t")
        kind = parts[0]
        if kind == "over":
            self._apply_record(key, parts[2:])
            return SwitchOutcome(None, None, None, True)
        if kind == "noswitch":
            self._apply_record(key, parts[2:])
            return SwitchOutcome(None, None, None, False)
        _, why_word, dl_word, id_word, over_word, *fields = parts
        self._apply_record(key, fields)
        dl = int(dl_word) / 1e9 if dl_word else None
        log_id = int(id_word) if id_word else None
        return SwitchOutcome(
            cast(ForcedSwitchReason, why_word), dl, log_id, over_word == "1"
        )

    def end(
        self,
        key: LeaseKey,
        epoch: int,
        reason: ForcedSwitchReason | None = None,
    ) -> int | None:
        """End the lease `epoch` for good; return new log ID when `reason` emits."""
        _, log_id = self._step(key, "lease_end", str(epoch), reason or "")
        return int(log_id) if log_id else None

    def forget_ended(self, before: float) -> None:
        """Forget the sessions whose last lease ended before `before`."""
        for key in [key for key, at in self.ended.items() if at < before]:
            self._step(key, "lease_forget")

    def pending_wakes(self) -> list[PendingWake]:
        """Return all pending proxy tunnel wake obligations from the proven core."""
        raw = self._ask("lease_wakes")
        if not raw:
            return []
        parts = raw.split("\t")
        wakes: list[PendingWake] = []
        for idx in range(0, len(parts), 3):
            client_name, lease_id = json.loads(parts[idx])
            wakes.append(
                PendingWake(
                    client_name, lease_id, int(parts[idx + 1]), int(parts[idx + 2])
                )
            )
        return wakes

    def ack_wake(self, key: LeaseKey, epoch: int, ver: int) -> bool:
        """Acknowledge a completed tunnel wake at exact version `ver`."""
        return self._ask("lease_ack_wake", _key(key), str(epoch), str(ver)) == "done"

    def ack_log(self, up_to: int) -> bool:
        """Confirm switch logs through `up_to` are stored, then drop their lines."""
        ok = self._ask("lease_ack_log", str(up_to)) == "done"
        if ok:
            for log_id in [lid for lid in self.pending_logs if lid <= up_to]:
                del self.pending_logs[log_id]
        return ok

    def track_log(self, log_id: int, switch: ForcedSwitch | None = None) -> None:
        """Gate `log_id` on tunnel wakes only, or also on `switch` dispatch."""
        if switch is None:
            self._wake_only_logs.add(log_id)
        else:
            entry = self._dispatch_logs.get(id(switch))
            if entry is None:
                self._dispatch_logs[id(switch)] = (switch, [log_id])
            else:
                entry[1].append(log_id)

    def wake_only_logs(self) -> frozenset[int]:
        """Return switch log IDs waiting only for tunnel wakes to finish."""
        return frozenset(self._wake_only_logs)

    def finish_wake_logs(self, log_ids: Collection[int]) -> None:
        """Clear `log_ids` whose tunnel wakes have completed."""
        self._wake_only_logs.difference_update(log_ids)

    def take_dispatched_logs(self, events: Sequence[object]) -> list[int]:
        """Pop and return switch log IDs for `ForcedSwitch` items in `events`."""
        ready: list[int] = []
        for event in events:
            if isinstance(event, ForcedSwitch) and (
                entry := self._dispatch_logs.pop(id(event), None)
            ):
                ready.extend(entry[1])
        return ready

    def drain_tracked_logs(self) -> list[int]:
        """Pop and return every gated switch log ID."""
        ready = list(self._wake_only_logs)
        self._wake_only_logs.clear()
        for _, ids in self._dispatch_logs.values():
            ready.extend(ids)
        self._dispatch_logs.clear()
        return ready

    def _visit(self, key: LeaseKey, verb: str, visit: Visit, *words: str) -> Standing:
        kind, until = self._step(key, verb, str(visit.epoch), *words, now=visit.now)
        return Standing(kind, int(until) / 1e9 if until else 0.0)

    def _step(
        self, key: LeaseKey, verb: str, *words: str, now: float | None = None
    ) -> tuple[str, str]:
        kind, until, *fields = self._ask(verb, _key(key), *words, now=now).split("\t")
        self._apply_record(key, fields)
        return kind, until

    def _apply_record(self, key: LeaseKey, fields: list[str]) -> None:
        record = _record(fields)
        if record != self.records.get(key):
            self.dirty.add(key)
            self.ended.pop(key, None)
            if record is None:
                del self.records[key]
            else:
                self.records[key] = record
                if record.expires is None:
                    self.ended[key] = self._clock()

    def _ask(self, verb: str, *words: str, now: float | None = None) -> str:
        at = max(0.0, self._clock() if now is None else now)
        return self._program.ask("\t".join((verb, repr(at), "0.0", *words)))


def _record(fields: list[str]) -> Record | None:
    if not fields[0]:
        return None
    epoch, seq, expires, leave_by, leave_reason = fields
    return Record(
        int(epoch),
        int(seq),
        int(expires) if expires else None,
        int(leave_by) if leave_by else None,
        cast(ForcedSwitchReason, leave_reason) if leave_reason else None,
    )


def _key(key: LeaseKey) -> str:
    return json.dumps(key)


def _flag(value: bool) -> str:
    return "1" if value else "0"


def _nanos(at: float | None) -> str:
    return "" if at is None else str(int(max(0.0, at) * 1e9))


@dataclass(slots=True)
class HeldLease:
    """A live lease, its login home, and client key mark."""

    lease: Lease
    home: str
    client_mark: str | None = None


class SavedSession(NamedTuple):
    """One row: a live lease, or a session with no live lease since `ended_at`."""

    record: Record
    ended_at: float | None
    held: HeldLease | None


class LeaseTable:
    """Reads and writes the table at `path`."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.touch(mode=0o600)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        try:
            self._db.execute("pragma journal_mode=wal")
            self._db.execute("pragma synchronous=full")
            self._db.executescript(_SCHEMA)
            cols = {
                row[1]
                for row in self._db.execute("pragma table_info(sessions)").fetchall()
            }
            self._has_leave_reason = "leave_reason" in cols
            self._pending_migration: tuple[dict[LeaseKey, SavedSession], int] | None = (
                None
            )
        except BaseException:
            self._db.close()
            raise

    def load(self, now: float) -> tuple[dict[LeaseKey, SavedSession], int]:
        """Return every saved session, and the last epoch that was given out.

        This ends the leases of the removed direct mode at `now`, because their
        clients never got proxy credentials. Deferred schema and row migrations
        are committed by `commit_load` after startup validation succeeds.
        """
        leave_reason_col = (
            "leave_reason" if self._has_leave_reason else "'' as leave_reason"
        )
        with closing(self._db.cursor()) as cur:
            rows = cur.execute(
                "select client, lease_id, epoch, seq, expires_ns, leave_by_ns, "
                f"{leave_reason_col}, ended_at, lease from sessions"
            ).fetchall()
            saved_last = cur.execute("select last from epochs").fetchone()
        last = int(saved_last[0]) if saved_last else 0
        sessions: dict[LeaseKey, SavedSession] = {}
        changed: dict[LeaseKey, SavedSession] = {}
        for row in rows:
            key = (row[0], row[1])
            session = _session(row[2:], now)
            sessions[key] = session
            ended_direct = row[7] is None and not session.held
            migrated_reason = not row[6] and session.record.leave_reason is not None
            if ended_direct or migrated_reason:
                changed[key] = session
        self._pending_migration = (
            (changed, last) if (not self._has_leave_reason or changed) else None
        )
        return sessions, last

    def commit_load(self) -> None:
        """Apply deferred schema upgrade and row migrations after validation."""
        pending = self._pending_migration
        if pending is None:
            return
        changed, last = pending
        with self._db as db, closing(db.cursor()) as cur:
            cur.execute("begin immediate")
            if not self._has_leave_reason:
                cur.execute(
                    "alter table sessions add column "
                    "leave_reason text not null default ''"
                )
            if changed:
                self._write_rows(cur, changed, last)
        self._has_leave_reason = True
        self._pending_migration = None

    def save(self, sessions: Mapping[LeaseKey, SavedSession | None], last: int) -> None:
        """Write the given sessions, and drop those that are None, all or nothing."""
        with self._db as db, closing(db.cursor()) as cur:
            cur.execute("begin immediate")
            self._write_rows(cur, sessions, last)

    def _write_rows(
        self,
        cur: sqlite3.Cursor,
        sessions: Mapping[LeaseKey, SavedSession | None],
        last: int,
    ) -> None:
        for key, session in sessions.items():
            if session is None:
                cur.execute(
                    "delete from sessions where client = ? and lease_id = ?", key
                )
            else:
                cur.execute(
                    "replace into sessions ("
                    "client, lease_id, epoch, seq, expires_ns, leave_by_ns, "
                    "leave_reason, ended_at, lease"
                    ") values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (*key, *_row(session)),
                )
        cur.execute("delete from epochs")
        cur.execute("insert into epochs values (?)", (str(last),))

    def close(self) -> None:
        """Close the table."""
        self._db.close()


def _row(session: SavedSession) -> tuple[str | float | None, ...]:
    held = session.held
    facts = held and {
        "lease": asdict(held.lease),
        "home": held.home,
        "client_mark": held.client_mark,
    }
    rec = session.record
    return (
        str(rec.epoch),
        str(rec.seq),
        "" if rec.expires is None else str(rec.expires),
        "" if rec.leave_by is None else str(rec.leave_by),
        rec.leave_reason or "",
        session.ended_at,
        json.dumps(facts, separators=(",", ":")),
    )


def _session(
    row: tuple[str, str, str, str, str, float | None, str], now: float
) -> SavedSession:
    epoch, seq, expires, leave_by, leave_reason_raw, ended_at, facts = row
    exp = _number(expires)
    by = _number(leave_by)
    leave_reason: ForcedSwitchReason | None = (
        cast(ForcedSwitchReason, leave_reason_raw) if leave_reason_raw else None
    )
    if ended_at is not None:
        rec = Record(int(epoch), int(seq), exp, by, leave_reason)
        return SavedSession(rec, ended_at, None)
    held = json.loads(facts)
    raw_lease = held["lease"]
    if not isinstance(raw_lease, dict):
        raise TypeError("saved lease must be a JSON object")
    if raw_lease.get("proxy_mode") is False:
        return SavedSession(Record(int(epoch), int(seq)), now, None)
    if by is not None and leave_reason is None:
        legacy_reason = held.get("reason")
        if isinstance(legacy_reason, str) and legacy_reason:
            leave_reason = cast(ForcedSwitchReason, legacy_reason)
    record = Record(int(epoch), int(seq), exp, by, leave_reason)
    lease = Lease(**{k: v for k, v in raw_lease.items() if k in _LEASE_FIELDS})
    return SavedSession(
        record,
        None,
        HeldLease(
            lease=lease,
            home=held["home"],
            client_mark=held.get("client_mark"),
        ),
    )


def _number(text: str) -> int | None:
    return int(text) if text else None
