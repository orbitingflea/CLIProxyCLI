"""Uses reset credits through the proven record of the requests that were sent."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from cliproxycli.programs import Program, ProgramError
from cliproxycli.reset_credits import ConsumeErrorCode, ConsumeOutcome, ConsumeResult

_LOG = logging.getLogger("cliproxycli.reset_claims")

PROGRAM = Program("cliproxycli-reset-claims", "CLIPROXYCLI_RESET_CLAIMS_BIN")

type Reply = Literal["used", "failed", "unknown"]


@dataclass(frozen=True, slots=True)
class Answer:
    """What became of one send, and how to report it; `failed` includes not sent."""

    reply: Reply
    outcome: ConsumeOutcome | None = None
    error: ConsumeErrorCode = "upstream_error"
    credit_id: str | None = None


UNKNOWN = Answer("unknown")
RATE_LIMITED = Answer("failed", error="rate_limited")
NEEDS_LOGIN = Answer("failed", error="needs_login")
FAILED = Answer("failed")

_TEMPORARY_HTTP: frozenset[int] = frozenset({408, 409, 425})


def http_reset_answer(status: int, *, forbidden_needs_login: bool = False) -> Answer:
    """Classify an HTTP error status from a reset-credit request."""
    if status == 429:
        return RATE_LIMITED
    if status == 401 or (status == 403 and forbidden_needs_login):
        return NEEDS_LOGIN
    if 400 <= status < 500 and status not in _TEMPORARY_HTTP:
        return FAILED
    return UNKNOWN


_STATUS: dict[ConsumeErrorCode, int] = {
    "busy": 409,
    "claims_unavailable": 503,
    "cooldown": 409,
    "invalid_credit_id": 400,
    "rate_limited": 429,
}
_FINAL: frozenset[ConsumeErrorCode] = frozenset(
    {"invalid_credit_id", "needs_login", "unconfirmed"}
)


@dataclass(frozen=True, slots=True)
class Ask:
    """One click to use a reset credit of the login `owner`.

    When `workspace` is set, member claims are stored under
    `<provider>:<workspace>/<owner>` (matching the same member's current or
    legacy key and blocked by workspace-only records), while a workspace-only
    click (`owner == workspace`) is blocked by any workspace or member claim
    in that workspace without redeeming shared workspace records.
    """

    account_id: str
    provider: str
    owner: str
    credit_id: str | None
    workspace: str | None = None

    def failed(self, error: ConsumeErrorCode) -> ConsumeResult:
        return failed(self.account_id, self.provider, error, self.credit_id)

    def done(
        self,
        outcome: ConsumeOutcome,
        credit_id: str | None = None,
        *,
        request_id: str | None = None,
        used_by: str | None = None,
    ) -> ConsumeResult:
        return ConsumeResult(
            ok=True,
            account_id=self.account_id,
            provider=self.provider,
            outcome=outcome,
            credit_id=credit_id,
            used_by=used_by,
            request_id=request_id,
        )


def failed(
    account_id: str,
    provider: str,
    error: ConsumeErrorCode,
    credit_id: str | None = None,
) -> ConsumeResult:
    return ConsumeResult(
        ok=False,
        account_id=account_id,
        provider=provider,
        credit_id=credit_id,
        error=error,
        retryable=error not in _FINAL,
        http_status=_STATUS.get(error, 502),
    )


class ResetClaims:
    """Sends a login's next request only after a clear reply to its last one."""

    def __init__(self, state_dir: str) -> None:
        self._file = os.path.join(state_dir, "reset-claims")
        self._lock = threading.RLock()

    def use(self, ask: Ask, send: Callable[[str], Answer]) -> ConsumeResult:
        """Call `send(request_id)` once, unless an earlier request is on record."""
        request_id = str(uuid.uuid4())
        try:
            begun = self._run("begin", *_begin_args(ask, request_id))
        except (OSError, ProgramError) as err:
            _LOG.error("account %s: nothing was sent: %s", ask.account_id, err)
            return ask.failed("claims_unavailable")
        if begun != "sent":
            return self._earlier(ask, begun)
        answer = send(request_id)
        _LOG.info(
            "account %s: reset request %s: %s",
            ask.account_id,
            request_id,
            answer.reply,
        )
        if answer.reply == "unknown":
            return ask.failed("unconfirmed")
        try:
            self._run("tell", request_id, answer.reply)
        except ProgramError as err:
            _LOG.error("account %s: the reply is not saved: %s", ask.account_id, err)
        if answer.outcome is None:
            return ask.failed(answer.error)
        used = answer.reply == "used"
        return ask.done(
            answer.outcome,
            answer.credit_id or ask.credit_id,
            request_id=request_id if used else None,
            used_by=ask.owner if used else None,
        )

    def heard(self, request_id: str) -> None:
        """Let the login use another reset, because the caller got this result."""
        try:
            self._run("tell", request_id, "heard")
        except ProgramError as err:
            _LOG.error("a delivered reset result stays on record: %s", err)

    def _earlier(self, ask: Ask, line: str) -> ConsumeResult:
        parts = line.split("\t")
        if len(parts) != 4:
            _LOG.error(
                "account %s: unexpected reset-claims reply: %r",
                ask.account_id,
                line,
            )
            return ask.failed("claims_unavailable")
        verdict, request_id, _, known = parts
        _LOG.info(
            "account %s: nothing was sent, reset request %s is %s (%s)",
            ask.account_id,
            request_id,
            known,
            verdict,
        )
        if verdict == "redeemable" and known == "used":
            return ask.done("already_redeemed", request_id=request_id)
        if verdict == "blocked" and known in ("open", "used"):
            return ask.failed("unconfirmed")
        _LOG.error(
            "account %s: unexpected reset-claims reply: %r",
            ask.account_id,
            line,
        )
        return ask.failed("claims_unavailable")

    def _run(self, command: str, *words: str) -> str:
        with self._lock:
            return PROGRAM.run(command, self._file, *words).removesuffix("\n")


def _begin_args(ask: Ask, request_id: str) -> tuple[str, ...]:
    if ask.workspace is None:
        owner = f"{ask.provider}:{ask.owner}"
        return (owner, request_id, "--same", owner)
    workspace = f"{ask.provider}:{ask.workspace}"
    member_prefix = f"{workspace}/"
    if ask.owner == ask.workspace:
        return (workspace, request_id, "--block-prefix", member_prefix)
    primary = f"{member_prefix}{ask.owner}"
    legacy = f"{ask.provider}:{ask.owner}"
    return (
        primary,
        request_id,
        "--same",
        primary,
        "--same",
        legacy,
        "--block",
        workspace,
    )
