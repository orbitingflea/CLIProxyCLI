"""Rate-limited Claude reset-credit reads and requests."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial

from cliproxycli.config import DEFAULT_CLAUDE_RESET_CREDITS_CONFIG
from cliproxycli.providers.base import token_hash
from cliproxycli.providers.claude_bun import PreSendError
from cliproxycli.reset_claims import (
    FAILED,
    UNKNOWN,
    Answer,
    Ask,
    ResetClaims,
    failed,
    http_reset_answer,
)
from cliproxycli.reset_credits import (
    ConsumeErrorCode,
    ConsumeResult,
    ResetCreditsSummary,
    parse_claude_reset_credits,
    prune_expired_reset_credits,
    summary_has_expired,
    validate_claude_grant_id,
    validate_claude_org,
)

_LOG = logging.getLogger("cliproxycli.providers.claude_credits")

DEFAULT_API_BASE = "https://api.anthropic.com"
PROGRAM = "cedar_ember"
CREDITS_PATH = "/api/oauth/usage?cedar_ember=1&skip_spend=1"
CLAIM_PATH_TMPL = "/api/organizations/{}/reset_rate_limits"

ASK_MAX_AGE_S = 1800.0
BEGIN_S = 2.0
CLAIM_BEGIN_S = 10.0

_ANSWERS = {
    "reset": Answer("used", "reset"),
    "already_used": Answer("failed", "already_redeemed"),
    "not_limited": Answer("failed", "nothing_to_reset"),
    "ineligible": Answer("failed", "no_credit"),
    "cooldown": Answer("failed", error="cooldown"),
}
_USAGE_FIELDS = (
    "five_hour",
    "seven_day",
    "seven_day_oauth_apps",
    "seven_day_opus",
    "seven_day_sonnet",
    "cinder_cove",
    "wattle_ember",
    "extra_usage",
    "limits",
)

SendFn = Callable[[str, str, str, str | None, float], tuple[int, str]]


def credit_owner(org: str | None, account_uuid: str | None) -> str | None:
    """Return the hashed Claude login, or `None` unless both parts are known."""
    if not org or not validate_claude_org(org) or not account_uuid:
        return None
    try:
        return token_hash(f"{org}/{account_uuid}")
    except UnicodeEncodeError:
        return None


@dataclass(frozen=True, slots=True)
class _ServiceConfig:
    send: SendFn
    read_interval_s: float
    retry_interval_s: float


@dataclass(slots=True)
class _LoginState:
    org: str
    owner: str
    summary: ResetCreditsSummary | None = None
    last_read: tuple[float, bool] | None = None

    def settle(self, result: ConsumeResult) -> None:
        """Take what a new request did off the balance, and let it be read again."""
        self.last_read = None
        credit = result.credit_id if result.ok else None
        if self.summary and credit and result.outcome != "nothing_to_reset":
            used = result.used_by is not None
            self.summary = self.summary.after_claude_claim(credit, used=used)


@dataclass(frozen=True, slots=True)
class ClaudeCreditLogin:
    account: ClaudeCredits
    state: _LoginState
    token: str | None = field(repr=False)
    expires_at: float | None


class ClaudeCredits:
    def __init__(self, account_id: str) -> None:
        self.account_id = account_id
        self.lock = threading.Lock()
        self._worker = threading.Lock()
        self.active: _LoginState | None = None

    @contextmanager
    def operation(self, state: _LoginState) -> Generator[bool, None, None]:
        with self.lock:
            acquired = self.active is state and self._worker.acquire(blocking=False)
        try:
            yield acquired
        finally:
            if acquired:
                self._worker.release()

    def clear(self) -> None:
        with self.lock:
            self.active = None

    def cached(self, now: float) -> ResetCreditsSummary | None:
        with self.lock:
            summary = self.active.summary if self.active else None
            return prune_expired_reset_credits(summary, now)

    def bind(
        self,
        token: str | None,
        expires_at: float | None,
        org: str | None,
        account_uuid: str | None,
    ) -> ClaudeCreditLogin:
        with self.lock:
            owner = credit_owner(org, account_uuid)
            if org is None or owner is None:
                self.active = None
                raise ValueError("missing or invalid Claude login")
            if not self.active or self.active.owner != owner:
                self.active = _LoginState(org, owner)
            return ClaudeCreditLogin(self, self.active, token, expires_at)


class ClaudeResetCreditsService:
    """Thread-safe Claude reset-credit reader and requester."""

    def __init__(
        self,
        send: SendFn,
        clock: Callable[[], float],
        claims: ResetClaims,
        *,
        api_base: str = DEFAULT_API_BASE,
    ) -> None:
        self._clock = clock
        self._claims = claims
        defaults = DEFAULT_CLAUDE_RESET_CREDITS_CONFIG
        self._config = _ServiceConfig(
            send, defaults.read_interval_s, defaults.retry_interval_s
        )
        self._api_base = api_base.rstrip("/")

    def configure(
        self,
        *,
        send: SendFn,
        read_interval_s: float,
        retry_interval_s: float,
    ) -> None:
        """Apply hot-reloaded sender and read/retry throttle intervals."""
        self._config = _ServiceConfig(send, read_interval_s, retry_interval_s)

    def read_credits(
        self,
        login: ClaudeCreditLogin,
        usage_read_at: float | None,
        *,
        force: bool = False,
    ) -> bool:
        """Refresh the bound login and report whether the latest read succeeded."""
        account, state = login.account, login.state
        cfg = self._config
        with account.operation(state) as ready:
            usable = self._usable_token(login)
            if not ready or usable is None:
                return False
            now = self._clock()
            last = state.last_read
            success = bool(last and last[1])
            interval = cfg.read_interval_s if success else cfg.retry_interval_s
            if not force and (
                usage_read_at is None
                or now - usage_read_at > ASK_MAX_AGE_S
                or (
                    last
                    and now - last[0] < interval
                    and not summary_has_expired(state.summary, now)
                )
            ):
                return success
            return self._read(login, usable, cfg.send) is None

    def _read(
        self, login: ClaudeCreditLogin, token: str, send: SendFn
    ) -> ConsumeErrorCode | None:
        account, state = login.account, login.state
        now = self._clock()
        error, summary = self._ask(login, token, now, send)
        ok = error is None
        with account.lock:
            if account.active is not state:
                return "upstream_error"
            state.last_read = (now, ok)
            state.summary = (
                summary if ok else prune_expired_reset_credits(state.summary, now)
            )
        return error

    def claim(self, login: ClaudeCreditLogin, grant_id: str | None) -> ConsumeResult:
        """Use one reset credit of the bound login."""
        account, state = login.account, login.state
        send = self._config.send
        fail = partial(failed, account.account_id, "claude", credit_id=grant_id)
        with account.operation(state) as ready:
            if not ready:
                return fail("busy")
            usable = self._usable_token(login)
            if usable is None:
                return fail("needs_login")
            if grant_id is not None and not validate_claude_grant_id(grant_id):
                return fail("invalid_credit_id")
            error = self._read(login, usable, send)
            if error is not None:
                result = fail(error)
            else:
                result = self._claims.use(
                    Ask(account.account_id, "claude", state.owner, grant_id),
                    partial(self._send_claim, login, usable, grant_id, send),
                )
            with account.lock:
                state.settle(result)
            return result

    def _send_claim(
        self,
        login: ClaudeCreditLogin,
        token: str,
        named: str | None,
        send: SendFn,
        request_id: str,
    ) -> Answer:
        summary = login.state.summary
        grant = named or (summary.next_credit_id if summary else None)
        if summary is None or grant not in {o.credit_id for o in summary.options}:
            return Answer("failed", "no_credit")
        account_id = login.account.account_id
        body = json.dumps(
            {"program": PROGRAM, "grant_id": grant, "request_id": request_id},
            separators=(",", ":"),
        )
        url = f"{self._api_base}{CLAIM_PATH_TMPL.format(login.state.org)}"
        now = self._clock()
        begin_by = (
            now + CLAIM_BEGIN_S
            if login.expires_at is None
            else min(now + CLAIM_BEGIN_S, login.expires_at)
        )
        try:
            status, text = send(account_id, url, token, body, begin_by)
        except PreSendError as err:
            _LOG.warning("claude claim of %s: not sent (%s)", account_id, err)
            return FAILED
        except OSError as err:
            _LOG.warning("claude claim of %s: no answer (%s)", account_id, err)
            return UNKNOWN
        _LOG.info("claude claim of %s: HTTP %d", account_id, status)
        return replace(claude_claim_answer(status, text), credit_id=grant)

    def _ask(
        self, login: ClaudeCreditLogin, token: str, now: float, send: SendFn
    ) -> tuple[ConsumeErrorCode | None, ResetCreditsSummary | None]:
        account_id = login.account.account_id
        begin_by = (
            now + BEGIN_S
            if login.expires_at is None
            else min(now + BEGIN_S, login.expires_at)
        )
        url = f"{self._api_base}{CREDITS_PATH}"
        try:
            status, text = send(account_id, url, token, None, begin_by)
        except OSError as err:
            _LOG.warning("claude credit read of %s: no answer (%s)", account_id, err)
            return "upstream_error", None
        try:
            body = json.loads(text) if status == 200 else None
        except ValueError:
            body = None
        if not isinstance(body, dict) or not any(k in body for k in _USAGE_FIELDS):
            _LOG.warning("claude credit read of %s: HTTP %d", account_id, status)
            return claude_claim_answer(status, text).error, None
        _LOG.info("claude credit read of %s: HTTP 200", account_id)
        return None, parse_claude_reset_credits(body.get("cedar_ember"), now)

    def _usable_token(self, login: ClaudeCreditLogin) -> str | None:
        if login.expires_at is not None and login.expires_at <= self._clock():
            return None
        return login.token or None


def claude_claim_answer(status: int, text: str) -> Answer:
    """Classify the HTTP reply to one reset request or failed balance read."""
    if not 200 <= status < 300:
        return http_reset_answer(status, forbidden_needs_login=True)
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    result = body.get("result") if isinstance(body, dict) else None
    return _ANSWERS.get(result, UNKNOWN) if isinstance(result, str) else UNKNOWN
