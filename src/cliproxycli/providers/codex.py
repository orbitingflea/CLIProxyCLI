"""Private-home Codex provider adapter, usage reader, reset credits, and probe."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from collections.abc import Generator, Mapping
from typing import Any

from cliproxycli.files import is_local_resource_error
from cliproxycli.model import Provider, QuotaWindows, UsageSnapshot
from cliproxycli.providers._codex_rpc import (
    LIMIT_ERRORS,
    CodexServer,
    run_codex_turn,
)
from cliproxycli.providers.base import (
    FAILED,
    HTTP_STATUS_PREFIX,
    LIMITED,
    LOGIN,
    OK,
    BaseAdapter,
    IssuedCredential,
    LeaseContext,
    Outcome,
    RefreshError,
    rpc_refresh_needs_login,
    run_lock,
    token_hash,
)
from cliproxycli.providers.login_files import (
    CodexAuth,
    read_codex_auth,
    read_codex_auth_state,
)
from cliproxycli.providers.normalize import (
    build_codex_placeholder_payload,
    codex_limits,
    normalize_codex_usage,
    str_field,
)
from cliproxycli.providers.probes import probe_workspace
from cliproxycli.reset_claims import (
    FAILED as CLAIM_FAILED,
)
from cliproxycli.reset_claims import (
    NEEDS_LOGIN,
    RATE_LIMITED,
    UNKNOWN,
    Answer,
    Ask,
    ResetClaims,
    failed,
    http_reset_answer,
)
from cliproxycli.reset_credits import (
    ConsumeResult,
    ResetCreditsSummary,
    parse_codex_reset_credits,
    resolve_codex_plan,
)
from cliproxycli.telemetry import CODEX_TELEMETRY_ARGS

_LOG = logging.getLogger("cliproxycli.providers.codex")
DROPPED_ENV = ("CODEX_", "OPENAI_")
CODEX_MIN_REFRESH_MARGIN_S = 360.0
CONSUME_TIMEOUT_S = 25.0
_LIMIT_COOLDOWN_S = 300.0
_HTTP_429 = re.compile(rf"{HTTP_STATUS_PREFIX}429\b|\b429 too many requests\b")
_HTTP_FAILURE = re.compile(r"[^:]+: (?:GET|POST) \S+ failed: (\d{3})\b")
_REJECTED_CODES = (-32600, -32601, -32602)
_LIMIT_REASONS = ("rate limited", "rate limit reached", "rate limit exceeded")
_CLAIM_ANSWERS = {
    "reset": Answer("used", "reset"),
    "nothingToReset": Answer("failed", "nothing_to_reset"),
    "noCredit": Answer("failed", "no_credit"),
    "alreadyRedeemed": Answer("failed", "already_redeemed"),
}


def codex_command(home: str) -> tuple[list[str], dict[str, str]]:
    """Default `codex app-server` runner isolated to `home`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROPPED_ENV)}
    env["CODEX_HOME"] = home
    return ["codex", "app-server", *CODEX_TELEMETRY_ARGS], env


class CodexAdapter(BaseAdapter):
    """Private-home adapter for official Codex accounts."""

    provider: Provider = "codex"
    default_command = staticmethod(codex_command)

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        """Read Codex rate limits, plan, and reset credits via `codex app-server`."""
        del force
        with run_lock(self.home) as lock_fd:
            self._ensure_machine_ids_locked()
            login = self._stored_login()
            had_login = login is not None and bool(login.access and login.refresh)
            before = login.owner if login is not None else None
            login_plan = login.plan if login is not None else None
            if login is not None:
                ident = login.owner or login.email
                self._set_meta(email=login.email, identity=ident)
                self._set_plan_credits(fallback_plan=login_plan, identity=ident)
            reply: dict[str, Any] | None = None
            last_reply: dict[str, Any] | None = None
            ran = False
            with self._app_server(
                lock_fd, cwd=self.home, propagate_resource_error=True
            ) as (proc, end):
                if proc is not None:
                    ran = True
                    if proc.started:
                        reply = self._read_rate_limits_rpc(proc, end)
                    last_reply = proc.last_reply
            after_login, after_cleared = read_codex_auth_state(self.home)
            after = None if after_cleared or after_login is None else after_login.owner
            now = self._clock()
        if not after_cleared and after_login is not None and before != after:
            return UsageSnapshot(self.account_id, "codex", "unknown")
        if ran and had_login and after_cleared:
            return self._login_snap(now, "credentials cleared")
        if not isinstance(reply, dict):
            if _codex_reply_needs_login(last_reply):
                return self._login_snap(now, "authentication required")
            return UsageSnapshot(self.account_id, "codex", "unknown")
        if before != after:
            return UsageSnapshot(self.account_id, "codex", "unknown")
        return self._record_reply(reply, now, login_plan)

    def _record_reply(
        self, reply: Mapping[str, Any], now: float, login_plan: str | None
    ) -> UsageSnapshot:
        snap = normalize_codex_usage(self.account_id, reply, now)
        if snap.health == "healthy":
            plan, fb_plan, reset_credits = extract_codex_reply_meta(reply, login_plan)
            self._set_plan_credits(
                plan=plan, fallback_plan=fb_plan, reset_credits=reset_credits
            )
        return snap

    def clear_reset_credits(self) -> None:
        """Clear cached reset-credit summary after a redemption before re-read."""
        self._set_plan_credits(reset_credits=None)

    def credit_owner(self) -> str | None:
        """Return the hashed login whose reset credits this home uses."""
        login = self._stored_login()
        return login.owner if login is not None else None

    def _stored_login(self) -> CodexAuth | None:
        try:
            return read_codex_auth(self.home)
        except OSError:
            return None

    def consume_reset_credit(
        self, claims: ResetClaims, credit_id: str | None = None
    ) -> ConsumeResult:
        """Use one reset credit through the official `codex app-server` RPC."""
        timeout = min(self._timeout, CONSUME_TIMEOUT_S)
        with (
            run_lock(self.home) as lock_fd,
            self._app_server(lock_fd, cwd=self.home, timeout_s=timeout) as (proc, end),
        ):
            if proc is None or not proc.started:
                error = (
                    "needs_login"
                    if proc is not None and _codex_reply_needs_login(proc.last_reply)
                    else "upstream_error"
                )
                return failed(self.account_id, "codex", error, credit_id)
            server = proc
            login = self._stored_login()
            if login is None or login.owner is None:
                return failed(self.account_id, "codex", "needs_login", credit_id)
            ask = Ask(
                self.account_id,
                "codex",
                login.owner,
                credit_id,
                workspace=login.workspace,
            )
            reply = self._read_rate_limits_rpc(server, end) or {}
            balance = parse_codex_reset_credits(reply.get("rateLimitResetCredits"))
            if balance is None:
                error = codex_claim_answer(None, server.last_reply).error
                return failed(self.account_id, "codex", error, credit_id)

            def send(request_id: str) -> Answer:
                if balance.available_count == 0:
                    return Answer("failed", "no_credit")
                params = {"idempotencyKey": request_id}
                if credit_id is not None:
                    params["creditId"] = credit_id
                result = server.call(
                    "account/rateLimitResetCredit/consume", params, end
                )
                return codex_claim_answer(result, server.last_reply)

            return claims.use(ask, send)

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        """Issue secret-free proxy placeholder tokens and refresh if due."""
        force = ctx is not None and ctx.force_refresh
        margin = max(self._current_cfg().refresh_margin_s, CODEX_MIN_REFRESH_MARGIN_S)
        with run_lock(self.home) as lock_fd:
            if ctx is not None:
                ctx.on_turn()
            login = self._read_login()
            if login is None:
                raise LookupError(
                    f"account {self.account_id}: private home holds no Codex tokens"
                )
            cur_sha = token_hash(login.access)
            exp_s = login.expires_at
            due = exp_s is not None and exp_s - self._clock() < margin
            if due or force:
                login = self._refresh_locked(lock_fd, cur_sha)
            machine_ids = self._ensure_machine_ids_locked()
            email, chatgpt_acct = login.email, login.chatgpt_account_id
            ident = login.owner or email
            self._set_meta(email=email, identity=ident)
            self._set_plan_credits(fallback_plan=login.plan, identity=ident)
        payload = build_codex_placeholder_payload(
            chatgpt_account_id=chatgpt_acct, email=email, now=self._clock()
        )
        return IssuedCredential(
            provider="codex",
            account_id=self.account_id,
            payload=payload,
            sha=token_hash(login.access),
            expires_at=login.expires_at,
            email=email,
            chatgpt_account_id=chatgpt_acct,
            machine_ids=machine_ids,
            access_token=login.access,
        )

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        """Run one read-only ephemeral Codex hello probe."""
        del group
        with run_lock(self.home) as lock_fd:
            self._ensure_machine_ids_locked()
            at = self._clock()
            try:
                login = self._read_login()
            except OSError as err:
                return FAILED, None, type(err).__name__
            if login is None:
                why = "no ChatGPT tokens"
                return LOGIN, self._login_snap(at, why), why
            ident = login.owner or login.email
            self._set_meta(email=login.email, identity=ident)
            with probe_workspace() as (cwd, _):
                with self._app_server(lock_fd, cwd=cwd) as (proc, end):
                    if proc is None:
                        return FAILED, None, "could not start codex"
                    if not proc.started:
                        if _codex_reply_needs_login(proc.last_reply):
                            why = "initialize unauthorized"
                            return LOGIN, self._login_snap(at, why), why
                        return FAILED, None, "could not start codex"
                    outcome, why = run_codex_turn(proc, cwd, model, end)
                    reply = (
                        self._read_rate_limits_rpc(proc, end)
                        if outcome in (OK, LIMITED)
                        else None
                    )
                after = self.credit_owner()
                now = self._clock()
        return self._finish_probe(
            (outcome, why), (at, now), reply, login.owner == after, login.plan
        )

    def _read_rate_limits_rpc(
        self, proc: CodexServer | None, end: float
    ) -> dict[str, Any] | None:
        if proc is None:
            return None
        reply = proc.call("account/rateLimits/read", {}, end)
        return reply if isinstance(reply, dict) else None

    def _finish_probe(
        self,
        res: tuple[Outcome, str | None],
        times: tuple[float, float],
        reply: Any,
        identity_ok: bool,
        login_plan: str | None = None,
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        outcome, why = res
        at, now = times
        if outcome == LOGIN:
            return LOGIN, self._login_snap(at, why), why
        parsed: UsageSnapshot | None = None
        if isinstance(reply, dict) and identity_ok:
            cand = self._record_reply(reply, now, login_plan)
            parsed = cand if cand.health == "healthy" else None
        if outcome == LIMITED:
            wins = parsed.windows if parsed is not None else QuotaWindows()
            return (
                LIMITED,
                UsageSnapshot(
                    self.account_id,
                    "codex",
                    "rate_limited",
                    at,
                    wins,
                    limited_until=at + _LIMIT_COOLDOWN_S,
                    error_detail=why,
                ),
                why,
            )
        if outcome == OK:
            return (
                OK,
                parsed or UsageSnapshot(self.account_id, "codex", "healthy", at),
                None,
            )
        return outcome, None, why

    def _read_login(self) -> CodexAuth | None:
        login = read_codex_auth(self.home)
        return login if login and login.access and login.refresh else None

    def _refresh_locked(self, lock_fd: int, old_sha: str) -> CodexAuth:
        reply: dict[str, Any] | None = None
        with self._app_server(
            lock_fd, cwd=self.home, propagate_resource_error=True
        ) as (proc, end):
            if proc is not None:
                if proc.started:
                    cur = self._read_login()
                    if cur is None or token_hash(cur.access) == old_sha:
                        proc.call("account/read", {"refreshToken": True}, end)
                reply = proc.last_reply
        updated = self._read_login()
        new_sha = token_hash(updated.access) if updated is not None else None
        if updated is None or new_sha == old_sha:
            raise RefreshError(
                f"account {self.account_id}: codex did not refresh {old_sha}",
                needs_login=updated is None or _codex_reply_needs_login(reply),
            )
        exp_s = updated.expires_at
        if exp_s is not None and exp_s <= self._clock():
            raise RefreshError(
                f"account {self.account_id}: codex refreshed token is already expired",
                needs_login=False,
            )
        _LOG.info(
            "account %s: refreshed codex token %s -> %s",
            self.account_id,
            old_sha,
            new_sha,
        )
        return updated

    @contextlib.contextmanager
    def _app_server(
        self,
        lock_fd: int,
        *,
        cwd: str,
        timeout_s: float | None = None,
        propagate_resource_error: bool = False,
    ) -> Generator[tuple[CodexServer | None, float], None, None]:
        argv, env = self._command(self.home)
        if tuple(argv[-len(CODEX_TELEMETRY_ARGS) :]) != CODEX_TELEMETRY_ARGS:
            argv = [*argv, *CODEX_TELEMETRY_ARGS]
        try:
            proc = CodexServer(argv, env, cwd=cwd, lock_fd=lock_fd)
        except OSError as err:
            _LOG.warning("account %s: could not start codex: %s", self.account_id, err)
            if propagate_resource_error and is_local_resource_error(err):
                raise
            yield None, 0.0
            return
        end = time.monotonic() + (self._timeout if timeout_s is None else timeout_s)
        try:
            proc.start(end)
            yield proc, end
        finally:
            proc.close(end)


def extract_codex_reply_meta(
    reply: Mapping[str, Any], login_plan: str | None = None
) -> tuple[str | None, str | None, ResetCreditsSummary | None]:
    """Return `(usage_plan, fallback_plan, reset_credits)` from rateLimits reply."""
    raw_plan = str_field(codex_limits(reply), "planType")
    resolved = resolve_codex_plan(raw_plan, login_plan)
    authoritative = raw_plan is not None and raw_plan.strip().lower() not in (
        "",
        "unknown",
    )
    usage_plan = resolved if authoritative else None
    fallback_plan = None if authoritative else resolved
    return (
        usage_plan,
        fallback_plan,
        parse_codex_reset_credits(reply.get("rateLimitResetCredits")),
    )


def _has_limit_code(error: object) -> bool:
    if not isinstance(error, Mapping):
        return False
    if 429 in (error.get("code"), error.get("httpStatusCode")):
        return True
    info = error.get("codexErrorInfo")
    if not isinstance(info, Mapping):
        return info in LIMIT_ERRORS
    return any(
        name in LIMIT_ERRORS
        or (isinstance(detail, Mapping) and detail.get("httpStatusCode") == 429)
        for name, detail in info.items()
    )


def _error_is_rate_limited(reply: Mapping[str, Any] | None) -> bool:
    err = reply.get("error") if reply else None
    if not isinstance(err, Mapping):
        return False
    if _has_limit_code(err) or _has_limit_code(err.get("data")):
        return True
    message = (str_field(err, "message") or "").strip().lower()
    reason = message.removeprefix("failed to consume rate limit reset: ")
    clause = re.split(r"[.,](?:\s|$)", reason, maxsplit=1)[0].replace("_", " ")
    return _HTTP_429.search(message) is not None or clause in _LIMIT_REASONS


def _codex_reply_needs_login(reply: Mapping[str, Any] | None) -> bool:
    err = reply.get("error") if reply else None
    if isinstance(err, Mapping) and (
        http := _HTTP_FAILURE.match(str_field(err, "message") or "")
    ):
        status = int(http[1])
        if status == 401:
            return True
        if status == 429 or status >= 500:
            return False
    return rpc_refresh_needs_login(reply)


def codex_claim_answer(result: Any, reply: Mapping[str, Any] | None) -> Answer:
    """Classify the reply to one reset request or failed balance read.

    When `codex app-server` reports the HTTP status of the backend, only that status
    counts, because the rest of the message is the body of the backend's reply.
    """
    outcome = str_field(result, "outcome") if isinstance(result, Mapping) else None
    if outcome in _CLAIM_ANSWERS:
        return _CLAIM_ANSWERS[outcome]
    err = reply.get("error") if reply else None
    error = err if isinstance(err, Mapping) else {}
    if http := _HTTP_FAILURE.match(str_field(error, "message") or ""):
        return http_reset_answer(int(http[1]))
    if rpc_refresh_needs_login(reply):
        return NEEDS_LOGIN
    if _error_is_rate_limited(reply):
        return RATE_LIMITED
    return CLAIM_FAILED if error.get("code") in _REJECTED_CODES else UNKNOWN
