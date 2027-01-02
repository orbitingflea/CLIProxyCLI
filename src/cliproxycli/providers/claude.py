"""Private-home Claude Code provider adapter, usage reader, and Haiku probe."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from cliproxycli._validate import finite
from cliproxycli.config import AccountConfig, Config
from cliproxycli.files import (
    atomic_write_json,
    is_local_resource_error,
    read_json_object,
    read_regular_file,
)
from cliproxycli.model import Provider, UsageSnapshot
from cliproxycli.providers._claude_stream import (
    ClaudeStream,
    parse_probe_lines,
    stream_error_snapshot,
)
from cliproxycli.providers.base import (
    AccountMeta,
    BaseAdapter,
    Command,
    IssuedCredential,
    LeaseContext,
    Outcome,
    RefreshError,
    ensure_claude_ids_in_doc,
    read_claude_config,
    run_lock,
    token_hash,
)
from cliproxycli.providers.claude_credits import (
    ClaudeCreditLogin,
    ClaudeCredits,
    credit_owner,
)
from cliproxycli.providers.normalize import (
    build_claude_placeholder_payload,
    normalize_claude_usage,
    str_field,
)
from cliproxycli.providers.probes import probe_workspace
from cliproxycli.reset_credits import resolve_claude_plan
from cliproxycli.telemetry import (
    CLAUDE_TELEMETRY_ENV_KEY,
    CLAUDE_TELEMETRY_ENV_VAL,
    enforce_claude_telemetry_settings,
)

_LOG = logging.getLogger("cliproxycli.providers.claude")
STREAM_ARGS = (
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--setting-sources",
    "user",
)
PROBE_ARGS = (
    "--model",
    "haiku",
    "--effort",
    "low",
    "--tools",
    "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--no-session-persistence",
)
DROPPED_ENV = ("ANTHROPIC_", "CLAUDE")


def claude_command(home: str) -> tuple[list[str], dict[str, str]]:
    """Default Claude Code runner command isolated to `home`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(DROPPED_ENV)}
    env["CLAUDE_CONFIG_DIR"] = home
    env[CLAUDE_TELEMETRY_ENV_KEY] = CLAUDE_TELEMETRY_ENV_VAL
    return ["claude", *STREAM_ARGS], env


class ClaudeAdapter(BaseAdapter):
    """Private-home adapter for official Claude Code accounts."""

    provider: Provider = "claude"
    default_command = staticmethod(claude_command)

    def __init__(
        self,
        acct: AccountConfig,
        cfg: Config,
        *,
        command: Command | None = None,
        clock: Callable[[], float] = time.time,
        run_timeout_s: float = 60.0,
    ) -> None:
        if os.path.basename(os.path.realpath(acct.home)) == ".claude":
            raise ValueError(
                f"account {acct.spec.id!r}: private home must not be named '.claude'"
            )
        super().__init__(
            acct,
            cfg,
            command=command,
            clock=clock,
            run_timeout_s=run_timeout_s,
        )
        self._credits = ClaudeCredits(self.account_id)
        self._cfg_path = os.path.join(self.home, ".claude.json")
        self._cred_path = os.path.join(self.home, ".credentials.json")

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        """Read Claude usage and plan from the private home via `get_usage`."""
        unknown = UsageSnapshot(self.account_id, "claude", "unknown")
        with run_lock(self.home) as lock_fd:
            doc = read_claude_config(self._cfg_path)
            ensure_claude_ids_in_doc(self._cfg_path, doc)
            acct = _oauth_account_from_doc(doc)
            self._bind_claude_login(acct)
            had_oauth = self._read_oauth() is not None
            before = math.floor(self._clock() * 1000.0) / 1000.0
            if force and not self._clear_usage_cache(doc):
                return unknown
            reply: dict[str, Any] | None = None
            init_reply: dict[str, Any] | None = None
            stream: ClaudeStream | None = None
            with self._open_stream(lock_fd) as (proc, end):
                stream = proc
                if proc is not None and (init_reply := proc.init(end)) is not None:
                    reply = proc.ask(
                        "usage", {"subtype": "get_usage", "skip_behaviors": True}, end
                    )
            now = self._clock()
            fetched = self._snapshot_time()
            oauth, oauth_cleared = self._read_oauth_state()
            init_acct = (
                init_reply.get("account") if isinstance(init_reply, dict) else None
            )
            live_plan, fallback_plan = _resolve_claude_plans(init_acct, oauth)
            self._set_meta(email=str_field(init_acct, "email"))
            self._set_plan_credits(plan=live_plan, fallback_plan=fallback_plan)
        if (
            failed := self._usage_auth_failure(now, stream, had_oauth, oauth_cleared)
        ) is not None:
            return failed
        if reply is None:
            return unknown
        if force and fetched is not None and fetched < before:
            _LOG.warning(
                "account %s: ignoring stale forced Claude usage snapshot",
                self.account_id,
            )
            return unknown
        read_at = fetched if fetched is not None else now
        return normalize_claude_usage(self.account_id, reply, read_at)

    def _usage_auth_failure(
        self,
        now: float,
        stream: ClaudeStream | None,
        had_oauth: bool,
        oauth_cleared: bool,
    ) -> UsageSnapshot | None:
        if (failed := stream_error_snapshot(self.account_id, now, stream)) is not None:
            return failed[1]
        if stream is not None and had_oauth and oauth_cleared:
            return self._login_snap(now, "credentials cleared")
        return None

    def update_config(self, cfg: Config) -> None:
        super().update_config(cfg)
        if not cfg.claude_reset_credits.enabled:
            self._credits.clear()

    def credit_owner(self) -> str | None:
        """Return the hashed login whose reset credits this home uses."""
        acct = _oauth_account_from_doc(read_claude_config(self._cfg_path))
        return credit_owner(
            str_field(acct, "organizationUuid"), str_field(acct, "accountUuid")
        )

    def _bind_claude_login(
        self,
        acct: Mapping[str, Any] | None,
        *,
        fallback_plan: str | None = None,
    ) -> None:
        email = str_field(acct, "emailAddress")
        org = str_field(acct, "organizationUuid")
        uid = str_field(acct, "accountUuid")
        ident = _claude_identity(acct)
        owner = credit_owner(org, uid)
        with self._credits.lock:
            if self._credits.active is not None and self._credits.active.owner != owner:
                self._credits.active = None
        self._set_meta(email=email, org=org, identity=ident)
        if fallback_plan is not None:
            self._set_plan_credits(fallback_plan=fallback_plan, identity=ident)

    def read_credit_credentials(self) -> ClaudeCreditLogin:
        """Bind the reset credits of this home to its current login."""
        with run_lock(self.home):
            oauth = self._read_oauth()
            doc = read_claude_config(self._cfg_path)
            acct = _oauth_account_from_doc(doc)
            login = self._credits.bind(
                str_field(oauth, "accessToken"),
                _oauth_expiry_s(oauth) if oauth else None,
                str_field(acct, "organizationUuid"),
                str_field(acct, "accountUuid"),
            )
            self._bind_claude_login(acct)
            return login

    def metadata(self) -> AccountMeta:
        return replace(
            super().metadata(), reset_credits=self._credits.cached(self._clock())
        )

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        """Issue a secret-free proxy placeholder payload and refresh if due."""
        force = ctx is not None and ctx.force_refresh
        cfg = self._current_cfg()
        with run_lock(self.home) as lock_fd:
            if ctx is not None:
                ctx.on_turn()
            oauth = self._read_oauth()
            if oauth is None:
                raise LookupError(
                    f"account {self.account_id}: private home holds no credential"
                )
            exp_s = _oauth_expiry_s(oauth)
            now = self._clock()
            if force or (exp_s is not None and exp_s - now < cfg.refresh_margin_s):
                oauth = self._refresh_locked(lock_fd, oauth, now)
                exp_s = _oauth_expiry_s(oauth)
            doc = read_claude_config(self._cfg_path)
            acct_obj = _oauth_account_from_doc(doc)
            machine_ids = MappingProxyType(
                ensure_claude_ids_in_doc(self._cfg_path, doc)
            )
            plan = resolve_claude_plan(
                str_field(oauth, "subscriptionType"), str_field(oauth, "rateLimitTier")
            )
            self._bind_claude_login(acct_obj, fallback_plan=plan)
        access = str(oauth["accessToken"])
        email = str_field(acct_obj, "emailAddress")
        org = str_field(acct_obj, "organizationUuid")
        payload = build_claude_placeholder_payload(
            acct_obj, now=self._clock(), oauth=oauth
        )
        return IssuedCredential(
            provider="claude",
            account_id=self.account_id,
            payload=payload,
            sha=token_hash(access),
            expires_at=exp_s,
            email=email,
            org=org,
            machine_ids=machine_ids,
            access_token=access,
        )

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        """Run one Haiku hello probe in a clean temporary workspace."""
        del model, group
        with run_lock(self.home) as lock_fd:
            doc = read_claude_config(self._cfg_path)
            ensure_claude_ids_in_doc(self._cfg_path, doc)
            self._bind_claude_login(_oauth_account_from_doc(doc))
            at = self._clock()
            with (
                probe_workspace() as (cwd, _),
                self._open_stream(
                    lock_fd,
                    cwd=cwd,
                    extra_args=PROBE_ARGS,
                    extra_env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
                ) as (proc, end),
            ):
                if proc is not None and proc.init(end) is not None:
                    proc.send_json(
                        {
                            "type": "user",
                            "message": {"role": "user", "content": "hi"},
                            "parent_tool_use_id": None,
                            "session_id": "",
                        }
                    )
                    proc.wait_for("result", end)
        return parse_probe_lines(self.account_id, at, proc)

    def _read_oauth_state(self) -> tuple[dict[str, Any] | None, bool]:
        try:
            raw, _ = read_regular_file(self._cred_path, follow_symlinks=True)
        except FileNotFoundError:
            return None, True
        except OSError as err:
            if is_local_resource_error(err):
                raise
            return None, False
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return None, False
        if not isinstance(doc, dict):
            return None, False
        oauth = doc.get("claudeAiOauth")
        if (
            isinstance(oauth, dict)
            and isinstance(oauth.get("accessToken"), str)
            and oauth["accessToken"]
        ):
            return dict(oauth), False
        return None, True

    def _read_oauth(self) -> dict[str, Any] | None:
        return self._read_oauth_state()[0]

    def _snapshot_time(self) -> float | None:
        snap = read_json_object(self._cfg_path).get("cachedUsageUtilization")
        ms = finite(snap.get("fetchedAtMs")) if isinstance(snap, dict) else None
        return ms / 1000.0 if ms is not None else None

    def _clear_usage_cache(self, doc: dict[str, Any] | None) -> bool:
        if doc is None:
            return False
        if "cachedUsageUtilization" not in doc:
            return True
        doc.pop("cachedUsageUtilization", None)
        try:
            atomic_write_json(self._cfg_path, doc, fsync=True)
        except OSError as err:
            _LOG.warning(
                "account %s: could not clear cached Claude usage: %s",
                self.account_id,
                err,
            )
            return False
        return True

    def _write_oauth(self, oauth: Mapping[str, Any]) -> None:
        doc = read_json_object(self._cred_path)
        doc["claudeAiOauth"] = dict(oauth)
        atomic_write_json(self._cred_path, doc, fsync=True)

    def _refresh_locked(
        self, lock_fd: int, oauth: dict[str, Any], now: float
    ) -> dict[str, Any]:
        old_sha = token_hash(str(oauth["accessToken"]))
        past_ms = int((now - 60.0) * 1000.0)
        self._write_oauth(dict(oauth, expiresAt=past_ms))

        def _changed() -> bool:
            cur = self._read_oauth()
            return cur is None or token_hash(str(cur["accessToken"])) != old_sha

        auth_err = False
        updated: dict[str, Any] | None = None
        try:
            with self._open_stream(lock_fd) as (proc, end):
                if proc is not None and proc.init(end) is not None:
                    proc.wait_until_changed(_changed, end)
            auth_err = proc is not None and proc.needs_login()
        finally:
            updated = self._read_oauth()
            if (
                updated is not None
                and token_hash(str(updated["accessToken"])) == old_sha
                and updated.get("expiresAt") == past_ms
            ):
                with contextlib.suppress(OSError):
                    self._write_oauth(oauth)
        if updated is None or token_hash(str(updated["accessToken"])) == old_sha:
            raise RefreshError(
                f"account {self.account_id}: claude did not refresh {old_sha}",
                needs_login=updated is None or auth_err,
            )
        exp_s = _oauth_expiry_s(updated)
        if exp_s is not None and exp_s <= self._clock():
            raise RefreshError(
                f"account {self.account_id}: claude refreshed token is already expired",
                needs_login=False,
            )
        _LOG.info(
            "account %s: refreshed claude token %s -> %s",
            self.account_id,
            old_sha,
            token_hash(str(updated["accessToken"])),
        )
        return updated

    @contextlib.contextmanager
    def _open_stream(
        self,
        lock_fd: int,
        *,
        cwd: str | None = None,
        extra_args: tuple[str, ...] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> Generator[tuple[ClaudeStream | None, float], None, None]:
        try:
            enforce_claude_telemetry_settings(self.home, replace_symlinks=False)
        except (OSError, ValueError) as err:
            _LOG.warning(
                "account %s: could not lock claude telemetry settings: %s",
                self.account_id,
                err,
            )
            if is_local_resource_error(err):
                raise
            yield None, 0.0
            return
        argv, raw_env = self._command(self.home)
        env = dict(raw_env)
        if extra_env:
            for k, v in extra_env.items():
                env.setdefault(k, v)
        env[CLAUDE_TELEMETRY_ENV_KEY] = CLAUDE_TELEMETRY_ENV_VAL
        try:
            proc = ClaudeStream(
                [*argv, *extra_args], env, cwd=cwd or self.home, lock_fd=lock_fd
            )
        except OSError as err:
            _LOG.warning("account %s: could not start claude: %s", self.account_id, err)
            if is_local_resource_error(err):
                raise
            yield None, 0.0
            return
        end = time.monotonic() + self._timeout
        try:
            yield proc, end
        finally:
            proc.close(end)


def _resolve_claude_plans(
    init_acct: Any, oauth: Mapping[str, Any] | None
) -> tuple[str | None, str | None]:
    init_sub = (str_field(init_acct, "subscriptionType") or "").strip()
    tier = str_field(oauth, "rateLimitTier")
    if init_sub:
        return resolve_claude_plan(init_sub, tier), None
    return None, resolve_claude_plan(str_field(oauth, "subscriptionType"), tier)


def _oauth_account_from_doc(doc: Mapping[str, Any] | None) -> dict[str, Any] | None:
    acct = doc.get("oauthAccount") if isinstance(doc, Mapping) else None
    return dict(acct) if isinstance(acct, dict) else None


def _claude_identity(acct: Mapping[str, Any] | None) -> str | None:
    if acct is None:
        return None
    org = str_field(acct, "organizationUuid")
    uid = str_field(acct, "accountUuid")
    if org or uid:
        return f"{org or ''}/{uid or ''}"
    return str_field(acct, "emailAddress")


def _oauth_expiry_s(oauth: Mapping[str, Any]) -> float | None:
    ms = finite(oauth.get("expiresAt"))
    return ms / 1000.0 if ms is not None else None
