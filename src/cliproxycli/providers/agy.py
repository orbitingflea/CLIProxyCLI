"""Private-home Antigravity (`agy`) provider adapter, usage parser, and probe."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cliproxycli.config import AccountConfig, Config
from cliproxycli.files import (
    atomic_write_bytes,
    format_os_error,
    is_local_resource_error,
    read_regular_file,
)
from cliproxycli.model import (
    Provider,
    QuotaWindows,
    UsageSnapshot,
    resolve_quota_family,
)
from cliproxycli.providers.base import (
    FAILED,
    LIMITED,
    LOGIN,
    OK,
    BaseAdapter,
    Command,
    IssuedCredential,
    LeaseContext,
    Outcome,
    RefreshError,
    run_lock,
    token_hash,
)
from cliproxycli.providers.login_files import AgyToken, parse_agy_token
from cliproxycli.providers.normalize import (
    AgyUsage,
    build_agy_placeholder_payload,
    normalize_agy_usage,
    parse_agy_bucket,
    str_field,
)
from cliproxycli.providers.probes import probe_workspace
from cliproxycli.reset_credits import resolve_agy_plan

_LOG = logging.getLogger("cliproxycli.providers.agy")
TOKEN_FILE = os.path.join(".gemini", "antigravity-cli", "antigravity-oauth-token")
LOG_DIR = os.path.join(".gemini", "antigravity-cli", "log")
KEPT_CLI_LOGS = 300
AGY_REFRESH_MARGIN_S = 600.0
USAGE_ARGS = ("-p", "/usage", "--output-format", "json", "--print-timeout", "60s")
PROBE_ARGS = (
    "--print=hi",
    "--effort",
    "low",
    "--disable-slash-commands",
    "--mode",
    "plan",
    "--output-format",
    "json",
    "--print-timeout",
    "60s",
)
DROPPED_PROBE_ENV = (
    "DBUS_SESSION_BUS_ADDRESS",
    "GEMINI_API_KEY",
    "GEMINI_HOME",
    "AGY_ADC_AUTH",
    "GOOGLE_APPLICATION_CREDENTIALS",
)
_LOGIN_MARKERS = ("invalid_grant", "verify your account", "not eligible")
_LIMIT_WORDS = ("quota", "rate limit", "rate_limit", "429", "resource_exhausted")
_LIMIT_COOLDOWN_S = 300.0


def agy_command(home: str) -> tuple[list[str], dict[str, str]]:
    """Default `agy` usage command isolated to `home` with file token storage."""
    env = {k: v for k, v in os.environ.items() if k not in DROPPED_PROBE_ENV}
    env["HOME"] = home
    env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] = "1"
    env["AGY_ACP_FORCE_FILE_TOKEN_STORAGE"] = "1"
    return ["agy", *USAGE_ARGS], env


def parse_agy_usage(out: str, read_at: float) -> AgyUsage | None:
    """Parse `agy -p /usage --output-format json` stdout into `AgyUsage`."""
    for reply in _json_lines(out):
        command = reply.get("command")
        if not isinstance(command, dict) or command.get("name") != "usage":
            continue
        try:
            data = command["data"]
            groups = data["groups"]
            buckets = tuple(
                parse_agy_bucket(grp["name"], raw_b)
                for grp in groups
                for raw_b in grp["buckets"]
            )
        except (KeyError, TypeError, ValueError):
            return None
        return AgyUsage(buckets=buckets, read_at=read_at, plan=resolve_agy_plan(data))
    return None


def needs_login(out: str) -> bool:
    """Return whether `agy` JSON output reports an auth or eligibility failure."""
    for reply in _json_lines(out):
        if reply.get("status") != "ERROR":
            continue
        err = reply.get("error")
        if not isinstance(err, str):
            continue
        low = err.lower()
        if low.startswith("authentication") or any(m in low for m in _LOGIN_MARKERS):
            return True
    return False


class AgyAdapter(BaseAdapter):
    """Private-home adapter for official Antigravity (`agy`) accounts."""

    provider: Provider = "agy"
    default_command = staticmethod(agy_command)

    def __init__(
        self,
        acct: AccountConfig,
        cfg: Config,
        *,
        command: Command | None = None,
        clock: Callable[[], float] = time.time,
        run_timeout_s: float = 90.0,
    ) -> None:
        super().__init__(
            acct,
            cfg,
            command=command,
            clock=clock,
            run_timeout_s=run_timeout_s,
        )
        self._last_usage: AgyUsage | None = None
        self._refresh_lock = threading.Lock()

    def _on_login_change_locked(self) -> None:
        self._last_usage = None

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        """Read `agy` usage; authentication/eligibility errors return `needs_login`."""
        del force
        try:
            with self._refresh_lock, run_lock(self.home) as lock_fd:
                self._ensure_machine_ids_locked()
                read = self._run_usage_read(lock_fd=lock_fd)
                if read is not None:
                    self._record_usage(read)
        except RefreshError as err:
            return self._login_snap(self._clock(), str(err))
        if read is None:
            return UsageSnapshot(self.account_id, "agy", "unknown")
        return normalize_agy_usage(self.account_id, read)

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        """Issue secret-free proxy placeholder payload and refresh if due."""
        force = ctx is not None and ctx.force_refresh
        margin = min(self._current_cfg().refresh_margin_s, AGY_REFRESH_MARGIN_S)
        with self._refresh_lock, run_lock(self.home) as lock_fd:
            if ctx is not None:
                ctx.on_turn()
            tok = self._read_token()
            if tok is None:
                raise LookupError(f"account {self.account_id}: no agy token file")
            now = self._clock()
            exp_ts = tok.expires_at
            if not tok.access or force or exp_ts is None or exp_ts - now <= margin:
                old_access = tok.access
                tok = self._force_refresh_token_locked(lock_fd, tok, now)
                if force and tok.access == old_access:
                    raise RefreshError(
                        f"account {self.account_id}: agy refresh failed",
                        needs_login=False,
                    )
                exp_ts = tok.expires_at
                if exp_ts is None or exp_ts - self._clock() <= margin:
                    raise RuntimeError(
                        f"account {self.account_id}: agy token remains near expiry"
                    )
            machine_ids = self._ensure_machine_ids_locked()
            self._set_meta(email=tok.email, identity=tok.who)
            self._set_plan_credits(fallback_plan=tok.auth_method, identity=tok.who)
        payload = build_agy_placeholder_payload(
            email=tok.email, now=self._clock(), auth_method=tok.auth_method
        )
        return IssuedCredential(
            provider="agy",
            account_id=self.account_id,
            payload=payload,
            sha=token_hash(tok.access),
            expires_at=exp_ts,
            email=tok.email,
            machine_ids=machine_ids,
            access_token=tok.access,
        )

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        """Run one `agy` hello probe for `group` using `model`."""
        if not model:
            return FAILED, None, "no probe model"
        with self._refresh_lock:
            return self._probe_serialized(model, group)

    def _probe_serialized(
        self, model: str, group: str
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        with run_lock(self.home) as lock_fd:
            self._ensure_machine_ids_locked()
            at = self._clock()
            try:
                tok = self._read_token()
            except (OSError, ValueError) as err:
                return FAILED, None, f"token file: {type(err).__name__}"
            if tok is None:
                return LOGIN, self._login_snap(at, "no token file"), "no token file"
            who = tok.who
            self._set_meta(email=tok.email, identity=who)
            self._set_plan_credits(fallback_plan=tok.auth_method, identity=who)
            with probe_workspace(agy_home=self.home) as (cwd, alias_home):
                argv, env = _build_probe_command(self._command, self.home, model)
                if alias_home is not None and env.get("HOME") == self.home:
                    env["HOME"] = alias_home
                rc, out = self._run_argv(lock_fd, argv, env, cwd=cwd)
        outcome, why = _parse_probe_output(rc, out)
        if outcome == LOGIN:
            return LOGIN, self._login_snap(at, why), why
        if outcome in (OK, LIMITED):
            return self._finish_probe((outcome, why), at, (model, group), who)
        return outcome, None, why

    def _record_usage(self, read: AgyUsage) -> None:
        with self._lock:
            self._last_usage = read
        self._set_plan_credits(plan=read.plan)

    def group_disabled(self, group: str) -> bool:
        """Return whether every known 5h/weekly bucket in `group` is disabled."""
        with self._lock:
            last = self._last_usage
        if last is None:
            return False
        buckets = [
            b
            for b in last.buckets
            if b.window in ("5h", "weekly") and b.id == f"{group}-{b.window}"
        ]
        return bool(buckets) and all(b.disabled for b in buckets)

    def _finish_probe(
        self,
        res: tuple[Outcome, str | None],
        at: float,
        target: tuple[str, str],
        expected_who: str,
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        outcome, why = res
        model, group = target
        read: AgyUsage | None = None
        try:
            read = self._run_usage_read(expected_who=expected_who)
        except RefreshError as err:
            if outcome == OK:
                return LOGIN, self._login_snap(at, str(err)), str(err)
        except OSError as err:
            if not is_local_resource_error(err):
                raise
            _LOG.warning(
                "account %s: probe usage refresh failed (%s)",
                self.account_id,
                format_os_error(err),
            )
        parsed: UsageSnapshot | None = None
        if read is not None:
            self._record_usage(read)
            cand = normalize_agy_usage(self.account_id, read)
            if cand.health == "healthy":
                parsed = cand
        if outcome == LIMITED:
            fam = resolve_quota_family("agy", group or model) or "gemini"
            fams: Mapping[str, QuotaWindows] = (
                parsed.families if parsed is not None else MappingProxyType({})
            )
            snap = UsageSnapshot(
                self.account_id,
                "agy",
                "healthy",
                at,
                families=fams,
                family_limited_until=MappingProxyType({fam: at + _LIMIT_COOLDOWN_S}),
                error_detail=why,
            )
            return LIMITED, snap, why
        return OK, parsed or UsageSnapshot(self.account_id, "agy", "healthy", at), None

    def _read_token(self) -> AgyToken | None:
        path = os.path.join(self.home, TOKEN_FILE)
        try:
            data, _ = read_regular_file(path, follow_symlinks=True, private=True)
        except FileNotFoundError:
            return None
        tok = parse_agy_token(data)
        if not tok.refresh:
            raise ValueError(
                f"account {self.account_id}: token file missing refresh_token"
            )
        return tok

    def _run_usage_read(
        self,
        *,
        expected_who: str | None = None,
        lock_fd: int | None = None,
    ) -> AgyUsage | None:
        if lock_fd is None:
            with run_lock(self.home) as fd:
                return self._run_usage_read(expected_who=expected_who, lock_fd=fd)
        try:
            tok = self._read_token()
        except (OSError, ValueError) as err:
            if is_local_resource_error(err):
                raise
            return None
        if tok is None or (expected_who is not None and tok.who != expected_who):
            return None
        self._set_meta(email=tok.email, identity=tok.who)
        self._set_plan_credits(fallback_plan=tok.auth_method, identity=tok.who)
        argv, env = self._command(self.home)
        rc, out = self._run_argv(lock_fd, argv, env, cwd=self.home)
        self._prune_cli_logs_locked()
        read = parse_agy_usage(out, self._clock()) if rc == 0 else None
        login_err = needs_login(out)
        after: AgyToken | None = tok
        if expected_who is not None or login_err:
            try:
                after = self._read_token()
            except (OSError, ValueError) as err:
                if is_local_resource_error(err):
                    raise
                after = None
        if after is not None and after.who != tok.who:
            return None
        if login_err:
            raise RefreshError(
                f"account {self.account_id}: agy needs login for {tok.refresh_sha}",
                needs_login=True,
            )
        if read is None or (expected_who is not None and after is None):
            return None
        return read

    def _prune_cli_logs_locked(self) -> None:
        """Delete all but the newest `KEPT_CLI_LOGS` `agy` logs inside the home."""
        log_dir = Path(self.home, LOG_DIR)
        try:
            if log_dir.resolve() != log_dir:
                return
            logs = sorted(log_dir.glob("cli-*.log"), key=lambda p: p.stat().st_mtime)
            for log in logs[:-KEPT_CLI_LOGS]:
                log.unlink()
        except OSError as err:
            _LOG.warning("account %s: agy log cleanup failed: %s", self.account_id, err)

    def _force_refresh_token_locked(
        self,
        lock_fd: int,
        tok: AgyToken,
        now: float,
    ) -> AgyToken:
        path = os.path.join(self.home, TOKEN_FILE)
        past = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60.0))
        backdated = copy.deepcopy(tok.doc)
        backdated["token"]["expiry"] = past
        atomic_write_bytes(path, json.dumps(backdated).encode("utf-8"), fsync=True)
        try:
            self._run_usage_read(lock_fd=lock_fd)
        finally:
            self._restore_if_unchanged_locked(path, past, tok)
        updated = self._read_token()
        if updated is None:
            raise RefreshError(
                f"account {self.account_id}: agy cleared token file",
                needs_login=True,
            )
        exp_ts = updated.expires_at
        if not updated.access or (exp_ts is not None and exp_ts <= self._clock()):
            raise RefreshError(
                f"account {self.account_id}: agy refresh failed",
                needs_login=False,
            )
        return updated

    def _restore_if_unchanged_locked(
        self, path: str, past_iso: str, original: AgyToken
    ) -> None:
        try:
            data, _ = read_regular_file(path, follow_symlinks=True)
            current = parse_agy_token(data)
        except (OSError, ValueError):
            return
        if (
            current.access == original.access
            and str_field(current.doc.get("token"), "expiry") == past_iso
        ):
            atomic_write_bytes(path, original.data, fsync=True)

    def _run_argv(
        self,
        lock_fd: int,
        argv: list[str],
        env: Mapping[str, str],
        *,
        cwd: str,
    ) -> tuple[int | None, str]:
        try:
            proc = subprocess.Popen(
                argv,
                env={k: v for k, v in env.items() if k not in DROPPED_PROBE_ENV},
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=(lock_fd,),
                start_new_session=True,
            )
        except OSError as err:
            _LOG.warning("account %s: could not start agy: %s", self.account_id, err)
            if is_local_resource_error(err):
                raise
            return None, ""
        try:
            out, _ = proc.communicate(b"", timeout=self._timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return None, ""
        return proc.returncode, out.decode(errors="replace")


def _json_lines(out: str) -> Iterator[dict[str, Any]]:
    for line in out.splitlines():
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            yield obj


def _build_probe_command(
    usage_command: Command, home: str, model: str
) -> tuple[list[str], dict[str, str]]:
    argv, env = usage_command(home)
    n_usage = len(USAGE_ARGS)
    if len(argv) >= n_usage and tuple(argv[-n_usage:]) == USAGE_ARGS:
        argv = argv[:-n_usage]
    env = {"AGY_CLI_DISABLE_AUTO_UPDATE": "true", **env}
    return [*argv, *PROBE_ARGS, "--model", model], env


def _parse_probe_output(rc: int | None, out: str) -> tuple[Outcome, str | None]:
    replies = list(_json_lines(out))
    reply = replies[-1] if replies else {}
    reason = reply.get("finished_reason")
    err = reply.get("error")
    err_text = str(err).lower() if err not in (None, "", [], {}) else ""
    rules: tuple[tuple[bool, Outcome, str | None], ...] = (
        (rc is None, FAILED, "did not finish"),
        (
            needs_login(out) or err_text.startswith("authentication"),
            LOGIN,
            "authentication failed",
        ),
        (not replies, FAILED, f"exit {rc}, no JSON reply"),
        (reason == "print_timeout", FAILED, "print_timeout"),
        (any(word in err_text for word in _LIMIT_WORDS), LIMITED, "rate limited"),
        (reason not in (None, "", [], {}), FAILED, "finished_reason"),
        (bool(err_text), FAILED, f"exit {rc}, error"),
        (rc == 0 and reply.get("status") == "SUCCESS", OK, None),
    )
    return next(
        ((outc, why) for hit, outc, why in rules if hit),
        (FAILED, f"exit {rc}, unexpected status"),
    )
