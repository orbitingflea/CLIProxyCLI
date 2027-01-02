"""Shared provider adapter types, file locking, and subprocess stream."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import IO, Any, Literal, Protocol, cast

from cliproxycli.config import AccountConfig, Config
from cliproxycli.files import (
    atomic_write_bytes,
    atomic_write_json,
    is_local_resource_error,
    read_regular_file,
)
from cliproxycli.model import Provider, UsageSnapshot
from cliproxycli.reset_credits import ResetCreditsSummary

_UNSET: Any = object()

Outcome = Literal["ok", "limited", "login", "failed", "disabled"]
OK: Outcome = "ok"
LIMITED: Outcome = "limited"
LOGIN: Outcome = "login"
FAILED: Outcome = "failed"
DISABLED: Outcome = "disabled"

Command = Callable[[str], tuple[list[str], Mapping[str, str]]]
_EMPTY_IDS: Mapping[str, str] = MappingProxyType({})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_EXIT_S = 5.0
_KILL_S = 10.0
HTTP_STATUS_PREFIX = r"\b(?:http(?:/\d(?:\.\d)?)?|status(?:[\s_]+code)?)\s*[:=]?\s*"
_AUTH_ERROR_RE = re.compile(
    r"\b(?:invalid_grant|unauthorized|token_expired"
    r"|authentication_failed"
    r"|refresh_token_(?:expired|invalidated|reused|revoked))\b"
    r"|\b(?:login|authentication)[\s_]+required\b"
    r"|\bre[- ]?(?:authenticate|log\s*in)\b"
    r"|\b(?:not\s+logged\s+in|(?:please|must)\s+log\s*in|(?:log\s*in|sign\s+in)\s+again)\b"
    rf"|{HTTP_STATUS_PREFIX}401\b",
    re.IGNORECASE,
)


def _error_indicates_login(err: object, depth: int = 0) -> bool:
    if isinstance(err, str):
        return bool(_AUTH_ERROR_RE.search(err))
    if depth > 3:
        return False
    if isinstance(err, list):
        return any(_error_indicates_login(val, depth + 1) for val in err)
    if not isinstance(err, Mapping):
        return False
    info = err.get("codexErrorInfo")
    return (
        401 in (err.get("code"), err.get("httpStatusCode"))
        or (isinstance(info, Mapping) and "unauthorized" in info)
        or any(
            _error_indicates_login(val, depth + 1)
            for val in err.values()
            if isinstance(val, (str, Mapping, list))
        )
    )


def rpc_refresh_needs_login(reply: Mapping[str, Any] | None) -> bool:
    """Return whether a provider RPC refresh reply indicates revoked/expired auth."""
    if reply is None:
        return False
    if err := reply.get("error"):
        return _error_indicates_login(err)
    result = reply.get("result")
    return (
        isinstance(result, Mapping)
        and result.get("account") is None
        and result.get("requiresOpenaiAuth") is True
    )


class RefreshError(Exception):
    """Raised when a private provider home cannot refresh or validate its token."""

    def __init__(self, message: str, *, needs_login: bool = False) -> None:
        super().__init__(message)
        self.needs_login = needs_login


@dataclass(frozen=True, slots=True)
class LeaseContext:
    """Options passed when issuing proxy placeholder credentials.

    Adapters call `on_turn` when they hold the account's home, before they read it.
    """

    force_refresh: bool = False
    on_turn: Callable[[], None] = field(default=lambda: None, repr=False)


@dataclass(frozen=True, slots=True)
class IssuedCredential:
    """Proxy placeholder payload plus daemon-only real token metadata.

    `access_token` is retained strictly in daemon memory for transparent proxy
    injection and is never serialized to clients.
    """

    provider: Provider
    account_id: str
    payload: dict[str, Any] = field(repr=False)
    sha: str
    expires_at: float | None = None
    email: str | None = None
    org: str | None = None
    chatgpt_account_id: str | None = None
    machine_ids: Mapping[str, str] = _EMPTY_IDS
    access_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class AccountMeta:
    """Non-secret cached identity, plan, reset credits, and usage metadata."""

    email: str | None = None
    org: str | None = None
    plan: str | None = None
    reset_credits: ResetCreditsSummary | None = None


@dataclass(frozen=True, slots=True)
class ProviderCommands:
    """Optional per-provider runner command overrides (used in tests)."""

    claude: Command | None = None
    codex: Command | None = None
    agy: Command | None = None


DEFAULT_PROVIDER_COMMANDS = ProviderCommands()


class ProviderAdapter(Protocol):
    """Common interface implemented by Claude, Codex, and Agy adapters."""

    account_id: str
    provider: Provider
    home: str

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        """Read and normalize usage from the private home."""

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        """Issue a secret-free proxy placeholder payload and refresh if due."""

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        """Run one hello probe and return `(outcome, snapshot, why)`."""

    def metadata(self) -> AccountMeta:
        """Return latest cached non-secret metadata."""

    def group_disabled(self, group: str) -> bool:
        """Return whether every known bucket for an `agy` probe group is disabled."""

    def update_config(self, cfg: Config) -> None:
        """Apply a hot-reloaded `Config` snapshot to this adapter."""


def token_hash(value: str) -> str:
    """Return a short non-reversible SHA-256 prefix safe for logs and comparisons."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


@contextlib.contextmanager
def run_lock(home: str) -> Generator[int, None, None]:
    """Acquire an exclusive flock on `<realpath(home)>.run.lock`."""
    real_home = os.path.realpath(home)
    parent = os.path.dirname(real_home)
    if parent:
        os.makedirs(parent, mode=0o700, exist_ok=True)
    fd = os.open(real_home + ".run.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _valid_pattern(pat: re.Pattern[str], value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    norm = value.strip().lower()
    return norm if pat.fullmatch(norm) else None


def _ensure_installation_id_locked(
    provider: Provider, real_home: str
) -> dict[str, str]:
    if provider == "codex":
        return _ensure_uuid_id(
            os.path.join(real_home, "installation_id"),
            "codex_installation_id",
        )
    if provider == "agy":
        return _ensure_uuid_id(
            os.path.join(real_home, ".gemini", "antigravity-cli", "installation_id"),
            "agy_installation_id",
        )
    raise ValueError(f"unsupported machine-id provider: {provider!r}")


def read_claude_config(cfg_path: str) -> dict[str, Any] | None:
    """Read `.claude.json` as a dict, `{}` if missing, or `None` if invalid."""
    try:
        raw, _ = read_regular_file(cfg_path, follow_symlinks=True)
        doc = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as err:
        if is_local_resource_error(err):
            raise
        return None
    return doc if isinstance(doc, dict) else None


def ensure_claude_ids_in_doc(
    cfg_path: str, doc: dict[str, Any] | None
) -> dict[str, str]:
    """Ensure `userID` and `machineID` exist in a parsed `.claude.json` dict."""
    if doc is None:
        return {}
    uid = _valid_pattern(_HEX64_RE, doc.get("userID"))
    mid = _valid_pattern(_HEX64_RE, doc.get("machineID"))
    changed = False
    if uid is None:
        uid = os.urandom(32).hex()
        doc["userID"] = uid
        changed = True
    if mid is None:
        mid = os.urandom(32).hex()
        doc["machineID"] = mid
        changed = True
    if changed:
        try:
            atomic_write_json(cfg_path, doc, fsync=True)
        except OSError:
            return {}
    return {"claude_user_id": uid, "claude_machine_id": mid}


def _ensure_uuid_id(path: str, key: str) -> dict[str, str]:
    val: str | None = None
    try:
        raw, _ = read_regular_file(path, max_bytes=128)
    except (OSError, ValueError):
        val = None
    else:
        val = _valid_pattern(_UUID_RE, raw.decode("utf-8", errors="replace"))
    if val is None:
        val = str(uuid.uuid4())
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        atomic_write_bytes(path, val.encode("ascii"), fsync=True)
    return {key: val}


class BaseAdapter:
    """Shared state and metadata helpers for lazy provider adapters."""

    provider: Provider
    default_command: Command

    def __init__(
        self,
        acct: AccountConfig,
        cfg: Config,
        *,
        command: Command | None = None,
        clock: Callable[[], float] = time.time,
        run_timeout_s: float = 60.0,
    ) -> None:
        self.account_id = acct.spec.id
        self.home = os.path.realpath(acct.home)
        self._cfg = cfg
        self._command = command or self.default_command
        self._clock = clock
        self._timeout = run_timeout_s
        self._lock = threading.Lock()
        self._meta = AccountMeta()
        self._login_id: str | None = None
        self._plan_is_live = False
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.home, 0o700)

    def metadata(self) -> AccountMeta:
        with self._lock:
            return self._meta

    def group_disabled(self, group: str) -> bool:
        del group
        return False

    def update_config(self, cfg: Config) -> None:
        with self._lock:
            self._cfg = cfg

    def _current_cfg(self) -> Config:
        with self._lock:
            return self._cfg

    def _ensure_machine_ids_locked(self) -> Mapping[str, str]:
        if not os.path.isdir(self.home):
            return _EMPTY_IDS
        try:
            ids = _ensure_installation_id_locked(self.provider, self.home)
        except OSError:
            return _EMPTY_IDS
        return MappingProxyType(ids) if ids else _EMPTY_IDS

    def _login_snap(self, at: float, detail: str | None) -> UsageSnapshot:
        return UsageSnapshot(
            self.account_id, self.provider, "needs_login", at, error_detail=detail
        )

    def _on_login_change_locked(self) -> None:
        pass

    def _bind_identity_locked(self, identity: str | None) -> None:
        if identity is None:
            return
        if self._login_id is not None and self._login_id != identity:
            self._meta = AccountMeta()
            self._plan_is_live = False
            self._on_login_change_locked()
        self._login_id = identity

    def _set_meta(
        self,
        *,
        email: str | None = None,
        org: str | None = None,
        identity: str | None = None,
    ) -> None:
        with self._lock:
            self._bind_identity_locked(identity)
            self._meta = replace(
                self._meta,
                email=email or self._meta.email,
                org=org or self._meta.org,
            )

    def _set_plan_credits(
        self,
        *,
        plan: str | None = None,
        fallback_plan: str | None = None,
        reset_credits: Any = _UNSET,
        identity: str | None = None,
    ) -> None:
        live = plan.strip() if isinstance(plan, str) else None
        fb = fallback_plan.strip() if isinstance(fallback_plan, str) else None
        with self._lock:
            self._bind_identity_locked(identity)
            new_plan = self._meta.plan
            if live:
                new_plan = live
                self._plan_is_live = True
            elif fb and not self._plan_is_live:
                new_plan = fb
            self._meta = replace(
                self._meta,
                plan=new_plan,
                reset_credits=(
                    self._meta.reset_credits
                    if reset_credits is _UNSET
                    else reset_credits
                ),
            )


class JsonLineProcess:
    """Line-oriented JSON subprocess running in its own process group."""

    def __init__(
        self,
        argv: list[str],
        env: Mapping[str, str],
        cwd: str,
        lock_fd: int | None,
    ) -> None:
        self._output, writer = socket.socketpair()
        try:
            with writer:
                self.proc = subprocess.Popen(
                    argv,
                    env=dict(env),
                    cwd=cwd,
                    pass_fds=(lock_fd,) if lock_fd is not None else (),
                    stdin=subprocess.PIPE,
                    stdout=writer.fileno(),
                    stderr=subprocess.DEVNULL,
                    text=True,
                    start_new_session=True,
                )
        except BaseException:
            self._output.close()
            raise
        self.cv = threading.Condition()
        self.done = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _on_message(self, msg: dict[str, Any]) -> None:
        del msg

    def _wait(self, pred: Callable[[], bool], end: float) -> bool:
        with self.cv:
            while not pred() and not self.done and time.monotonic() < end:
                self.cv.wait(min(0.5, max(0.0, end - time.monotonic())))
            return pred()

    def _read_loop(self) -> None:
        with self._output.makefile(errors="replace") as stdout:
            for line in stdout:
                try:
                    obj = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(obj, dict):
                    with self.cv:
                        self._on_message(obj)
                        self.cv.notify_all()
        with self.cv:
            self.done = True
            self.cv.notify_all()

    def send_json(self, obj: Mapping[str, Any]) -> bool:
        """Write one JSON line to child stdin; return `False` on write failure."""
        stdin = cast(IO[str], self.proc.stdin)
        try:
            stdin.write(json.dumps(obj) + "\n")
            stdin.flush()
        except OSError:
            return False
        return True

    def close(self, end: float) -> None:
        """Stop the process group and finish dispatching its output before return."""
        with contextlib.suppress(OSError):
            cast(IO[str], self.proc.stdin).close()
        with contextlib.suppress(ProcessLookupError):
            self._wait_group(min(end, time.monotonic() + _EXIT_S))
            os.killpg(self.proc.pid, signal.SIGTERM)
            self._wait_group(time.monotonic() + _KILL_S)
            os.killpg(self.proc.pid, signal.SIGKILL)
            self._wait_group(time.monotonic() + _EXIT_S)
        self.proc.wait()
        if self._reader.is_alive():
            self._output.shutdown(socket.SHUT_RD)
            self._reader.join()
        self._output.close()

    def _wait_group(self, until: float) -> None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(max(0.0, until - time.monotonic()))
        while time.monotonic() < until:
            os.killpg(self.proc.pid, 0)
            time.sleep(0.05)
