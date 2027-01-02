"""Configuration resolution, platform guard, error types, and local lease state."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib
import json
import os
import stat
import sys
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, TextIO

from cliproxycli.files import atomic_write_json, require_private
from cliproxycli.hook.container import EXPIRE_IDLE_MARKER, safe_id
from cliproxycli.hook.container_links import (
    EPHEMERAL_MARKER,
    LEASES_DIR,
    clear_staged_creds,
)
from cliproxycli.hook.lease_record import (
    LeaseRecord,
    opt_positive_timeout,
    opt_str,
)
from cliproxycli.hook.link_check import container_dir_name
from cliproxycli.tokens import validate_proxy_placeholder_payload

EXIT_USAGE = 2
EXIT_NO_ACCOUNT = 75
EXIT_DAEMON_ERROR = 76
EXIT_UNSUPPORTED_PLATFORM = 78
DEFAULT_SERVER_URL = "http://127.0.0.1:8731"
DEFAULT_CLIENT_TIMEOUT_S = 30.0
LAST_ACCOUNT_FILE = ".last_account.json"


def write_json_line(stream: TextIO, obj: Mapping[str, Any]) -> None:
    """Write one compact JSON line to `stream` and flush."""
    stream.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


class HookError(RuntimeError):
    """Structured hook failure mapped to a dedicated CLI exit code."""

    def __init__(
        self,
        exit_code: int,
        error: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(error)
        self.exit_code = exit_code
        self.error = error
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """Return a secret-free structured error dict suitable for stderr JSON."""
        return {"v": 1, "error": self.error, **self.details}


def ensure_linux() -> None:
    """Fail fast on non-Linux hosts because per-session isolation requires Linux."""
    if sys.platform != "linux":
        raise HookError(
            EXIT_UNSUPPORTED_PLATFORM,
            "unsupported_platform",
            {"platform": sys.platform, "supported": "linux"},
        )


@dataclass(slots=True)
class HookConfig:
    """Runtime connection and directory settings for `cliproxycli-hook`."""

    server_url: str
    client_key: str = field(repr=False)
    containers_root: str
    host_home: str
    timeout_s: float = DEFAULT_CLIENT_TIMEOUT_S
    proxy_url: str | None = None


def _require_private(path: str, stream: TextIO) -> None:
    try:
        require_private(path, os.fstat(stream.fileno()).st_mode)
    except ValueError as err:
        raise HookError(EXIT_USAGE, "unsafe_file_mode", {"detail": str(err)}) from err


def _read_key_file(path: str) -> str:
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as stream:
            _require_private(path, stream)
            return stream.read().strip()
    except UnicodeError as err:
        raise HookError(
            EXIT_USAGE,
            "key_file_unreadable",
            {"detail": "key file is not valid UTF-8"},
        ) from err
    except OSError as err:
        raise HookError(
            EXIT_USAGE, "key_file_unreadable", {"detail": str(err)}
        ) from err


def hook_config_path(host_home: str, env: Mapping[str, str]) -> tuple[str, bool]:
    """Return `(expanded_path, is_explicit)` for `hook.json`."""
    explicit = env.get("CLIPROXYCLI_HOOK_CONFIG")
    if explicit:
        return os.path.expanduser(explicit), True
    xdg = env.get("XDG_CONFIG_HOME") or os.path.join(host_home, ".config")
    return os.path.expanduser(os.path.join(xdg, "cliproxycli", "hook.json")), False


def read_hook_file(host_home: str, env: Mapping[str, str]) -> dict[str, Any]:
    """Read and validate `hook.json`, failing loud when present or explicit."""
    cfg_path, explicit = hook_config_path(host_home, env)
    try:
        with open(cfg_path, encoding="utf-8") as stream:
            try:
                doc = json.load(stream)
            except json.JSONDecodeError as err:
                raise HookError(
                    EXIT_USAGE,
                    "invalid_hook_config",
                    {
                        "path": cfg_path,
                        "detail": f"{err.msg} (line {err.lineno}, col {err.colno})",
                    },
                ) from err
            if not isinstance(doc, dict):
                raise HookError(
                    EXIT_USAGE,
                    "invalid_hook_config",
                    {
                        "path": cfg_path,
                        "detail": "hook config must be a JSON object",
                    },
                )
            if doc.get("key"):
                _require_private(cfg_path, stream)
            return doc
    except FileNotFoundError as err:
        if explicit or os.path.islink(cfg_path):
            raise HookError(
                EXIT_USAGE, "hook_config_not_found", {"path": cfg_path}
            ) from err
        return {}
    except UnicodeError as err:
        raise HookError(
            EXIT_USAGE,
            "hook_config_unreadable",
            {"path": cfg_path, "detail": "hook config is not valid UTF-8"},
        ) from err
    except OSError as err:
        raise HookError(
            EXIT_USAGE,
            "hook_config_unreadable",
            {"path": cfg_path, "detail": err.strerror or type(err).__name__},
        ) from err


def parse_credential(provider: str, cred: Any) -> dict[str, Any] | None:
    if not isinstance(cred, dict) or cred.get("provider") not in (None, provider):
        return None
    payload = cred.get("payload")
    if not isinstance(payload, dict) or (
        provider == "claude" and not isinstance(payload.get("credentials"), dict)
    ):
        return None
    try:
        validate_proxy_placeholder_payload(provider, payload)
    except ValueError:
        return None
    return cred


def _resolve_key(
    opts: Mapping[str, str],
    src_env: Mapping[str, str],
    file_cfg: Mapping[str, Any],
    *,
    require_key: bool,
) -> str:
    if not require_key:
        return ""
    if opts.get("key_file"):
        key = _read_key_file(opts["key_file"])
    elif src_env.get("CLIPROXYCLI_KEY"):
        key = src_env["CLIPROXYCLI_KEY"]
    elif src_env.get("CLIPROXYCLI_KEY_FILE"):
        key = _read_key_file(src_env["CLIPROXYCLI_KEY_FILE"])
    else:
        kf = opt_str(file_cfg.get("key_file"))
        key = _read_key_file(kf) if kf else (opt_str(file_cfg.get("key")) or "")
    if not key:
        raise HookError(EXIT_USAGE, "missing_client_key")
    return key


def _resolve_timeout_s(
    opts: Mapping[str, str],
    src_env: Mapping[str, str],
    file_cfg: Mapping[str, Any],
) -> float:
    for mapping, key in (
        (opts, "timeout_s"),
        (src_env, "CLIPROXYCLI_TIMEOUT_S"),
        (file_cfg, "timeout_s"),
    ):
        if key in mapping:
            val = opt_positive_timeout(mapping[key])
            if val is None:
                raise HookError(EXIT_USAGE, "invalid_timeout_s")
            return val
    return DEFAULT_CLIENT_TIMEOUT_S


def resolve_path(raw: str) -> str:
    """Expand `~` and resolve `..` through symlinks while keeping logical paths."""
    path = os.path.expanduser(raw)
    return (
        os.path.realpath(path) if ".." in path.split(os.sep) else os.path.abspath(path)
    )


def resolve_hook_config(
    overrides: Mapping[str, str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    require_key: bool = True,
) -> HookConfig:
    """Resolve `HookConfig` from CLI overrides, env vars, or `hook.json`."""
    opts = {} if overrides is None else overrides
    src_env = os.environ if env is None else env
    home = resolve_path(
        opts.get("home")
        or src_env.get("CLIPROXYCLI_HOME")
        or src_env.get("HOME")
        or os.path.expanduser("~")
    )
    file_cfg = read_hook_file(home, src_env)
    url = (
        opts.get("url")
        or src_env.get("CLIPROXYCLI_URL")
        or opt_str(file_cfg.get("url"))
        or DEFAULT_SERVER_URL
    )
    proxy_url = (
        opts.get("proxy_url")
        or src_env.get("CLIPROXYCLI_PROXY_URL")
        or opt_str(file_cfg.get("proxy_url"))
    )
    key = _resolve_key(opts, src_env, file_cfg, require_key=require_key)
    root = resolve_path(
        opts.get("containers_dir")
        or src_env.get("CLIPROXYCLI_CONTAINERS_DIR")
        or opt_str(file_cfg.get("containers_dir"))
        or os.path.join(home, ".agent-containers")
    )
    timeout_s = _resolve_timeout_s(opts, src_env, file_cfg)
    return HookConfig(url, key, root, home, timeout_s=timeout_s, proxy_url=proxy_url)


def lease_record_path(containers_root: str, lease_id: str) -> str:
    return os.path.join(containers_root, LEASES_DIR, f"{safe_id(lease_id)}.json")


def _lease_entry(
    path: str, dir_fd: int | None, *, strict_io: bool
) -> tuple[dict[str, Any] | None, float]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            doc = json.loads(stream.read()) if stat.S_ISREG(info.st_mode) else None
            return (doc, info.st_mtime) if isinstance(doc, dict) else (None, 0)
    except (ValueError, IsADirectoryError):
        return None, 0
    except OSError as err:
        if strict_io and err.errno != errno.ELOOP:
            raise
        return None, 0


def read_lease_file(
    path: str, *, dir_fd: int | None = None, strict_io: bool = False
) -> dict[str, Any] | None:
    return _lease_entry(path, dir_fd, strict_io=strict_io)[0]


def read_lease_record(
    path: str,
    *,
    dir_fd: int | None = None,
    strict_io: bool = False,
    default_lease_id: str | None = None,
) -> LeaseRecord | None:
    doc = read_lease_file(path, dir_fd=dir_fd, strict_io=strict_io)
    return (
        LeaseRecord.from_dict(doc, default_lease_id=default_lease_id)
        if doc is not None
        else None
    )


def load_lease_record(containers_root: str, lease_id: str) -> dict[str, Any] | None:
    """Read a local lease metadata record, or return None if missing/invalid."""
    return read_lease_file(lease_record_path(containers_root, lease_id))


def save_lease_record(
    containers_root: str,
    lease_id: str,
    record: LeaseRecord | Mapping[str, Any],
) -> None:
    """Atomically persist local lease metadata at mode 0600."""
    path = lease_record_path(containers_root, lease_id)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    payload = record.to_dict() if isinstance(record, LeaseRecord) else dict(record)
    atomic_write_json(path, payload)


@contextlib.contextmanager
def lease_directory(root: str) -> Generator[int | None]:
    try:
        fd = os.open(os.path.join(root, LEASES_DIR), os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        yield None
        return
    try:
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _leases_flock(
    containers_root: str, lock_name: str, *, blocking: bool = True
) -> Generator[int | None]:
    fcntl = importlib.import_module("fcntl")
    path = os.path.join(containers_root, LEASES_DIR)
    os.makedirs(path, mode=0o700, exist_ok=True)
    with lease_directory(containers_root) as directory:
        if directory is None:
            raise FileNotFoundError(path)
        lock = os.open(
            lock_name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=directory
        )
        try:
            flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(lock, flags)
            except BlockingIOError:
                yield None
                return
            if not os.path.samestat(
                os.fstat(directory), os.stat(path, follow_symlinks=False)
            ):
                raise OSError("lease directory changed")
            yield directory
        finally:
            os.close(lock)


@contextlib.contextmanager
def leases_lock(containers_root: str) -> Generator[int]:
    """Lock the lease directory and yield its open descriptor."""
    with _leases_flock(containers_root, ".lock") as directory:
        assert directory is not None
        yield directory


def try_leases_lock(
    containers_root: str,
) -> contextlib.AbstractContextManager[int | None]:
    """Attempt a non-blocking `leases_lock`, yielding None if contended."""
    return _leases_flock(containers_root, ".lock", blocking=False)


def container_lock(
    containers_root: str, container_dir: str
) -> contextlib.AbstractContextManager[int | None]:
    """Acquire a striped per-container flock in the leases directory."""
    key = os.path.basename(container_dir.rstrip(os.sep))
    stripe = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()[0]
    return _leases_flock(containers_root, f".c-{stripe:02x}.lock")


@dataclass(slots=True)
class LeaseOwner:
    lease_id: str
    lease_epoch: int
    lease_token: str | None = field(repr=False)

    def record(
        self,
        directory: int,
        *,
        active: bool = True,
        provider: str | None = None,
    ) -> LeaseRecord:
        try:
            rec = read_lease_record(
                f"{self.lease_id}.json",
                dir_fd=directory,
                strict_io=True,
                default_lease_id=self.lease_id,
            )
        except FileNotFoundError:
            rec = None
        now = time.time()
        if (
            rec is None
            or (active and not self.lease_token)
            or not rec.matches_owner(self.lease_id, self.lease_epoch, self.lease_token)
            or (active and not rec.is_active(now=now))
            or (provider is not None and rec.provider != provider)
        ):
            raise HookError(EXIT_DAEMON_ERROR, "lease_superseded")
        if (
            active
            and (subdir := rec.config_realpath()) is not None
            and subdir in scan_leases(directory, now, exclude=self.lease_id).owners
        ):
            raise HookError(EXIT_DAEMON_ERROR, "lease_superseded")
        return rec

    @contextlib.contextmanager
    def credentials(
        self,
        root: str,
        directory: int,
        *,
        provider: str | None = None,
    ) -> Generator[tuple[LeaseRecord, str]]:
        rec = self.record(directory, provider=provider)
        with rec.open_config_dir(root) as path:
            yield rec, path

    def renew(
        self,
        root: str,
        expiry: float | None,
        *,
        still_valid: Callable[[], bool] | None = None,
    ) -> float | None:
        with leases_lock(root) as directory:
            if still_valid is not None and not still_valid():
                return None
            rec = self.record(directory)
            if not rec.has_safe_container(root):
                raise HookError(EXIT_DAEMON_ERROR, "lease_superseded")
            if expiry is None:
                return None
            local = rec.renew(expiry)
            save_lease_record(root, self.lease_id, rec)
            if rec.ephemeral:
                touch_marker(root, rec.container_dir, EPHEMERAL_MARKER)
            touch_marker(root, rec.container_dir, EXPIRE_IDLE_MARKER)
            return local


def touch_marker(root: str, cdir: str | None, marker: str) -> None:
    if cdir is None or (name := container_dir_name(root, cdir)) is None:
        return
    with contextlib.suppress(OSError):
        fd = os.open(
            os.path.join(root, name), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        try:
            os.utime(marker, dir_fd=fd, follow_symlinks=False)
        finally:
            os.close(fd)


@dataclass(slots=True)
class LeaseScan:
    owners: dict[str, str] = field(default_factory=dict)
    stale: dict[str, tuple[LeaseRecord, float]] = field(default_factory=dict)
    cleared: set[str] = field(default_factory=set)
    active: int = 0

    def clear_credentials(self, root: str, record: LeaseRecord) -> None:
        if record.provider is None:
            return
        with (
            contextlib.suppress(FileNotFoundError, NotADirectoryError),
            record.open_config_dir(root) as path,
        ):
            real = os.path.realpath(path)
            if real not in self.owners and real not in self.cleared:
                clear_staged_creds(root, record.provider, path)
                self.cleared.add(real)


def scan_leases(directory: int | None, now: float, exclude: str = "") -> LeaseScan:
    scan = LeaseScan()
    if directory is None:
        return scan
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json") or name[:-5] == exclude:
            continue
        try:
            doc, mtime = _lease_entry(name, directory, strict_io=True)
        except FileNotFoundError:
            continue
        rec = LeaseRecord.from_dict(doc, default_lease_id=name[:-5])
        if not rec.is_active(now=now):
            scan.stale[name] = rec, mtime
        else:
            scan.active += 1
            if rec.container_dir is not None:
                lid = rec.lease_id or name[:-5]
                scan.owners[os.path.realpath(rec.container_dir)] = lid
                if (subdir := rec.config_realpath()) is not None:
                    scan.owners[subdir] = lid
    return scan


def _can_remove_ephemeral(scan: LeaseScan | None, cdir: str | None) -> bool:
    if scan is None or cdir is None or os.path.realpath(cdir) in scan.owners:
        return False
    try:
        return stat.S_ISREG(os.lstat(os.path.join(cdir, EPHEMERAL_MARKER)).st_mode)
    except OSError:
        return False


def cleanup_local_release(
    root: str, owner: LeaseOwner, native_id: str | None = None
) -> bool:
    with leases_lock(root) as directory:
        rec = owner.record(directory, active=False)
        cdir, provider = rec.container_dir, rec.provider
        if (
            native_id
            and not rec.ephemeral
            and cdir is not None
            and provider is not None
        ):
            resume = importlib.import_module("cliproxycli.hook.resume")
            with contextlib.suppress(OSError):
                resume.register_native_link(root, provider, native_id, cdir)
        now = time.time()
        scan = None
        with contextlib.suppress(OSError):
            scan = scan_leases(directory, now, exclude=owner.lease_id)
        if scan is not None:
            scan.clear_credentials(root, rec)
        os.unlink(f"{owner.lease_id}.json", dir_fd=directory)
        if scan is not None and scan.stale:
            importlib.import_module("cliproxycli.hook.container_gc").prune_stale_leases(
                root, directory, scan, now
            )
        should_remove = rec.ephemeral and _can_remove_ephemeral(scan, cdir)
        if not should_remove:
            touch_marker(root, cdir, EXPIRE_IDLE_MARKER)
    if cdir is None or (provider != "claude" and not should_remove):
        return False
    with container_lock(root, cdir):
        if should_remove:
            with leases_lock(root) as directory:
                if _can_remove_ephemeral(scan_leases(directory, time.time()), cdir):
                    gc_mod = importlib.import_module("cliproxycli.hook.container_gc")
                    return bool(gc_mod.remove_container(root, cdir))
    return False


def next_request_seq(containers_root: str, *, count: int = 1) -> int:
    """Reserve `count` strictly increasing acquire sequence numbers."""
    with leases_lock(containers_root) as directory:
        fd = os.open(
            ".request_seq",
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("request sequence file is not a regular file")
            os.fchmod(fd, 0o600)
            raw_bytes = os.read(fd, 65)
            text = raw_bytes.decode("ascii", "replace").strip()
            if not raw_bytes:
                first = 1
            elif len(raw_bytes) <= 64 and text.isascii() and text.isdigit():
                first = int(text) + 1
            else:
                first = max(1, time.time_ns())
            last = first + count - 1
            if last >= (1 << 64):
                raise ValueError("request sequence counter overflow")
            data = f"{last:d}\n".encode("ascii")
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, data)
            os.ftruncate(fd, len(data))
            os.fsync(fd)
            return first
        finally:
            os.close(fd)
