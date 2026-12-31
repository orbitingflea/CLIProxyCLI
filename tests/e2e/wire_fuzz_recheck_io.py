"""TOML config validation, atomic state persistence, and locking for rechecks."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import shlex
import sys
import tomllib
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from e2e.wire_fuzz_recheck_policy import (
    DEFAULT_COOLDOWN_S,
    DEFAULT_DURATION_S,
    DEFAULT_KEEP_PASSING_RUNS,
    DEFAULT_TIMEOUT_GRACE_S,
    DEFAULT_UTC_MIDNIGHT_BUFFER_S,
    STATE_SCHEMA_VERSION,
    ProviderState,
)
from e2e.wire_fuzz_spec import VALID_PROVIDERS

_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class RecheckConfig:
    """Validated configuration for the version-change wire-fuzz recheck runner."""

    providers: tuple[str, ...] = VALID_PROVIDERS
    duration_s: float = DEFAULT_DURATION_S
    cooldown_s: float = DEFAULT_COOLDOWN_S
    workers: int | None = None
    seed: int | None = None
    state_dir: Path | None = None
    runs_dir: Path | None = None
    bin_dir: str | None = None
    python_bin: str | None = None
    runner_cmd: tuple[str, ...] = ()
    probe_via_runner: bool = False
    no_daemon: bool = False
    skip_credits_fuzz: bool = False
    allow_utc_midnight: bool = False
    utc_midnight_buffer_s: float = DEFAULT_UTC_MIDNIGHT_BUFFER_S
    alert_cmd: tuple[str, ...] = ()
    keep_passing_runs: int = DEFAULT_KEEP_PASSING_RUNS
    timeout_grace_s: float = DEFAULT_TIMEOUT_GRACE_S

    @property
    def effective_state_dir(self) -> Path:
        return self.state_dir if self.state_dir is not None else default_state_dir()

    @property
    def effective_runs_dir(self) -> Path:
        return (
            self.runs_dir
            if self.runs_dir is not None
            else self.effective_state_dir / "runs"
        )

    @property
    def effective_python_bin(self) -> str:
        if self.python_bin:
            return self.python_bin
        return "python3" if self.runner_cmd else sys.executable


_ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(f.name for f in fields(RecheckConfig))


def default_state_dir() -> Path:
    """Return portable XDG state directory for recheck state and run artifacts."""
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(os.path.expanduser(xdg)) if xdg else Path.home() / ".local" / "state"
    return base / "cliproxycli" / "wire-fuzz-recheck"


def sanitize_segment(value: str) -> str:
    """Convert an arbitrary string into a safe single path component."""
    cleaned = _SAFE_SEGMENT_RE.sub("_", value).strip("._")
    return cleaned[:48] or "unknown"


def write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically with `fsync` and restricted permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = (json.dumps(payload, indent=2, sort_keys=False) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def load_state(path: Path) -> dict[str, ProviderState]:
    """Load persisted per-provider state; fail closed on malformed state files."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"state file {path} must contain a JSON object")
    schema = raw.get("schema_version")
    if schema != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported state schema_version={schema!r} in {path} "
            f"(expected {STATE_SCHEMA_VERSION})"
        )
    raw_providers = raw.get("providers")
    if not isinstance(raw_providers, dict):
        raise ValueError(f"state file {path} missing 'providers' object")
    out: dict[str, ProviderState] = {}
    for prov, entry in raw_providers.items():
        if prov not in VALID_PROVIDERS:
            raise ValueError(f"unknown provider {prov!r} in state file {path}")
        if not isinstance(entry, dict):
            raise ValueError(f"state entry for {prov!r} must be an object")
        out[prov] = ProviderState.from_dict(prov, entry)
    return out


def save_state(path: Path, states: Mapping[str, ProviderState]) -> None:
    """Persist per-provider recheck state atomically."""
    payload = {
        "schema_version": STATE_SCHEMA_VERSION,
        "providers": {k: v.to_dict() for k, v in sorted(states.items())},
    }
    write_atomic_json(path, payload)


@contextlib.contextmanager
def acquire_recheck_lock(lock_path: Path) -> Generator[None, None, None]:
    """Acquire a non-blocking exclusive `flock` lock to prevent overlapping runs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError(
                f"another wire-fuzz recheck holds lock {lock_path}"
            ) from err
        yield
    finally:
        os.close(fd)


def parse_cmd_tokens(raw: Any, field_name: str) -> tuple[str, ...]:
    """Parse an optional command prefix from a string or list of strings."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        tokens = tuple(shlex.split(raw))
    elif isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        tokens = tuple(raw)
    else:
        raise ValueError(f"{field_name} must be a string or list of strings")
    if any(not tok for tok in tokens):
        raise ValueError(f"{field_name} must not contain empty tokens")
    return tokens


def runner_placeholders(tokens: Sequence[str]) -> set[str]:
    """Return the supported placeholders used by a runner command."""
    names = {name for token in tokens for name in _PLACEHOLDER_RE.findall(token)}
    if unknown := names - {"provider", "out_dir"}:
        raise ValueError(f"unsupported runner_cmd placeholder: {{{min(unknown)}}}")
    return names


def validate_providers_list(raw: Any) -> tuple[str, ...]:
    """Validate and deduplicate a provider list preserving order."""
    if isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        items = [p.strip() for p in raw if p.strip()]
    else:
        raise ValueError(
            "providers must be a comma-separated string or list of strings"
        )
    if not items:
        raise ValueError("providers must not be empty")
    seen: list[str] = []
    for prov in items:
        if prov not in VALID_PROVIDERS:
            raise ValueError(
                f"unknown provider {prov!r} (valid: {', '.join(VALID_PROVIDERS)})"
            )
        if prov not in seen:
            seen.append(prov)
    return tuple(seen)


def load_toml_config(path: Path) -> dict[str, Any]:
    """Read an optional TOML configuration file."""
    with open(path, "rb") as stream:
        return tomllib.load(stream)


def validate_config(raw: Mapping[str, Any]) -> RecheckConfig:
    """Validate merged config dictionary into a typed `RecheckConfig`."""
    unknown = sorted(set(raw) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
    providers = (
        validate_providers_list(raw["providers"])
        if raw.get("providers") is not None
        else VALID_PROVIDERS
    )
    workers_raw = raw.get("workers")
    seed_raw = raw.get("seed")
    runner_cmd = parse_cmd_tokens(raw.get("runner_cmd"), "runner_cmd")
    placeholders = runner_placeholders(runner_cmd)
    probe_via_runner = _exact_bool(
        raw.get("probe_via_runner", False), "probe_via_runner"
    )
    if probe_via_runner and not runner_cmd:
        raise ValueError("probe_via_runner requires runner_cmd")
    if probe_via_runner and "out_dir" in placeholders:
        raise ValueError(
            "probe_via_runner cannot be combined with '{out_dir}' in runner_cmd"
        )
    return RecheckConfig(
        providers=providers,
        duration_s=_non_neg_float(
            raw.get("duration_s", DEFAULT_DURATION_S), "duration_s"
        ),
        cooldown_s=_non_neg_float(
            raw.get("cooldown_s", DEFAULT_COOLDOWN_S), "cooldown_s"
        ),
        workers=None if workers_raw is None else _pos_int(workers_raw, "workers"),
        seed=None if seed_raw is None else _exact_int(seed_raw, "seed"),
        state_dir=_opt_path(raw.get("state_dir"), "state_dir"),
        runs_dir=_opt_path(raw.get("runs_dir"), "runs_dir"),
        bin_dir=_opt_nonempty_str(raw.get("bin_dir"), "bin_dir"),
        python_bin=_opt_nonempty_str(raw.get("python_bin"), "python_bin"),
        runner_cmd=runner_cmd,
        probe_via_runner=probe_via_runner,
        no_daemon=_exact_bool(raw.get("no_daemon", False), "no_daemon"),
        skip_credits_fuzz=_exact_bool(
            raw.get("skip_credits_fuzz", False), "skip_credits_fuzz"
        ),
        allow_utc_midnight=_exact_bool(
            raw.get("allow_utc_midnight", False), "allow_utc_midnight"
        ),
        utc_midnight_buffer_s=_non_neg_float(
            raw.get("utc_midnight_buffer_s", DEFAULT_UTC_MIDNIGHT_BUFFER_S),
            "utc_midnight_buffer_s",
        ),
        alert_cmd=parse_cmd_tokens(raw.get("alert_cmd"), "alert_cmd"),
        keep_passing_runs=_non_neg_int(
            raw.get("keep_passing_runs", DEFAULT_KEEP_PASSING_RUNS),
            "keep_passing_runs",
        ),
        timeout_grace_s=_non_neg_float(
            raw.get("timeout_grace_s", DEFAULT_TIMEOUT_GRACE_S), "timeout_grace_s"
        ),
    )


def _exact_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean")
    return val


def _exact_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val


def _pos_int(val: Any, name: str) -> int:
    num = _exact_int(val, name)
    if num < 1:
        raise ValueError(f"{name} must be >= 1")
    return num


def _non_neg_int(val: Any, name: str) -> int:
    num = _exact_int(val, name)
    if num < 0:
        raise ValueError(f"{name} must be >= 0")
    return num


def _non_neg_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return num


def _opt_path(val: Any, name: str) -> Path | None:
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty path string")
    return Path(os.path.expanduser(val))


def _opt_nonempty_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return os.path.expanduser(val) if name == "bin_dir" else val.strip()


def _resolve_local_file(root: Path, candidate: Path) -> str | None:
    try:
        resolved = candidate.resolve()
        if resolved.is_relative_to(root) and resolved.is_file():
            return str(resolved)
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _clean_path(raw: str) -> Path | None:
    return None if "\x00" in raw else Path(os.path.normpath(raw))


def _remap_copied_path(
    raw: Any,
    remote_dir: str | None,
    local_dir: Path,
    fallback: Path | None = None,
) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    raw_p = _clean_path(raw)
    rem_p = _clean_path(remote_dir) if remote_dir else None
    if raw_p is not None and rem_p is not None:
        try:
            rel = raw_p.relative_to(rem_p)
        except ValueError:
            rel = None
        if rel is not None and rel != Path("."):
            hit = _resolve_local_file(local_dir, local_dir / rel)
            if hit is not None:
                return hit
    if fallback is not None:
        try:
            fb_root = fallback.parent.resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if fb_root.is_relative_to(local_dir):
            return _resolve_local_file(fb_root, fallback)
    return None


def _localize_reproducers(
    raw_repros: Any, remote_dir: str | None, local_dir: Path
) -> tuple[list[str] | None, bool, bool]:
    if not isinstance(raw_repros, list):
        return None, False, False
    failures_dir = local_dir / "wire_fuzz" / "failures"
    remapped: list[str] = []
    localized = False
    for item in raw_repros:
        if not isinstance(item, str) or not item:
            continue
        p = _clean_path(item)
        fb = (
            failures_dir / p.name
            if p is not None
            and p.parent.name == "failures"
            and p.name not in ("", ".", "..")
            else None
        )
        hit = _remap_copied_path(item, remote_dir, local_dir, fb)
        localized = localized or hit is not None
        val = hit if hit is not None else item
        if val not in remapped:
            remapped.append(val)
    return remapped, remapped != raw_repros, localized


def localize_runner_result(
    res: dict[str, Any], run_dir: Path, *, from_disk: bool
) -> bool:
    """Remap remote checkout paths in `res` to copied files inside `run_dir`."""
    local_dir = run_dir.resolve()
    raw_remote = res.get("run_dir")
    remote_dir = raw_remote if isinstance(raw_remote, str) and raw_remote else None
    remapped, changed, localized = _localize_reproducers(
        res.get("reproducers"), remote_dir, local_dir
    )
    if remapped is not None and changed:
        res["reproducers"] = remapped
    for section, key, rel in (
        ("wire_fuzz", "summary_path", Path("wire_fuzz/summary.json")),
        ("wire_fuzz", "log", Path("wire_fuzz.log")),
        ("credits_fuzz", "log", Path("credits_fuzz.log")),
    ):
        sub = res.get(section)
        if not isinstance(sub, dict):
            continue
        hit = _remap_copied_path(sub.get(key), remote_dir, local_dir, local_dir / rel)
        if hit is not None:
            localized = True
            if hit != sub.get(key):
                sub[key] = hit
                changed = True
    if (from_disk or localized) and remote_dir is not None:
        local_s = str(local_dir)
        if remote_dir != local_s:
            res["run_dir"] = local_s
            changed = True
    return changed
