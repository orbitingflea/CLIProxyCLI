"""Pure domain models, CLI version probing, and 24h rate-limit recheck policy."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from e2e.wire_fuzz_spec import CASE_TIMEOUT_S

DEFAULT_DURATION_S: float = 600.0
DEFAULT_COOLDOWN_S: float = 86400.0
DEFAULT_COOLDOWN_JITTER_S: float = 120.0
DEFAULT_KEEP_PASSING_RUNS: int = 5
DEFAULT_TIMEOUT_GRACE_S: float = CASE_TIMEOUT_S + 60.0
DEFAULT_UTC_MIDNIGHT_BUFFER_S: float = DEFAULT_TIMEOUT_GRACE_S
PROBE_TIMEOUT_S: float = 15.0
STATE_SCHEMA_VERSION: int = 1
_MAX_DEFAULT_COOLDOWN_JITTER_FRACTION: float = 0.05

_CLAUDE_PROBE_ENV: dict[str, str] = {"DISABLE_TELEMETRY": "1"}
_SEMVER_RE = re.compile(
    r"(?<![A-Za-z0-9_])v?(\d+\.\d+\.\d+(?:-[A-Za-z0-9._-]+)?(?:\+[A-Za-z0-9._-]+)?)\b"
)

DecisionAction = Literal[
    "run",
    "skip_unchanged",
    "skip_rate_limited",
    "skip_utc_midnight",
    "probe_error",
]
AttemptStatus = Literal["running", "passed", "failed", "error", "version_mismatch"]


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Observed CLI version (plus optional companion versions) for one provider."""

    provider: str
    ok: bool
    version: str | None = None
    extras: tuple[tuple[str, str], ...] = ()
    fingerprint: str | None = None
    binary_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "extras": dict(self.extras)}

    @classmethod
    def from_dict(cls, provider: str, doc: object) -> ProbeResult:
        """Decode a worker observation for the requested provider."""
        if not isinstance(doc, Mapping) or doc.get("provider") != provider:
            return cls(provider, False, error=f"invalid probe result for {provider}")
        path = doc.get("binary_path")
        binary = path if isinstance(path, str) else None
        version = doc.get("version")
        if doc.get("ok") is not True or not isinstance(version, str) or not version:
            error = doc.get("error")
            return cls(
                provider,
                False,
                binary_path=binary,
                error=error if isinstance(error, str) else "version probe failed",
            )
        raw_extras = doc.get("extras", {})
        if not isinstance(raw_extras, Mapping) or not all(
            isinstance(field, str) and field.strip()
            for pair in raw_extras.items()
            for field in pair
        ):
            return cls(provider, False, error="invalid companion versions")
        extras = tuple(sorted(raw_extras.items()))
        fingerprint = build_fingerprint(version, extras)
        if doc.get("fingerprint") not in (None, fingerprint):
            return cls(provider, False, error="inconsistent probe fingerprint")
        return cls(provider, True, version, extras, fingerprint, binary_path=binary)


@dataclass(frozen=True, slots=True)
class ProviderState:
    """Persisted recheck pass and rate-limit record for one provider."""

    provider: str
    last_passed_version: str | None = None
    last_passed_fingerprint: str | None = None
    last_passed_at: float | None = None
    last_attempt_at: float | None = None
    last_attempt_version: str | None = None
    last_attempt_fingerprint: str | None = None
    last_attempt_status: str | None = None
    last_run_dir: str | None = None
    last_reproducers: tuple[str, ...] = ()
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "last_reproducers": list(self.last_reproducers)}

    @classmethod
    def from_dict(cls, provider: str, doc: Mapping[str, Any]) -> ProviderState:
        raw_repros = doc.get("last_reproducers", [])
        if not isinstance(raw_repros, list) or not all(
            isinstance(x, str) for x in raw_repros
        ):
            raise ValueError(f"invalid last_reproducers for {provider}")
        return cls(
            provider=provider,
            last_passed_version=_opt_str(doc, "last_passed_version"),
            last_passed_fingerprint=_opt_str(doc, "last_passed_fingerprint"),
            last_passed_at=_opt_float(doc, "last_passed_at"),
            last_attempt_at=_opt_float(doc, "last_attempt_at"),
            last_attempt_version=_opt_str(doc, "last_attempt_version"),
            last_attempt_fingerprint=_opt_str(doc, "last_attempt_fingerprint"),
            last_attempt_status=_opt_str(doc, "last_attempt_status"),
            last_run_dir=_opt_str(doc, "last_run_dir"),
            last_reproducers=tuple(raw_repros),
            last_error=_opt_str(doc, "last_error"),
        )


@dataclass(frozen=True, slots=True)
class ProviderDecision:
    """Pure trigger decision for one provider before executing any subprocess."""

    provider: str
    action: DecisionAction
    reason: str
    probe: ProbeResult
    retry_after_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "action": self.action,
            "reason": self.reason,
            "probe": self.probe.to_dict(),
        }
        if self.retry_after_s is not None:
            out["retry_after_s"] = round(self.retry_after_s, 1)
        return out


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Typed completion outcome folded into `ProviderState`."""

    started_at: float
    finished_at: float
    run_dir: Path
    status: AttemptStatus
    executed_version: str | None = None
    executed_fingerprint: str | None = None
    reproducers: tuple[str, ...] = ()
    error: str | None = None


def build_fingerprint(version: str, extras: tuple[tuple[str, str], ...] = ()) -> str:
    """Combine primary CLI version with sorted companion tool versions."""
    if not extras:
        return version
    suffix = "+".join(f"{k}={v}" for k, v in sorted(extras))
    return f"{version}+{suffix}"


def parse_version_output(raw: str) -> str | None:
    """Extract a canonical version token from a CLI `--version` response."""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return None
    for line in lines:
        match = _SEMVER_RE.search(line)
        if match is not None:
            return match.group(1)
    return lines[0][:120]


def _probe_binary_version(
    name: str,
    *,
    bin_dir: str | None,
    extra_env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    search_path = (
        f"{bin_dir}:{os.environ.get('PATH', '')}" if bin_dir else os.environ.get("PATH")
    )
    resolved = shutil.which(name, path=search_path)
    if resolved is None:
        return None, None, f"{name} binary not found on PATH"
    env = {**os.environ, **extra_env} if extra_env else None
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=PROBE_TIMEOUT_S,
            check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        return resolved, None, f"{name} --version failed: {type(err).__name__}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        msg = detail[-1][:160] if detail else f"exit code {proc.returncode}"
        return resolved, None, f"{name} --version exited {proc.returncode}: {msg}"
    version = parse_version_output(proc.stdout or proc.stderr)
    if not version:
        return resolved, None, f"{name} --version produced empty output"
    return resolved, version, None


def probe_provider_version(
    provider: str,
    *,
    bin_dir: str | None = None,
) -> ProbeResult:
    """Probe the installed version of `claude`, `codex`, or `agy`."""
    extra_env = _CLAUDE_PROBE_ENV if provider == "claude" else None
    resolved, version, error = _probe_binary_version(
        provider, bin_dir=bin_dir, extra_env=extra_env
    )
    if error is not None or version is None:
        return ProbeResult(
            provider=provider,
            ok=False,
            binary_path=resolved,
            error=error or f"{provider} version unavailable",
        )
    extras: list[tuple[str, str]] = []
    if provider == "claude":
        _, bun_ver, bun_err = _probe_binary_version("bun", bin_dir=bin_dir)
        if bun_err is None and bun_ver is not None:
            extras.append(("bun", bun_ver))
    extra_tuple = tuple(sorted(extras))
    return ProbeResult(
        provider=provider,
        ok=True,
        version=version,
        extras=extra_tuple,
        fingerprint=build_fingerprint(version, extra_tuple),
        binary_path=resolved,
    )


def effective_cooldown_s(cooldown_s: float) -> float:
    """Return cooldown threshold after bounded startup and scheduler jitter slack."""
    cooldown = max(0.0, cooldown_s)
    jitter = min(
        DEFAULT_COOLDOWN_JITTER_S,
        cooldown * _MAX_DEFAULT_COOLDOWN_JITTER_FRACTION,
    )
    return max(0.0, cooldown - jitter)


def crosses_utc_midnight(
    now_ts: float,
    duration_s: float,
    buffer_s: float = DEFAULT_UTC_MIDNIGHT_BUFFER_S,
) -> bool:
    """Return True when `[now_ts, now_ts + duration_s + buffer_s]` crosses 00:00Z."""
    span = max(0.0, duration_s) + max(0.0, buffer_s)
    return int(now_ts // 86400) != int((now_ts + span) // 86400)


def decide_provider_action(
    probe: ProbeResult,
    state: ProviderState | None,
    cooldown_s: float,
    *,
    now_ts: float,
    force: bool = False,
) -> ProviderDecision:
    """Determine whether a provider should run, skip, or report probe error."""
    if not probe.ok or not probe.fingerprint or not probe.version:
        return ProviderDecision(
            provider=probe.provider,
            action="probe_error",
            reason=probe.error or "version probe failed",
            probe=probe,
        )
    if (
        not force
        and state is not None
        and state.last_passed_fingerprint == probe.fingerprint
    ):
        return ProviderDecision(
            provider=probe.provider,
            action="skip_unchanged",
            reason=f"version {probe.fingerprint} already passed",
            probe=probe,
        )
    if not force and state is not None and state.last_attempt_at is not None:
        elapsed = now_ts - state.last_attempt_at
        if elapsed < effective_cooldown_s(cooldown_s):
            reason = (
                f"rate-limited: clock moved backward by {int(-elapsed)}s "
                "since last attempt"
                if elapsed < 0.0
                else (
                    f"rate-limited: last attempt was {int(elapsed)}s ago "
                    f"(cooldown {int(cooldown_s)}s)"
                )
            )
            return ProviderDecision(
                provider=probe.provider,
                action="skip_rate_limited",
                reason=reason,
                probe=probe,
                retry_after_s=cooldown_s - elapsed,
            )
    if force:
        why = f"forced recheck for {probe.fingerprint}"
    elif state is None or state.last_passed_fingerprint is None:
        why = f"initial baseline recheck for {probe.fingerprint}"
    else:
        why = (
            f"version changed from {state.last_passed_fingerprint} "
            f"to {probe.fingerprint}"
        )
    return ProviderDecision(
        provider=probe.provider, action="run", reason=why, probe=probe
    )


def mark_attempt_started(
    prior: ProviderState | None,
    probe: ProbeResult,
    *,
    started_at: float,
    run_dir: Path,
) -> ProviderState:
    """Record an in-flight attempt before launching long fuzz work."""
    base = prior if prior is not None else ProviderState(provider=probe.provider)
    return replace(
        base,
        last_attempt_at=started_at,
        last_attempt_version=probe.version,
        last_attempt_fingerprint=probe.fingerprint,
        last_attempt_status="running",
        last_run_dir=str(run_dir),
        last_error=None,
    )


def apply_run_outcome(
    prior: ProviderState | None,
    probe: ProbeResult,
    outcome: RunOutcome,
) -> ProviderState:
    """Fold a completed run outcome into `ProviderState` without falsifying passes."""
    base = prior if prior is not None else ProviderState(provider=probe.provider)
    ver = outcome.executed_version or probe.version
    fp = outcome.executed_fingerprint or probe.fingerprint
    if outcome.status == "passed":
        base = replace(
            base,
            last_passed_version=ver,
            last_passed_fingerprint=fp,
            last_passed_at=outcome.finished_at,
        )
    return replace(
        base,
        last_attempt_at=outcome.started_at,
        last_attempt_version=ver,
        last_attempt_fingerprint=fp,
        last_attempt_status=outcome.status,
        last_run_dir=str(outcome.run_dir),
        last_reproducers=outcome.reproducers,
        last_error=outcome.error,
    )


def _opt_str(doc: Mapping[str, Any], key: str) -> str | None:
    val = doc.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"expected string or null for {key}")
    return val


def _opt_float(doc: Mapping[str, Any], key: str) -> float | None:
    val = doc.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected float or null for {key}")
    out = float(val)
    if out != out or out in (float("inf"), float("-inf")):
        raise ValueError(f"expected finite float for {key}")
    return out
