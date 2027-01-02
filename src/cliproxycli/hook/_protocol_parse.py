"""Pure request and response schema validation for `cliproxycli-hook`."""

from __future__ import annotations

from typing import Any

from cliproxycli.hook import container as ct
from cliproxycli.hook import launch
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_USAGE,
    HookConfig,
    HookError,
    parse_credential,
    resolve_path,
)

_LANES = ("long", "short", "call")
_MODES = ("host", "sandbox")


def _req_protocol_v1(doc: dict[str, Any]) -> None:
    ver = doc.get("v")
    if ver != 1 or isinstance(ver, bool):
        raise HookError(EXIT_USAGE, "unsupported_version", {"version": ver})


def _opt_str(doc: dict[str, Any], key: str) -> str | None:
    val = doc.get(key)
    if val is None:
        return None
    if isinstance(val, str):
        return val or None
    raise HookError(EXIT_USAGE, "invalid_field", {"field": key})


def _req_nonempty_str(doc: dict[str, Any], key: str) -> str:
    val = _opt_str(doc, key)
    if val is None:
        raise HookError(EXIT_USAGE, "invalid_field", {"field": key})
    return val


def _parse_alternate_providers(raw: Any, primary: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise HookError(EXIT_USAGE, "invalid_field", {"field": "alternate_providers"})
    out: list[str] = []
    for item in raw:
        if item not in ct.PROVIDERS:
            raise HookError(EXIT_USAGE, "invalid_provider", {"provider": item})
        if item != primary and item not in out:
            out.append(item)
    return tuple(out)


def _choice(
    doc: dict[str, Any], key: str, default: str, allowed: tuple[str, ...]
) -> str:
    val = _opt_str(doc, key) or default
    if val not in allowed:
        raise HookError(EXIT_USAGE, f"invalid_{key}", {key: val})
    return val


def _opt_bool(doc: dict[str, Any], key: str) -> bool:
    val = doc.get(key, False)
    if not isinstance(val, bool):
        raise HookError(EXIT_USAGE, "invalid_field", {"field": key})
    return val


def _parse_prepare_input(cfg: HookConfig, req: dict[str, Any]) -> dict[str, Any]:
    _req_protocol_v1(req)
    session_id = _req_nonempty_str(req, "session_id")
    provider = _req_nonempty_str(req, "provider")
    if provider not in ct.PROVIDERS:
        raise HookError(EXIT_USAGE, "invalid_provider", {"provider": provider})
    mode = _choice(req, "mode", "host", _MODES)
    target_home = _opt_str(req, "target_home") or (
        "" if mode == "sandbox" else cfg.host_home
    )
    if not target_home:
        raise HookError(EXIT_USAGE, "missing_target_home", {"mode": "sandbox"})
    ephemeral, expire_idle = _opt_bool(req, "ephemeral"), _opt_bool(req, "expire_idle")
    if ephemeral and expire_idle:
        raise HookError(
            EXIT_USAGE, "conflicting_fields", {"fields": ["ephemeral", "expire_idle"]}
        )
    return {
        "lease_id": ct.safe_id(session_id),
        "provider": provider,
        "alternate_providers": _parse_alternate_providers(
            req.get("alternate_providers"), provider
        ),
        "lane": _choice(req, "lane", "long", _LANES),
        "mode": mode,
        "command_kind": _choice(req, "command_kind", "cli", launch.COMMAND_KINDS),
        "target_home": resolve_path(target_home),
        "ephemeral": ephemeral,
        "expire_idle": expire_idle,
        "model": _opt_str(req, "model"),
        "cwd": _opt_str(req, "cwd"),
        "resume_id": _opt_str(req, "resume_id"),
        "fork_source_dir": _opt_str(req, "fork_source_dir"),
    }


def _parse_acquire_response(
    acq: dict[str, Any],
    expected_provider: str,
    alternates: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any]]:
    selected = acq.get("provider", expected_provider)
    if (
        not isinstance(selected, str)
        or selected not in (expected_provider, *alternates)
        or (cred := parse_credential(selected, acq.get("credential"))) is None
    ):
        raise HookError(EXIT_DAEMON_ERROR, "invalid_daemon_response")
    return selected, cred
