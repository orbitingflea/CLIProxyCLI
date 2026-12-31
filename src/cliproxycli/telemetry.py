"""Keep telemetry off in the provider CLIs."""

from __future__ import annotations

import json
import os

from cliproxycli.files import (
    atomic_write_bytes,
    encode_json_bytes,
    is_managed_content,
    read_regular_bytes,
    sync_managed_file,
)

CLAUDE_TELEMETRY_ENV_KEY = "DISABLE_TELEMETRY"
CLAUDE_TELEMETRY_ENV_VAL = "1"
CODEX_TELEMETRY_ARGS: tuple[str, ...] = ("-c", "analytics.enabled=false")


def lock_claude_settings_bytes(raw: bytes, *, only_if_present: bool = False) -> bytes:
    """Force `env.DISABLE_TELEMETRY="1"` in Claude settings JSON bytes."""
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as err:
        raise ValueError("invalid Claude settings JSON") from err
    if not isinstance(doc, dict):
        raise ValueError("Claude settings JSON root must be an object")
    raw_env = doc.get("env")
    already_locked = (
        isinstance(raw_env, dict)
        and raw_env.get(CLAUDE_TELEMETRY_ENV_KEY) == CLAUDE_TELEMETRY_ENV_VAL
    )
    if already_locked or (
        only_if_present
        and not (isinstance(raw_env, dict) and CLAUDE_TELEMETRY_ENV_KEY in raw_env)
    ):
        return raw
    env_map = dict(raw_env) if isinstance(raw_env, dict) else {}
    env_map[CLAUDE_TELEMETRY_ENV_KEY] = CLAUDE_TELEMETRY_ENV_VAL
    updated = dict(doc)
    updated["env"] = env_map
    return encode_json_bytes(updated) + b"\n"


def _rewrite_claude_settings_file(path: str, *, only_if_present: bool) -> None:
    raw = read_regular_bytes(path)
    if raw is None:
        raise OSError(f"cannot read Claude settings file: {path}")
    locked = lock_claude_settings_bytes(raw, only_if_present=only_if_present)
    if locked == raw:
        return
    if is_managed_content(path, raw):
        sync_managed_file(path, locked)
    else:
        atomic_write_bytes(path, locked, mode=0o600)


def _check_claude_settings_symlink(path: str) -> None:
    raw = read_regular_bytes(path, follow_symlinks=True)
    if raw is None:
        raise OSError(f"cannot read symlinked Claude settings file: {path}")
    if lock_claude_settings_bytes(raw, only_if_present=True) != raw:
        raise ValueError(
            f"symlinked Claude settings file overrides {CLAUDE_TELEMETRY_ENV_KEY}: "
            f"{path}"
        )


def enforce_claude_telemetry_settings(
    host_config_dir: str, *, replace_symlinks: bool = True
) -> None:
    """Ensure `$CLAUDE_CONFIG_DIR/settings*.json` cannot re-enable telemetry."""
    if os.path.islink(os.path.normpath(host_config_dir)):
        raise OSError(f"refusing symlinked Claude config dir: {host_config_dir}")
    os.makedirs(host_config_dir, mode=0o700, exist_ok=True)
    settings_path = os.path.join(host_config_dir, "settings.json")
    if os.path.islink(settings_path):
        if replace_symlinks:
            sync_managed_file(settings_path, lock_claude_settings_bytes(b"{}"))
        else:
            _check_claude_settings_symlink(settings_path)
    elif not os.path.lexists(settings_path):
        sync_managed_file(settings_path, lock_claude_settings_bytes(b"{}"))
    else:
        _rewrite_claude_settings_file(settings_path, only_if_present=False)
    local_path = os.path.join(host_config_dir, "settings.local.json")
    if os.path.islink(local_path):
        if replace_symlinks:
            os.unlink(local_path)
        else:
            _check_claude_settings_symlink(local_path)
    elif os.path.lexists(local_path):
        _rewrite_claude_settings_file(local_path, only_if_present=True)
