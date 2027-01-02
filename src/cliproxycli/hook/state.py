"""Configuration resolution, platform guard, error types, and JSON line output."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TextIO

from cliproxycli.files import require_private
from cliproxycli.hook.lease_record import (
    opt_positive_timeout,
    opt_str,
)
from cliproxycli.tokens import validate_proxy_placeholder_payload

EXIT_USAGE = 2
EXIT_NO_ACCOUNT = 75
EXIT_DAEMON_ERROR = 76
EXIT_UNSUPPORTED_PLATFORM = 78
DEFAULT_SERVER_URL = "http://127.0.0.1:8731"
DEFAULT_CLIENT_TIMEOUT_S = 30.0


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
    """Validate a proxy placeholder credential object for `provider`."""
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
