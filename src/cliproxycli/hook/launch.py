"""Mounts, launch environment, arguments, and proxy settings for a session."""

from __future__ import annotations

from collections.abc import Sequence
from os.path import join
from typing import Any, NamedTuple

from cliproxycli._forwarder_shared import forwarder_port
from cliproxycli.hook import container as ct
from cliproxycli.hook.http_client import parse_base_url
from cliproxycli.hook.link_check import PROVIDER_DOTDIR
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_USAGE,
    HookConfig,
    HookError,
)
from cliproxycli.telemetry import (
    CLAUDE_TELEMETRY_ENV_KEY,
    CLAUDE_TELEMETRY_ENV_VAL,
    CODEX_TELEMETRY_ARGS,
)

COMMAND_KINDS = ("cli", "acp")
DEFAULT_NO_PROXY = "localhost,127.0.0.1,::1"
_BAD_CRED_CHARS = frozenset({":", "@", "/", "\\", "?", "#"})
_BAD_HOST_CHARS = frozenset({"@", "/", "\\", "?", "#"})
_CLAUDE_ENV: dict[str, str] = {
    CLAUDE_TELEMETRY_ENV_KEY: CLAUDE_TELEMETRY_ENV_VAL,
}
_AGY_ACP_EXTRA_ARGS: tuple[str, ...] = ("--disable-telemetry",)
_AGY_ENV: dict[str, str] = {
    "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
    "AGY_ACP_FORCE_FILE_TOKEN_STORAGE": "1",
}


class LaunchTarget(NamedTuple):
    """Target home directory and sandbox RO template mounts."""

    home: str
    ro_mounts: Sequence[dict[str, Any]] = ()


def _valid_cred_token(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw or not raw.isascii():
        return None
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch in _BAD_CRED_CHARS for ch in raw):
        return None
    return raw


def _valid_proxy_host(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw:
        return None
    host = raw[1:-1] if raw.startswith("[") and raw.endswith("]") else raw
    if not host or "[" in host or "]" in host:
        return None
    if any(
        ch.isspace()
        or ord(ch) <= 0x20
        or 0x7F <= ord(ch) <= 0x9F
        or ch in _BAD_HOST_CHARS
        for ch in host
    ):
        return None
    return host


def resolve_proxy_host_port(
    cfg: HookConfig, proxy_info: dict[str, Any], provider: str = ""
) -> tuple[str, int]:
    """Resolve proxy `(host, port)` from `cfg.proxy_url` or daemon metadata."""
    if cfg.proxy_url:
        try:
            if cfg.proxy_url.startswith("local:"):
                base = cfg.proxy_url.removeprefix("local:")
                if not base.isdecimal() or len(base) > 5:
                    raise ValueError("expected local:PORT")
                return "127.0.0.1", forwarder_port(int(base), provider)
            host, port, prefix = parse_base_url(cfg.proxy_url)
        except ValueError as err:
            raise HookError(
                EXIT_USAGE, "invalid_proxy_url", {"detail": str(err)}
            ) from err
        if prefix:
            raise HookError(
                EXIT_USAGE,
                "invalid_proxy_url",
                {"detail": "proxy_url must not include a path"},
            )
        return host, port
    host = _valid_proxy_host(proxy_info.get("host"))
    raw_port = proxy_info.get("port")
    if (
        host is None
        or not isinstance(raw_port, int)
        or isinstance(raw_port, bool)
        or not 1 <= raw_port <= 65535
    ):
        raise HookError(EXIT_DAEMON_ERROR, "invalid_proxy_response")
    return host, raw_port


def prepare_proxy_env(
    cfg: HookConfig, acq: dict[str, Any], provider: str = ""
) -> tuple[dict[str, str], str]:
    """Build proxy launch env vars and persist the trusted proxy CA bundle."""
    proxy_info = acq.get("proxy")
    if not isinstance(proxy_info, dict):
        raise HookError(EXIT_DAEMON_ERROR, "invalid_proxy_response")
    username = _valid_cred_token(proxy_info.get("username"))
    password = _valid_cred_token(proxy_info.get("password"))
    if username is None or password is None:
        raise HookError(EXIT_DAEMON_ERROR, "invalid_proxy_response")
    host, port = resolve_proxy_host_port(cfg, proxy_info, provider)
    fmt_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    proxy_url = f"http://{username}:{password}@{fmt_host}:{port:d}"
    try:
        ca_pem = proxy_info.get("ca_pem")
        ca_path = ct.write_proxy_ca_bundle(cfg.containers_root, ca_pem)
    except (OSError, ValueError) as err:
        raise HookError(
            EXIT_DAEMON_ERROR, "invalid_proxy_ca", {"detail": str(err)}
        ) from err
    proxy_env = {
        "HTTPS_PROXY": proxy_url,
        "NO_PROXY": DEFAULT_NO_PROXY,
        "SSL_CERT_FILE": ca_path,
    }
    if provider == "claude":
        proxy_env["CLAUDE_CODE_GZIP_REQUEST_BODIES"] = "1"
    return proxy_env, ca_path


def _build_host_launch(
    provider: str,
    host_config_dir: str,
    mount_dst: str,
    command_kind: str,
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    if provider == "claude":
        return [], {"CLAUDE_CONFIG_DIR": host_config_dir, **_CLAUDE_ENV}, []
    if provider == "codex":
        return [], {"CODEX_HOME": host_config_dir}, list(CODEX_TELEMETRY_ARGS)
    if command_kind == "acp":
        return (
            [],
            dict(_AGY_ENV),
            [
                "--gemini-dir",
                host_config_dir,
                "--app-data-dir",
                "antigravity-cli",
                *_AGY_ACP_EXTRA_ARGS,
            ],
        )
    return (
        [{"src": host_config_dir, "dst": mount_dst, "rw": True}],
        dict(_AGY_ENV),
        [],
    )


def build_mounts_and_env(
    provider: str,
    host_config_dir: str,
    target: LaunchTarget,
    mode: str = "host",
    *,
    command_kind: str = "cli",
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Build `(mounts, env, extra_args)` for host or sandbox launch mode."""
    mount_dst = join(target.home, PROVIDER_DOTDIR[provider])
    if mode == "host":
        return _build_host_launch(provider, host_config_dir, mount_dst, command_kind)
    mounts: list[dict[str, Any]] = [
        {"src": host_config_dir, "dst": mount_dst, "rw": True},
        *target.ro_mounts,
    ]
    if provider == "claude":
        return mounts, {"CLAUDE_CONFIG_DIR": mount_dst, **_CLAUDE_ENV}, []
    if provider == "codex":
        return mounts, {}, list(CODEX_TELEMETRY_ARGS)
    extra_args = list(_AGY_ACP_EXTRA_ARGS) if command_kind == "acp" else []
    return mounts, dict(_AGY_ENV), extra_args
