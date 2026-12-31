"""Validated settings and loopback management API client for account contribution."""

from __future__ import annotations

import ipaddress
import os
import pwd
import shutil
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import quote, urlsplit

from cliproxycli._validate import (
    KEY_LEN,
    check,
    check_keys,
    check_list,
    check_nul,
    check_value,
    is_base_url,
    is_key,
    is_str,
    is_table,
    need,
)
from cliproxycli.config import Config, format_base_url, load_config
from cliproxycli.files import require_private
from cliproxycli.telemetry import (
    CLAUDE_TELEMETRY_ENV_KEY,
    CLAUDE_TELEMETRY_ENV_VAL,
)

TEST_SCRATCH = "cliproxycli-contribute-test-"
ContributeMode = Literal["test", "production"]

_CONTRIBUTE_KEYS = {
    "mode",
    "state",
    "config",
    "hosts",
    "socket",
    "peer_user",
    "login_argv",
    "login_env",
    "codex_login_argv",
    "agy_login_argv",
    "management_url",
    "management_key",
}


def _is_program(argv: tuple[str, ...]) -> bool:
    return (
        len(argv) == 1
        and os.path.isabs(argv[0])
        and os.path.isfile(argv[0])
        and os.access(argv[0], os.X_OK)
    )


def _is_loopback_url(url: str) -> bool:
    if not is_base_url(url):
        return False
    host = (urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _default_agy() -> str | None:
    found = shutil.which("agy")
    if found:
        return found
    home = os.environ.get("HOME", "")
    candidate = os.path.join(home, ".local", "bin", "agy")
    return candidate if home and _is_program((candidate,)) else None


def validate_management_settings(management_url: str, management_key: str) -> None:
    """Validate that the management API targets loopback with a valid bearer key."""
    if not isinstance(management_url, str) or not _is_loopback_url(management_url):
        raise ValueError("management_url must be a loopback http/https base URL")
    if not isinstance(management_key, str) or not is_key(management_key):
        raise ValueError(
            f"management_key must be {KEY_LEN[0]:d} to {KEY_LEN[1]:d} "
            "visible ASCII chars"
        )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, *_args: Any, **_kwargs: Any
    ) -> urllib.request.Request | None:
        return None


def management_post(base_url: str, key: str, path: str) -> None:
    """Send an authenticated POST to `cliproxyclid` loopback management API."""
    validate_management_settings(base_url, key)
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=b"{}",
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=30) as resp:
            status = resp.status
    except OSError:
        raise RuntimeError(f"management {path} failed") from None
    if status != 200:
        raise RuntimeError(f"management {path} failed")


def _parse_str_field(raw: dict[str, Any], key: str, *, required: bool = True) -> str:
    where = "contribute"
    if required:
        need(where, raw, key)
    val = raw.get(key, "")
    check(where, key, val, "a string", is_str)
    check_nul(where, key, val)
    return cast(str, val)


def _parse_argv_field(
    raw: dict[str, Any], key: str, default_bin: str | None
) -> tuple[str, ...]:
    if key not in raw:
        return (default_bin,) if default_bin else ()
    val = raw[key]
    check_list("contribute", key, val, "a string", is_str)
    for idx, item in enumerate(val, 1):
        check_nul("contribute", f"{key} item {idx:d}", item)
    return tuple(val)


def _parse_env_field(raw: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    if "login_env" not in raw:
        return ()
    env_raw = raw["login_env"]
    check("contribute", "login_env", env_raw, "a table", is_table)
    out: list[tuple[str, str]] = []
    for key, val in env_raw.items():
        check("contribute", "login_env key", key, "a string", is_str)
        check_nul("contribute", "login_env key", key)
        check("contribute", f"login_env.{key}", val, "a string", is_str)
        check_nul("contribute", f"login_env.{key}", val)
        out.append((key, val))
    return tuple(out)


def _resolve_management(raw: dict[str, Any], pool_cfg: Config) -> tuple[str, str]:
    mgmt_url = _parse_str_field(raw, "management_url", required=False)
    mgmt_key = _parse_str_field(raw, "management_key", required=False)
    if not mgmt_url and pool_cfg.management.enabled:
        mgmt_url = format_base_url(pool_cfg.management.listen, pool_cfg.management.port)
    if not mgmt_key and pool_cfg.management.enabled:
        mgmt_key = pool_cfg.management.key
    return mgmt_url, mgmt_key


@dataclass(frozen=True, slots=True)
class Settings:
    """Process-level configuration and subprocess environments for contribution."""

    mode: ContributeMode
    state: Path
    config: Path
    hosts: tuple[str, ...]
    socket: str
    peer_uid: int
    management_url: str = ""
    management_key: str = field(default="", repr=False)
    login_argv: tuple[str, ...] = ()
    login_env: tuple[tuple[str, str], ...] = ()
    codex_login_argv: tuple[str, ...] = ()
    agy_login_argv: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Settings:
        """Read, resolve management defaults, and validate `contribute.toml`."""
        with open(os.path.expanduser(os.fspath(path)), "rb") as stream:
            top = tomllib.load(stream)
            if top.get("management_key"):
                require_private(path, os.fstat(stream.fileno()).st_mode)
        check_keys("contribute", top, _CONTRIBUTE_KEYS)
        mode = cast(ContributeMode, _parse_str_field(top, "mode"))
        state_raw = _parse_str_field(top, "state")
        check_value("contribute", "state", state_raw, "non-empty", bool)
        state = Path(os.path.expanduser(state_raw)).resolve()
        config_str = _parse_str_field(top, "config")
        check_value("contribute", "config", config_str, "non-empty", bool)
        config_raw = Path(os.path.expanduser(config_str))
        if config_raw.is_symlink():
            raise ValueError("invalid paths or command")
        config = config_raw.resolve()
        hosts_raw = top.get("hosts")
        need("contribute", top, "hosts")
        check_list("contribute", "hosts", hosts_raw, "a string", is_str)
        hosts = tuple(cast(list[str], hosts_raw))
        sock_path = _parse_str_field(top, "socket")
        peer_user = _parse_str_field(top, "peer_user", required=False) or "caddy"
        peer_uid = pwd.getpwnam(peer_user).pw_uid
        pool_cfg = load_config(config)
        mgmt_url, mgmt_key = _resolve_management(top, pool_cfg)
        cfg = cls(
            mode=mode,
            state=state,
            config=config,
            hosts=hosts,
            socket=sock_path,
            peer_uid=peer_uid,
            management_url=mgmt_url,
            management_key=mgmt_key,
            login_argv=_parse_argv_field(top, "login_argv", shutil.which("claude")),
            login_env=_parse_env_field(top),
            codex_login_argv=_parse_argv_field(
                top, "codex_login_argv", shutil.which("codex")
            ),
            agy_login_argv=_parse_argv_field(top, "agy_login_argv", _default_agy()),
        )
        cfg.validate(pool_cfg)
        return cfg

    def validate(self, pool_cfg: Config) -> None:
        """Fail closed unless paths, mode, commands, and management API are valid."""
        if self.mode not in ("test", "production") or not self.hosts:
            raise ValueError("invalid mode or hosts")
        if not all(h and all(c.isalnum() or c in ".-" for c in h) for h in self.hosts):
            raise ValueError("invalid host")
        if not self.socket or "\0" in self.socket:
            raise ValueError("invalid socket path")
        if self.config.is_symlink() or not self.login_argv:
            raise ValueError("invalid paths or command")
        validate_management_settings(self.management_url, self.management_key)
        self.validate_pool_config(pool_cfg)
        if self.mode == "production":
            self._validate_production_commands()

    def validate_pool_config(self, pool_cfg: Config) -> None:
        """Re-enforce test-mode scratch path bounds on a loaded pool config."""
        if self.mode != "test":
            return
        tmp_root = Path("/tmp").resolve()
        paths = [
            self.config.resolve(),
            self.state.resolve(),
            Path(pool_cfg.state_dir).resolve(),
            *(Path(account.home).resolve() for account in pool_cfg.accounts),
        ]
        for path in paths:
            if not path.is_relative_to(tmp_root):
                raise ValueError("test paths must be contribute test scratch")
            parts = path.relative_to(tmp_root).parts
            if not parts or not parts[0].startswith(TEST_SCRATCH):
                raise ValueError("test paths must be contribute test scratch")

    def _validate_production_commands(self) -> None:
        if (
            self.login_env
            or not _is_program(self.login_argv)
            or not all(
                _is_program(argv)
                for argv in (self.codex_login_argv, self.agy_login_argv)
                if argv
            )
        ):
            raise ValueError(
                "production needs login_argv of one absolute executable, no login_env"
            )

    def reload(self) -> None:
        """Hot-reload `cliproxyclid` via `POST /v1/management/reload`."""
        management_post(
            self.management_url, self.management_key, "/v1/management/reload"
        )

    def refresh_account(self, pool_id: str) -> None:
        """Notify `cliproxyclid` to refresh credentials and usage for `pool_id`."""
        path = f"/v1/management/accounts/{quote(pool_id, safe='')}/refresh"
        management_post(self.management_url, self.management_key, path)

    def claude_environment(self, home: Path) -> dict[str, str]:
        """Return isolated telemetry-off environment for Claude login in `home`."""
        env = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
        env.update(
            HOME=str(home),
            CLAUDE_CONFIG_DIR=str(home),
            DISABLE_AUTOUPDATER="1",
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        )
        env.update(dict(self.login_env))
        env[CLAUDE_TELEMETRY_ENV_KEY] = CLAUDE_TELEMETRY_ENV_VAL
        return env

    def codex_environment(self, home: Path) -> dict[str, str]:
        """Return isolated environment for Codex login in `home`."""
        env = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
        env.update(
            HOME=str(home),
            CODEX_HOME=str(home),
            BROWSER="/bin/true",
            NO_COLOR="1",
        )
        env.update(dict(self.login_env))
        return env

    def agy_environment(self, home: Path) -> dict[str, str]:
        """Return isolated file-storage environment for Antigravity login in `home`."""
        env = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
        env.update(
            HOME=str(home),
            BROWSER="/bin/true",
            AGY_CLI_DISABLE_AUTO_UPDATE="true",
            SSH_CONNECTION="127.0.0.1 0 127.0.0.1 0",
            NO_COLOR="1",
        )
        env.update(dict(self.login_env))
        env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] = "1"
        env["AGY_ACP_FORCE_FILE_TOKEN_STORAGE"] = "1"
        return env
