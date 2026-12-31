"""Codex device-code OAuth login driver, auth validation, cleanup, and adoption."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from cliproxycli.contribute.common import (
    AccountIdentity,
    LoginFiles,
    LoginProcess,
    remove_except,
)
from cliproxycli.contribute.settings import Settings
from cliproxycli.files import read_regular_file
from cliproxycli.providers.login_files import (
    CodexAuth,
    parse_codex_auth,
    read_codex_auth,
)
from cliproxycli.providers.normalize import str_field
from cliproxycli.telemetry import CODEX_TELEMETRY_ARGS
from cliproxycli.tokens import PLACEHOLDER_CODEX_REFRESH_TOKEN

DEVICE_URL = re.compile(rb"https://auth\.openai\.com/codex/device(?=\s)")
USER_CODE = re.compile(rb"(?<![A-Za-z0-9-])([A-Z0-9]{4}-[A-Z0-9]{4,5})(?![A-Za-z0-9-])")


def _new_login(home: Path) -> tuple[bytes, CodexAuth]:
    if home.is_symlink():
        raise ValueError("symlink home")
    raw, _ = read_regular_file(home / "auth.json")
    login = parse_codex_auth(raw)
    if (
        not (login.access and login.refresh and str_field(login.tokens, "id_token"))
        or login.refresh == PLACEHOLDER_CODEX_REFRESH_TOKEN
    ):
        raise ValueError("missing login")
    if login.owner is None:
        raise ValueError("invalid identity")
    return raw, login


def clean_codex_home(home: Path) -> None:
    """Remove Codex runtime files and symlinks in `home`, keeping `auth.json`."""
    auth_path = home / "auth.json"
    if home.is_symlink() or auth_path.is_symlink():
        raise ValueError("symlink in home")
    if not auth_path.is_file():
        raise ValueError("missing login")
    remove_except(home, "auth.json")
    home.chmod(0o700)
    auth_path.chmod(0o600)


def codex_identity(home: Path) -> AccountIdentity:
    """Extract validated non-secret Codex identity from `<home>/auth.json`."""
    _, login = _new_login(home)
    email = login.email or ""
    if len(email) > 512 or any(ord(char) < 32 for char in email):
        raise ValueError("invalid identity")
    assert login.owner is not None
    return AccountIdentity(
        provider="codex",
        account_uuid=login.owner,
        account_email=email,
        name_seed=email or f"codex-{login.owner}",
        plan_tier="codex",
        older_uuid=login.workspace,
    )


def codex_home_uuid(home: str) -> str | None:
    """Read the login owner of an existing Codex private home."""
    try:
        login = read_codex_auth(home)
    except OSError:
        return None
    return login.owner if login is not None else None


def prepare_codex(target: Path, source_home: Path) -> LoginFiles:
    if target.is_symlink():
        raise ValueError("symlink home")
    raw, login = _new_login(source_home)
    auth_path = target / "auth.json"
    try:
        existing = parse_codex_auth(read_regular_file(auth_path)[0])
    except (FileNotFoundError, ValueError):
        existing = None
    if existing is not None and existing.owner not in (None, login.owner):
        raise ValueError("the home belongs to another account")
    return LoginFiles((auth_path, raw))


class CodexLogin(LoginProcess):
    """One disposable Codex home and `codex login --device-auth` subprocess."""

    provider = "codex"
    failure = "Login expired or canceled. Start again."
    stdin = subprocess.DEVNULL
    code = ""

    def _command(
        self, settings: Settings, home: Path
    ) -> tuple[list[str], dict[str, str]]:
        if not settings.codex_login_argv:
            raise RuntimeError("codex login unavailable")
        argv = [*settings.codex_login_argv, "login", "--device-auth"]
        return [*argv, *CODEX_TELEMETRY_ARGS], settings.codex_environment(home)

    def _scan(self, clean: bytes, at_eof: bool) -> bool:
        url = DEVICE_URL.search(clean)
        if url is None:
            return False
        code = USER_CODE.search(clean, url.end())
        if code is None or (code.end() == len(clean) and not at_eof):
            return False
        self.code = code.group(1).decode("ascii")
        self.url = url.group().decode("ascii")
        return True
