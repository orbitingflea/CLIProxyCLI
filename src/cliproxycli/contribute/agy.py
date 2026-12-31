"""Antigravity (`agy`) login driver, token validation, cleanup, and adoption."""

from __future__ import annotations

import itertools
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from cliproxycli.contribute.common import (
    LOG,
    AccountIdentity,
    CodeLogin,
    LoginFiles,
    callback_code,
    oauth_state,
    remove_except,
)
from cliproxycli.contribute.settings import Settings
from cliproxycli.files import read_regular_file
from cliproxycli.providers.agy import TOKEN_FILE
from cliproxycli.providers.login_files import AgyToken, parse_agy_token
from cliproxycli.tokens import PLACEHOLDER_AGY_REFRESH_TOKEN

AUTH_URL = re.compile(rb"https://accounts\.google\.com/o/oauth2/auth\?[^\s<>\"\\]+")
CALLBACK = "https://antigravity.google/oauth-callback"
PLAIN_CODE = re.compile(r"[\w./~-]{1,2048}")
TOKEN_PARTS = Path(TOKEN_FILE).parts


def _token_paths(home: Path, *, required: bool = False) -> list[Path]:
    paths = [home]
    for part in TOKEN_PARTS:
        paths.append(paths[-1] / part)
    if any(p.is_symlink() for p in paths):
        raise ValueError("symlink in agy home")
    if required and not paths[-1].is_file():
        raise ValueError("missing login")
    return paths


def _email(token: AgyToken) -> str:
    email = token.email or ""
    if len(email) > 512 or "@" not in email or re.search(r"[\s\x00-\x1f]", email):
        raise ValueError("invalid identity")
    return email


def _new_login(home: Path) -> AgyToken:
    path = _token_paths(home, required=True)[-1]
    token = parse_agy_token(read_regular_file(path)[0])
    if not token.access or token.refresh in ("", PLACEHOLDER_AGY_REFRESH_TOKEN):
        raise ValueError("missing login")
    return token


def clean_agy_home(home: Path) -> None:
    """Remove agy runtime files and links in `home`, keeping only the token file."""
    paths = _token_paths(home, required=True)
    for folder, keep in itertools.pairwise(paths):
        remove_except(folder, keep.name)
    for folder in paths[:-1]:
        folder.chmod(0o700)
    paths[-1].chmod(0o600)


def agy_identity(home: Path) -> AccountIdentity:
    """Extract validated non-secret Antigravity identity from `home`."""
    email = _email(_new_login(home))
    return AccountIdentity(
        provider="agy",
        account_uuid=email.lower(),
        account_email=email,
        name_seed=email,
        plan_tier="agy",
    )


def _existing_login(path: Path) -> AgyToken | None:
    try:
        return parse_agy_token(read_regular_file(path)[0])
    except FileNotFoundError:
        return None


def agy_home_uuid(home: str) -> str | None:
    """Read the lowercased `id_token_email` from an existing home, following links."""
    try:
        login = _existing_login(Path(os.path.realpath(Path(home) / TOKEN_FILE)))
        return _email(login).lower() if login is not None else None
    except (OSError, ValueError):
        return None


def prepare_agy(target: Path, source_home: Path) -> LoginFiles:
    new = _new_login(source_home)
    email = _email(new).lower()
    paths = _token_paths(target)
    old = _existing_login(paths[-1])
    if old is not None and _email(old).lower() != email:
        raise ValueError("the home belongs to another account")
    for folder in paths[1:-1]:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.chmod(0o700)
    if old is not None and old.refresh:
        LOG.info("agy: replacing %s with %s", old.refresh_sha, new.refresh_sha)
    return LoginFiles((paths[-1], new.data))


def _auth_state(url: str) -> str | None:
    parts = urlsplit(url)
    query = parse_qs(parts.query, keep_blank_values=True)
    if parts.fragment or query.get("redirect_uri") != [CALLBACK]:
        return None
    return oauth_state(query)


class AgyLogin(CodeLogin):
    """One disposable agy home and `agy acp --login --disable-telemetry` process."""

    provider = "agy"
    link = AUTH_URL

    def _command(
        self, settings: Settings, home: Path
    ) -> tuple[list[str], dict[str, str]]:
        if not settings.agy_login_argv:
            raise RuntimeError("agy login unavailable")
        argv = [*settings.agy_login_argv, "acp", "--login", "--disable-telemetry"]
        return argv, settings.agy_environment(home)

    def _use_link(self, link: bytes) -> bool:
        url = link.decode("ascii", errors="ignore")
        state = _auth_state(url)
        if state is None:
            return False
        self.url, self.state = url, state
        return True

    def accepts(self, value: str) -> bool:
        """Return whether `value` is a valid code or callback URL for this session."""
        if not value or len(value) > 4600 or re.search(r"\s", value):
            return False
        if PLAIN_CODE.fullmatch(value):
            return True
        parts = urlsplit(value)
        return (
            value.startswith(CALLBACK + "?")
            and not parts.fragment
            and bool(callback_code(parts.query, self.state))
        )
