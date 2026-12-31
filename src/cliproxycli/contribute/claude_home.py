"""Claude private-home settings policy, scope restriction, identity, and adoption."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from cliproxycli._validate import finite
from cliproxycli.contribute.common import (
    AccountIdentity,
    LoginFiles,
    error_text,
    private_dir,
    remove_except,
)
from cliproxycli.files import (
    atomic_write_bytes,
    encode_json_bytes,
    read_json_object,
)
from cliproxycli.providers.base import token_hash
from cliproxycli.providers.normalize import str_field
from cliproxycli.telemetry import (
    enforce_claude_telemetry_settings,
    lock_claude_settings_bytes,
)
from cliproxycli.tokens import PLACEHOLDER_CLAUDE_REFRESH_TOKEN

CLAUDE_CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
CLAUDE_SCOPES: tuple[str, str] = ("user:profile", "user:inference")
CLAUDE_SETTINGS_POLICY: dict[str, Any] = {
    "disableClaudeAiConnectors": True,
    "syncClaudeAiPlugins": False,
    "disableRemoteControl": True,
}
_SETTINGS_NAME = "settings.json"
_KEPT_CLAUDE_FILES = frozenset({".credentials.json", ".claude.json", _SETTINGS_NAME})


def merge_claude_settings(config_dir: Path) -> None:
    """Enforce Claude policy and telemetry opt-out in `settings.json`."""
    private_dir(config_dir)
    settings_path = config_dir / _SETTINGS_NAME
    try:
        value = read_json_object(settings_path, strict=True)
        json.dumps(value, allow_nan=False)  # NaN and Infinity are not JSON.
    except (OSError, ValueError, RecursionError) as err:
        raise ValueError(f"Claude settings unavailable: {error_text(err)}") from None
    if any(value.get(key) is not want for key, want in CLAUDE_SETTINGS_POLICY.items()):
        content = encode_json_bytes(value | CLAUDE_SETTINGS_POLICY) + b"\n"
        content = lock_claude_settings_bytes(content)
        atomic_write_bytes(settings_path, content, fsync=True)
    enforce_claude_telemetry_settings(os.fspath(config_dir), replace_symlinks=False)


def restrict_claude_home(home: Path) -> None:
    """Restrict the refresh scopes and clientId of a finished login."""
    if home.is_symlink():
        raise ValueError("symlink home")
    cred_path = home / ".credentials.json"
    data = read_json_object(cred_path, strict=True)
    oauth = data.get("claudeAiOauth")
    if not isinstance(oauth, dict):
        raise ValueError("missing login")
    oauth.update(clientId=CLAUDE_CLIENT_ID, scopes=list(CLAUDE_SCOPES))
    atomic_write_bytes(cred_path, encode_json_bytes(data, compact=True), fsync=True)


def _read_claude_login_docs(home: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if home.is_symlink():
        raise ValueError("symlink home")
    account = read_json_object(home / ".claude.json", strict=True).get("oauthAccount")
    credentials = read_json_object(home / ".credentials.json", strict=True)
    oauth = credentials.get("claudeAiOauth")
    if not isinstance(oauth, dict) or not isinstance(account, dict):
        raise ValueError("missing login")
    return oauth, account


def claude_identity(home: Path) -> AccountIdentity:
    """Extract validated non-secret Claude identity without mutating files."""
    return _identity(*_read_claude_login_docs(home))


def _identity(oauth: dict[str, Any], account: dict[str, Any]) -> AccountIdentity:
    uuid = account.get("accountUuid")
    email = account.get("emailAddress")
    tier = oauth.get("rateLimitTier") or ""
    if not all(
        isinstance(v, str) and len(v) <= 512 and not any(ord(c) < 32 for c in v)
        for v in (uuid, email, tier)
    ) or not (uuid and email):
        raise ValueError("invalid identity")
    refresh = str_field(oauth, "refreshToken")
    if (
        not (str_field(oauth, "accessToken") and refresh)
        or refresh == PLACEHOLDER_CLAUDE_REFRESH_TOKEN
    ):
        raise ValueError("missing login")
    assert isinstance(uuid, str) and isinstance(email, str) and isinstance(tier, str)
    return AccountIdentity(
        provider="claude",
        account_uuid=uuid,
        account_email=email,
        name_seed=email,
        plan_tier=tier,
    )


def claude_home_uuid(home: str) -> str | None:
    """Read `oauthAccount.accountUuid` from an existing home, following links."""
    doc = read_json_object(os.path.join(home, ".claude.json"))
    return str_field(doc.get("oauthAccount"), "accountUuid")


def clean_claude_home(home: Path) -> None:
    """Remove Claude login runtime clutter and enforce settings/modes in `home`."""
    if home.is_symlink():
        raise ValueError("symlink home")
    kept = [entry for entry in home.iterdir() if entry.name in _KEPT_CLAUDE_FILES]
    if any(path.is_symlink() or not path.is_file() for path in kept):
        raise ValueError("symlink in home")
    remove_except(home, *_KEPT_CLAUDE_FILES)
    merge_claude_settings(home)
    for name in _KEPT_CLAUDE_FILES:
        path = home / name
        if path.exists():
            path.chmod(0o600)


def _read_or_empty(path: Path) -> dict[str, Any]:
    try:
        return read_json_object(path, strict=True)
    except (ValueError, RecursionError):
        return {}


def _expiry(oauth: Any) -> float:
    return finite(oauth.get("expiresAt")) or 0.0


def prepare_claude(target: Path, source_home: Path) -> LoginFiles:
    if target.name == ".claude":
        raise ValueError("private home must not be named '.claude'")
    new_oauth, new_account = _read_claude_login_docs(source_home)
    identity = _identity(new_oauth, new_account)
    cred_path, cfg_path = target / ".credentials.json", target / ".claude.json"
    cred_doc, cfg_doc = _read_or_empty(cred_path), _read_or_empty(cfg_path)
    have_uuid = str_field(cfg_doc.get("oauthAccount"), "accountUuid")
    if have_uuid not in (None, identity.account_uuid):
        raise ValueError("the home belongs to another account")
    old_oauth = cred_doc.get("claudeAiOauth")
    old_token = str_field(old_oauth, "accessToken")
    if old_token and _expiry(old_oauth) > _expiry(new_oauth):
        raise ValueError(f"the home's credential {token_hash(old_token)} expires later")
    cred_doc["claudeAiOauth"] = new_oauth
    cfg_doc["oauthAccount"] = new_account
    merge_claude_settings(target)
    return LoginFiles(
        (cred_path, encode_json_bytes(cred_doc, compact=True)),
        (cfg_path, encode_json_bytes(cfg_doc)),
    )
