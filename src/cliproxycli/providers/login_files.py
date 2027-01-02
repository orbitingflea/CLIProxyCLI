"""Login files that the official Codex and Antigravity (`agy`) CLIs write."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from typing import Any

from cliproxycli._validate import finite, iso_time
from cliproxycli.files import (
    escape_surrogates,
    is_local_resource_error,
    read_regular_file,
)
from cliproxycli.providers.base import token_hash
from cliproxycli.providers.normalize import str_field


def jwt_claims(jwt_token: Any) -> dict[str, Any]:
    """Decode an unverified JWT payload into a dictionary, or `{}` on error."""
    if not isinstance(jwt_token, str):
        return {}
    parts = jwt_token.split(".")
    if len(parts) < 2:
        return {}
    try:
        raw = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
        claims = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _json_object(data: bytes) -> dict[str, Any]:
    try:
        doc = json.loads(data)
    except RecursionError as err:
        raise ValueError("login file is nested too deeply") from err
    if not isinstance(doc, dict):
        raise ValueError("login file is not a JSON object")
    return doc


def _hash(name: str) -> str | None:
    try:
        return token_hash(name)
    except UnicodeEncodeError:
        return None


@dataclass(frozen=True, slots=True)
class CodexAuth:
    """The `tokens` object of a Codex `auth.json`; absent tokens are empty."""

    tokens: dict[str, Any] = field(repr=False)

    @property
    def access(self) -> str:
        return str_field(self.tokens, "access_token") or ""

    @property
    def refresh(self) -> str:
        return str_field(self.tokens, "refresh_token") or ""

    @property
    def expires_at(self) -> float | None:
        return finite(jwt_claims(self.access).get("exp"))

    @property
    def owner(self) -> str | None:
        """Hash of the workspace and, when a token names one, its member."""
        account_id = self.chatgpt_account_id
        user_id = self._claim("chatgpt_user_id", "id_token", "access_token")
        if not account_id or not user_id:
            return self.workspace
        return _hash(f"{account_id}/{user_id}")

    @property
    def workspace(self) -> str | None:
        """Hash of the workspace id, which all its members share."""
        account_id = self.chatgpt_account_id
        return _hash(account_id) if account_id else None

    @property
    def email(self) -> str | None:
        return str_field(jwt_claims(self.tokens.get("id_token")), "email")

    @property
    def plan(self) -> str | None:
        return self._claim("chatgpt_plan_type", "id_token", "access_token")

    @property
    def chatgpt_account_id(self) -> str | None:
        return str_field(self.tokens, "account_id") or self._claim(
            "chatgpt_account_id", "access_token", "id_token"
        )

    def _claim(self, name: str, *keys: str) -> str | None:
        for key in keys:
            auth = jwt_claims(self.tokens.get(key)).get("https://api.openai.com/auth")
            if (claim := str_field(auth, name)) is not None:
                return claim
        return None


def parse_codex_auth(data: bytes) -> CodexAuth:
    """Parse the bytes of an `auth.json`, or raise `ValueError`."""
    tokens = _json_object(data).get("tokens")
    if not isinstance(tokens, dict):
        raise ValueError("missing login")
    return CodexAuth(tokens)


def read_codex_auth(home: str) -> CodexAuth | None:
    """Read `<home>/auth.json`, or return `None` if it holds no tokens."""
    path = os.path.join(home, "auth.json")
    try:
        return parse_codex_auth(read_regular_file(path, follow_symlinks=True)[0])
    except (FileNotFoundError, ValueError):
        return None


def read_codex_auth_state(home: str) -> tuple[CodexAuth | None, bool]:
    """Read `<home>/auth.json` and whether credentials are confirmed cleared."""
    path = os.path.join(home, "auth.json")
    try:
        raw, _ = read_regular_file(path, follow_symlinks=True)
    except FileNotFoundError:
        return None, True
    except OSError as err:
        if is_local_resource_error(err):
            raise
        return None, False
    try:
        doc = _json_object(raw)
    except (UnicodeDecodeError, ValueError):
        return None, False
    tokens = doc.get("tokens")
    if not isinstance(tokens, dict):
        return None, True
    auth = CodexAuth(tokens)
    return auth, not (auth.access and auth.refresh)


@dataclass(frozen=True, slots=True)
class AgyToken:
    """An `antigravity-oauth-token` file; absent tokens are empty."""

    data: bytes = field(repr=False)
    doc: dict[str, Any] = field(repr=False)

    @property
    def access(self) -> str:
        return str_field(self.doc.get("token"), "access_token") or ""

    @property
    def refresh(self) -> str:
        return str_field(self.doc.get("token"), "refresh_token") or ""

    @property
    def refresh_sha(self) -> str:
        return _hash(self.refresh) or token_hash(escape_surrogates(self.refresh))

    @property
    def expires_at(self) -> float | None:
        token = self.doc.get("token")
        return iso_time(token.get("expiry")) if isinstance(token, dict) else None

    @property
    def email(self) -> str | None:
        return str_field(self.doc, "id_token_email")

    @property
    def auth_method(self) -> str | None:
        return str_field(self.doc, "auth_method")

    @property
    def who(self) -> str:
        """Stable login identifier preferring email over refresh-token hash."""
        return self.email or self.refresh_sha


def parse_agy_token(data: bytes) -> AgyToken:
    """Parse the bytes of an agy token file, or raise `ValueError`."""
    return AgyToken(data, _json_object(data))
