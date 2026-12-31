"""Domain-separated HMAC-SHA256 tokens for stateless leases and proxy sessions."""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cliproxycli.config import ClientConfig

MIN_SIGNING_KEY_BYTES = 16
DEFAULT_SIGNING_KEY_BYTES = 32
SIGNING_KEY_FILENAME = "signing.key"
EPOCH_FLOOR_FILENAME = "epoch.floor"
PLACEHOLDER_TTL_S = 3600
PLACEHOLDER_CLAUDE_ACCESS_TOKEN = "cliproxycli-placeholder-claude-token"
PLACEHOLDER_CLAUDE_REFRESH_TOKEN = "cliproxycli-placeholder-claude-refresh"
PLACEHOLDER_CODEX_REFRESH_TOKEN = "cliproxycli-placeholder-codex-refresh"
PLACEHOLDER_CODEX_JWT_ISSUER = "https://auth.openai.com"
PLACEHOLDER_CODEX_JWT_SUBJECT = "cliproxycli-placeholder"
PLACEHOLDER_CODEX_JWT_SIGNATURE = "cliproxycli-placeholder-signature"
PLACEHOLDER_AGY_ACCESS_TOKEN = "cliproxycli-placeholder-agy-token"
PLACEHOLDER_AGY_REFRESH_TOKEN = "cliproxycli-placeholder-agy-refresh"
LEASE_TOKEN_VERSION = "v1"
PROXY_CREDENTIAL_VERSION = "v1"

_EPOCH_DIGITS = 19
_HMAC_HEX_LEN = 32
_LEASE_DOMAIN = b"cliproxycli-lease-v1\0"
_PROXY_DOMAIN = b"cliproxycli-proxy-v1\0"
_CLIENT_DOMAIN = b"cliproxycli-client-v1\0"
_LEASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_JWT_HEADER: Mapping[str, object] = {"alg": "RS256", "typ": "JWT"}
_JWT_CLAIMS = frozenset(
    {"iss", "sub", "iat", "exp", "email", "https://api.openai.com/auth"}
)
_CLAUDE_CRED_KEYS = frozenset(
    {
        "accessToken",
        "refreshToken",
        "expiresAt",
        "scopes",
        "subscriptionType",
        "rateLimitTier",
    }
)
_SECRET_KEY_RE = re.compile(
    r"(?:token|secret|password|passwd|api[_-]?key|credential|authorization|private[_-]?key|cookie)",
    re.IGNORECASE,
)
_CODEX_TOK_KEYS = frozenset({"access_token", "id_token", "refresh_token", "account_id"})
_AGY_TOK_KEYS = frozenset({"access_token", "refresh_token", "token_type", "expiry"})


@dataclass(frozen=True, slots=True)
class ProxyCredential:
    """Signed per-session proxy authentication credential bound to one lease."""

    client_name: str
    lease_id: str
    lease_epoch: int
    username: str
    password: str = field(repr=False)

    def proxy_url(self, host: str, port: int) -> str:
        """Format an `http://` `HTTPS_PROXY` CONNECT URL carrying this credential.

        Because HTTP `CONNECT` sends `Proxy-Authorization` before TLS begins,
        use this URL only over a protected transport boundary (localhost,
        container port forward, WireGuard, or SSH tunnel).
        """
        fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
        return f"http://{self.username}:{self.password}@{fmt}:{port:d}"


def load_signing_key(state_dir: str | os.PathLike[str]) -> bytes:
    """Load or atomically create `<state_dir>/signing.key` with mode 0600."""
    base = os.path.expanduser(os.fspath(state_dir))
    os.makedirs(base, mode=0o700, exist_ok=True)
    path = os.path.join(base, SIGNING_KEY_FILENAME)
    if os.path.exists(path):
        return _read_signing_key(path)
    key = secrets.token_bytes(DEFAULT_SIGNING_KEY_BYTES)
    fd, tmp_path = importlib.import_module("tempfile").mkstemp(
        prefix=".signing.key-", dir=base
    )
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write((key.hex() + "\n").encode("ascii"))
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp_path, path)
            return key
        except FileExistsError:
            return _read_signing_key(path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def read_epoch_floor(state_dir: str | os.PathLike[str]) -> int:
    """Return the highest epoch that `<state_dir>/epoch.floor` says may be in use.

    Versions without a saved lease table wrote that file.
    """
    path = os.path.join(os.path.expanduser(os.fspath(state_dir)), EPOCH_FLOOR_FILENAME)
    try:
        with open(path, "rb") as stream:
            raw = stream.read(64).strip()
    except FileNotFoundError:
        return 0
    if not raw:
        return 0
    if not raw.isdigit():
        raise ValueError(f"invalid epoch floor in {path}")
    return int(raw)


def build_placeholder_codex_jwt(
    *,
    now: float,
    chatgpt_account_id: str | None = None,
    account_email: str | None = None,
) -> str:
    """Build a secret-free placeholder Codex JWT with non-secret account claims."""
    claims: dict[str, object] = {
        "iss": PLACEHOLDER_CODEX_JWT_ISSUER,
        "sub": PLACEHOLDER_CODEX_JWT_SUBJECT,
        "iat": int(now),
        "exp": int(now) + PLACEHOLDER_TTL_S,
    }
    if account_email:
        claims["email"] = account_email
    if chatgpt_account_id:
        claims["https://api.openai.com/auth"] = {
            "chatgpt_account_id": chatgpt_account_id
        }
    return (
        f"{_b64_json(_JWT_HEADER)}."
        f"{_b64_json(claims)}."
        f"{PLACEHOLDER_CODEX_JWT_SIGNATURE}"
    )


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_opt_str(val: object) -> bool:
    return val is None or isinstance(val, str)


def _parse_placeholder_codex_jwt_claims(token: object) -> dict[str, object] | None:
    if not isinstance(token, str) or not token.isascii():
        return None
    parts = token.split(".")
    if len(parts) != 3 or parts[2] != PLACEHOLDER_CODEX_JWT_SIGNATURE:
        return None
    try:
        header = json.loads(_b64_decode(parts[0]).decode("utf-8"))
        claims = json.loads(_b64_decode(parts[1]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    auth = claims.get("https://api.openai.com/auth") if isinstance(claims, dict) else 0
    ok = (
        header == _JWT_HEADER
        and isinstance(claims, dict)
        and set(claims) <= _JWT_CLAIMS
        and claims.get("iss") == PLACEHOLDER_CODEX_JWT_ISSUER
        and claims.get("sub") == PLACEHOLDER_CODEX_JWT_SUBJECT
        and _is_int(claims.get("iat"))
        and _is_int(claims.get("exp"))
        and _is_opt_str(claims.get("email"))
        and (
            "https://api.openai.com/auth" not in claims
            or (
                isinstance(auth, dict)
                and set(auth) <= {"chatgpt_account_id"}
                and _is_opt_str(auth.get("chatgpt_account_id"))
            )
        )
    )
    return claims if ok else None


def _has_secret_key(obj: object) -> bool:
    if isinstance(obj, Mapping):
        return any(
            not isinstance(k, str)
            or _SECRET_KEY_RE.search(k) is not None
            or _has_secret_key(v)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple)):
        return any(_has_secret_key(item) for item in obj)
    return False


def strip_secret_keys(obj: Mapping[str, object]) -> dict[str, object]:
    """Deep-copy `obj` dropping any mapping keys that name secrets or tokens."""

    def _clean(val: object) -> object:
        if isinstance(val, Mapping):
            return {
                k: _clean(v)
                for k, v in val.items()
                if isinstance(k, str) and _SECRET_KEY_RE.search(k) is None
            }
        if isinstance(val, list):
            return [_clean(item) for item in val]
        return val

    cleaned = _clean(obj)
    return cleaned if isinstance(cleaned, dict) else {}


def _validate_claude_placeholder(payload: Mapping[str, object]) -> None:
    creds = payload.get("credentials")
    acct = payload.get("oauth_account")
    acct_ok = acct is None or (isinstance(acct, Mapping) and not _has_secret_key(acct))
    if (
        not set(payload) <= {"credentials", "oauth_account"}
        or not isinstance(creds, Mapping)
        or not set(creds) <= _CLAUDE_CRED_KEYS
        or creds.get("accessToken") != PLACEHOLDER_CLAUDE_ACCESS_TOKEN
        or creds.get("refreshToken") != PLACEHOLDER_CLAUDE_REFRESH_TOKEN
        or not acct_ok
        or ("expiresAt" in creds and not _is_int(creds["expiresAt"]))
        or not _is_opt_str(creds.get("subscriptionType"))
        or not _is_opt_str(creds.get("rateLimitTier"))
        or (
            "scopes" in creds
            and not (
                isinstance(creds["scopes"], list)
                and all(isinstance(s, str) for s in creds["scopes"])
            )
        )
    ):
        raise ValueError("invalid claude proxy placeholder payload")


def _validate_codex_placeholder(
    payload: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    toks = payload.get("tokens")
    at_claims = (
        _parse_placeholder_codex_jwt_claims(toks.get("access_token"))
        if isinstance(toks, Mapping)
        else None
    )
    id_claims = (
        _parse_placeholder_codex_jwt_claims(toks.get("id_token"))
        if isinstance(toks, Mapping)
        else None
    )
    if (
        not set(payload) <= {"auth_mode", "OPENAI_API_KEY", "tokens"}
        or payload.get("auth_mode") != "chatgpt"
        or payload.get("OPENAI_API_KEY") is not None
        or not isinstance(toks, Mapping)
        or not set(toks) <= _CODEX_TOK_KEYS
        or at_claims is None
        or id_claims is None
        or toks.get("refresh_token") != PLACEHOLDER_CODEX_REFRESH_TOKEN
        or not _is_opt_str(toks.get("account_id"))
    ):
        raise ValueError("invalid codex proxy placeholder payload")
    return at_claims, id_claims


def _validate_agy_placeholder(payload: Mapping[str, object]) -> None:
    tok = payload.get("token")
    if (
        not set(payload) <= {"token", "auth_method", "id_token_email"}
        or not _is_opt_str(payload.get("auth_method"))
        or not _is_opt_str(payload.get("id_token_email"))
        or not isinstance(tok, Mapping)
        or not set(tok) <= _AGY_TOK_KEYS
        or tok.get("access_token") != PLACEHOLDER_AGY_ACCESS_TOKEN
        or tok.get("refresh_token") != PLACEHOLDER_AGY_REFRESH_TOKEN
        or not _is_opt_str(tok.get("token_type"))
        or not _is_opt_str(tok.get("expiry"))
    ):
        raise ValueError("invalid agy proxy placeholder payload")


def _contains_secret_value(obj: object, secret: str) -> bool:
    if isinstance(obj, str):
        return obj == secret or (len(secret) >= 8 and secret in obj)
    if isinstance(obj, Mapping):
        return any(_contains_secret_value(val, secret) for val in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_secret_value(item, secret) for item in obj)
    return False


def validate_proxy_placeholder_payload(
    provider: str,
    payload: object,
    *,
    secret_token: str | None = None,
) -> None:
    """Validate that `payload` is a secret-free proxy placeholder for `provider`."""
    if not isinstance(payload, Mapping):
        raise ValueError("proxy placeholder payload must be a mapping")
    extra_views: tuple[object, ...] = ()
    if provider == "claude":
        _validate_claude_placeholder(payload)
    elif provider == "codex":
        extra_views = _validate_codex_placeholder(payload)
    elif provider == "agy":
        _validate_agy_placeholder(payload)
    else:
        raise ValueError("unsupported proxy placeholder provider")
    if secret_token and any(
        _contains_secret_value(view, secret_token) for view in (payload, *extra_views)
    ):
        raise ValueError("proxy placeholder payload contains secret token")


def validate_lease_id(lease_id: str) -> str:
    """Validate a lease id for safe URL routing and credential embedding."""
    if ".." in lease_id or _LEASE_ID_RE.fullmatch(lease_id) is None:
        raise ValueError("invalid lease_id")
    return lease_id


def sign_lease_token(
    key: bytes, client_name: str, lease_id: str, lease_epoch: int
) -> str:
    """Create an HMAC-signed `lease_token` that names one lease."""
    _check_key(key)
    claims = {
        "client_name": client_name,
        "lease_id": validate_lease_id(lease_id),
        "lease_epoch": lease_epoch,
    }
    body = _b64_json(claims)
    return f"{LEASE_TOKEN_VERSION}.{body}.{_mac(key, _LEASE_DOMAIN, body)}"


def verify_lease_token(key: bytes, token: str) -> tuple[str, str, int]:
    """Verify a `lease_token`; return `(client_name, lease_id, epoch)`.

    Tokens of older versions carry more fields, which are ignored.
    """
    _check_key(key)
    if not token.isascii():
        raise ValueError("invalid lease_token")
    parts = token.split(".")
    if (
        len(parts) != 3
        or parts[0] != LEASE_TOKEN_VERSION
        or not parts[1]
        or _HEX_RE.fullmatch(parts[2]) is None
    ):
        raise ValueError("invalid lease_token")
    body, sig = parts[1], parts[2]
    if not hmac.compare_digest(_mac(key, _LEASE_DOMAIN, body), sig):
        raise ValueError("invalid lease_token signature")
    raw = _b64_decode(body)
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as err:
        raise ValueError("invalid lease_token payload") from err
    match obj:
        case {
            "client_name": str(client_name),
            "lease_id": str(lease_id),
            "lease_epoch": int(epoch),
        }:
            return client_name, validate_lease_id(lease_id), epoch
    raise ValueError("invalid lease_token payload")


def _credential_body(client_name: str, lease_id: str, epoch: int) -> str:
    _check_client_name(client_name)
    validate_lease_id(lease_id)
    if not 0 <= epoch < 10**_EPOCH_DIGITS:
        raise ValueError(f"lease_epoch must have 1 to {_EPOCH_DIGITS} unsigned digits")
    return f"{_b64_encode(client_name.encode('utf-8'))}.{lease_id}.{epoch:d}"


def _parse_credential_body(body: str) -> tuple[str, str, int]:
    client, _, tail = body.partition(".")
    lease_id, _, epoch = tail.rpartition(".")
    if not epoch.isdigit() or len(epoch) > _EPOCH_DIGITS:
        raise ValueError("invalid credential epoch")
    fields = (_b64_decode(client).decode("utf-8"), lease_id, int(epoch))
    if _credential_body(*fields) != body:
        raise ValueError("invalid credential encoding")
    return fields


def sign_proxy_credential(
    key: bytes,
    client_name: str,
    lease_id: str,
    lease_epoch: int,
    *,
    client_key: str,
) -> ProxyCredential:
    """Create a URL-safe HMAC-signed `ProxyCredential` bound to `client_key`."""
    _check_key(key)
    _check_client_key(client_key)
    body = _credential_body(client_name, lease_id, lease_epoch)
    username = f"{PROXY_CREDENTIAL_VERSION}.{body}"
    password = _proxy_mac(key, username, client_key)
    return ProxyCredential(
        client_name=client_name,
        lease_id=lease_id,
        lease_epoch=lease_epoch,
        username=username,
        password=password,
    )


def verify_proxy_credential(
    key: bytes,
    username: str,
    password: str,
    *,
    client_key: Callable[[str], str | None],
) -> tuple[str, str, int]:
    """Verify `(username, password)` under `key` and `client_key(client_name)`."""
    _check_key(key)
    prefix = f"{PROXY_CREDENTIAL_VERSION}."
    if (
        not username.isascii()
        or not username.startswith(prefix)
        or _HEX_RE.fullmatch(password) is None
    ):
        raise ValueError("invalid proxy credential")
    client_name, lease_id, epoch = _parse_credential_body(username[len(prefix) :])
    resolved_key = client_key(client_name)
    if not resolved_key or "\0" in resolved_key:
        raise ValueError("invalid proxy credential signature")
    expected = _proxy_mac(key, username, resolved_key)
    if not hmac.compare_digest(expected, password):
        raise ValueError("invalid proxy credential signature")
    return client_name, lease_id, epoch


def client_with_key(
    clients: Iterable[ClientConfig], name: str, key: str
) -> ClientConfig | None:
    """Return the client `name` if `key` is its key."""
    client = next((c for c in clients if c.name == name), None)
    if client is None or not hmac.compare_digest(client.key, key):
        return None
    return client


def parse_proxy_authorization(header_value: str | None) -> tuple[str, str] | None:
    """Parse a `Proxy-Authorization: Basic ...` header into `(username, password)`."""
    if not header_value:
        return None
    parts = header_value.strip().split()
    if len(parts) != 2 or parts[0].lower() != "basic":
        return None
    token = parts[1]
    if not token.isascii():
        return None
    try:
        decoded = base64.b64decode(token.encode("ascii"), validate=True)
        text = decoded.decode("ascii")
    except ValueError:
        return None
    user, sep, pwd = text.partition(":")
    if not sep or not user or not pwd:
        return None
    return user, pwd


def _read_signing_key(path: str) -> bytes:
    with open(path, encoding="ascii") as stream:
        raw = stream.read().strip()
    try:
        key = bytes.fromhex(raw)
    except ValueError as err:
        raise ValueError(f"invalid hex signing key in {path}") from err
    _check_key(key)
    return key


def _check_key(key: bytes) -> None:
    if len(key) < MIN_SIGNING_KEY_BYTES:
        raise ValueError(
            f"signing key must be at least {MIN_SIGNING_KEY_BYTES:d} bytes"
        )


def _check_client_name(client_name: str) -> None:
    if not client_name or ":" in client_name or "\0" in client_name:
        raise ValueError("client_name must be a non-empty string without ':' or NUL")


def _check_client_key(client_key: str) -> None:
    if not client_key or "\0" in client_key:
        raise ValueError("client_key must be a non-empty string without NUL")


def _mac(key: bytes, domain: bytes, body: str) -> str:
    return hmac.new(key, domain + body.encode("ascii"), hashlib.sha256).hexdigest()[
        :_HMAC_HEX_LEN
    ]


def client_key_mark(key: bytes, client_key: str) -> str:
    """Return a mark that is the same for the same client key and does not show it."""
    return hmac.new(key, _CLIENT_DOMAIN + client_key.encode(), "sha256").hexdigest()


def _proxy_mac(key: bytes, username: str, client_key: str) -> str:
    payload = (
        _PROXY_DOMAIN + username.encode("ascii") + b"\0" + client_key.encode("utf-8")
    )
    return hmac.new(key, payload, hashlib.sha256).hexdigest()[:_HMAC_HEX_LEN]


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_json(obj: Mapping[str, object]) -> str:
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _b64_encode(raw)


def _b64_decode(encoded: str) -> bytes:
    pad = "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(encoded + pad)
    except ValueError as err:
        raise ValueError("invalid base64url encoding") from err
