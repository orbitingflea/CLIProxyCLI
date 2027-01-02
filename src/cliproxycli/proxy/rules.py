"""Header-only security policy, header rewriting, and refresh stubs for proxy."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from urllib.parse import parse_qsl, unquote, urlsplit

from cliproxycli.config import (
    ProxyConfig,
    is_allowed_proxy_domain,
    normalize_path_prefix,
)
from cliproxycli.model import Provider
from cliproxycli.proxy.types import ProxyError
from cliproxycli.tokens import (
    PLACEHOLDER_AGY_ACCESS_TOKEN,
    PLACEHOLDER_AGY_REFRESH_TOKEN,
    PLACEHOLDER_CLAUDE_ACCESS_TOKEN,
    PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    PLACEHOLDER_CODEX_REFRESH_TOKEN,
    PLACEHOLDER_TTL_S,
    build_placeholder_codex_jwt,
)

STRIPPED_PROXY_HEADERS: frozenset[bytes] = frozenset(
    {
        b"proxy-authorization",
        b"proxy-connection",
        b"x-forwarded-for",
        b"x-forwarded-host",
        b"x-forwarded-proto",
        b"forwarded",
        b"via",
    }
)

REFRESH_ENDPOINTS: Mapping[Provider, tuple[str, str]] = {
    "claude": ("platform.claude.com", "/v1/oauth/token"),
    "codex": ("auth.openai.com", "/oauth/token"),
    "agy": ("oauth2.googleapis.com", "/token"),
}

PLACEHOLDER_REFRESH_TOKENS: Mapping[Provider, str] = {
    "claude": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    "codex": PLACEHOLDER_CODEX_REFRESH_TOKEN,
    "agy": PLACEHOLDER_AGY_REFRESH_TOKEN,
}

MAX_REFRESH_BODY_BYTES = 65536


_MAX_UNQUOTE_PASSES = 8
_AUTHORITY_FORBIDDEN = "/@?#\\"
_VISIBLE_ASCII_RE = re.compile(r"[\x21-\x7e]+")
_CTL_RE = re.compile(r"[\x00-\x1f\x7f]")


class PolicyError(ProxyError):
    """HTTP-level policy rejection raised before forwarding a request."""


def _is_visible_ascii(text: str) -> bool:
    return _VISIBLE_ASCII_RE.fullmatch(text) is not None


def _has_ctl(text: str) -> bool:
    return _CTL_RE.search(text) is not None


def parse_connect_authority(target: str) -> tuple[str, int]:
    """Parse a strict `host:port` CONNECT authority; reject URLs or bad ports."""
    if not _is_visible_ascii(target) or any(
        ch in target for ch in _AUTHORITY_FORBIDDEN
    ):
        raise PolicyError(400, "invalid_target", "invalid CONNECT target")
    host, sep, port_str = target.rpartition(":")
    if not sep or not host or ":" in host or not port_str.isdigit():
        raise PolicyError(400, "invalid_target", "CONNECT target must be host:port")
    if len(port_str) > 5 or port_str[0] == "0" or (port := int(port_str)) > 65535:
        raise PolicyError(400, "invalid_target", "invalid CONNECT port")
    return host.lower(), port


def is_host_allowed(provider: Provider, host: str, proxy_cfg: ProxyConfig) -> bool:
    """Return whether `host` is in `proxy_cfg.allowed_domains[provider]`."""
    norm = host.lower()
    if not is_allowed_proxy_domain(norm):
        return False
    return any(
        domain.lower() == norm for domain in proxy_cfg.allowed_domains.get(provider, ())
    )


def _strip_path_params(path: str) -> str:
    return "/".join(seg.split(";", 1)[0] for seg in path.replace("\\", "/").split("/"))


def _path_variants(raw_path: str) -> list[str]:
    variants = [raw_path]
    for sep in ("#", "?"):
        if sep in raw_path:
            variants.append(raw_path.split(sep, 1)[0])
    out: list[str] = []
    for variant in variants:
        if not variant:
            continue
        out.append(normalize_path_prefix(variant))
        if ";" in variant:
            out.append(normalize_path_prefix(_strip_path_params(variant)))
    return out


def _candidate_normalized_paths(target: str) -> tuple[str, ...]:
    path_only = target.split("?", 1)[0]
    if not path_only or _has_ctl(path_only):
        raise PolicyError(400, "invalid_path", "invalid request path")
    stages = [path_only]
    current = path_only
    for _ in range(_MAX_UNQUOTE_PASSES):
        decoded = unquote(current)
        if decoded == current:
            break
        if _has_ctl(decoded):
            raise PolicyError(400, "invalid_path", "invalid encoded control character")
        stages.append(decoded)
        current = decoded
    else:
        if unquote(current) != current:
            raise PolicyError(
                400, "invalid_path", "excessive URL encoding in request path"
            )
    candidates: list[str] = []
    for stage in stages:
        candidates.extend(_path_variants(stage))
    return tuple(dict.fromkeys(candidates))


def _prefix_matches(norm_lower: str, denied_lower: str) -> bool:
    clean = denied_lower.rstrip("/")
    if not clean:
        return True
    return norm_lower == clean or norm_lower.startswith(clean + "/")


def is_path_denied(provider: Provider, target: str, proxy_cfg: ProxyConfig) -> bool:
    """Return whether `target` matches any high-risk denied prefix for `provider`."""
    candidates = _candidate_normalized_paths(target)
    prefixes = proxy_cfg.denied_path_prefixes.get(provider, ())
    if not prefixes:
        return False
    for prefix in prefixes:
        norm_prefix = normalize_path_prefix(prefix)
        if any(_prefix_matches(cand, norm_prefix) for cand in candidates):
            return True
    return False


def _parse_absolute_target(
    request_target: str, connect_host: str, connect_port: int
) -> str:
    try:
        parsed = urlsplit(request_target)
        parsed_port = parsed.port
    except ValueError as err:
        raise PolicyError(400, "invalid_target", "malformed request target") from err
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise PolicyError(400, "invalid_target", "userinfo not allowed in target")
    if ":" in parsed.netloc:
        netloc_port = parsed.netloc.rpartition(":")[2]
        if not netloc_port or (len(netloc_port) > 1 and netloc_port.startswith("0")):
            raise PolicyError(400, "invalid_target", "malformed port in target")
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise PolicyError(403, "target_mismatch", "request target must match tunnel")
    target_port = 443 if parsed_port is None else parsed_port
    if parsed.hostname.lower() != connect_host.lower() or target_port != connect_port:
        raise PolicyError(403, "target_mismatch", "request target host mismatch")
    origin = parsed.path or "/"
    return f"{origin}?{parsed.query}" if parsed.query else origin


def validate_tunnel_target_and_host(
    connect_host: str,
    connect_port: int,
    request_target: str,
    headers: Sequence[tuple[bytes, bytes]],
) -> str:
    """Verify `Host` and request target match the CONNECT tunnel (no fronting)."""
    if not _is_visible_ascii(request_target) or "#" in request_target:
        raise PolicyError(400, "invalid_target", "invalid request target")

    host_vals = [val for name, val in headers if name.lower() == b"host"]
    if len(host_vals) != 1:
        raise PolicyError(400, "invalid_host", "exactly one Host header is required")
    _verify_host_value(host_vals[0], connect_host, connect_port)

    if request_target.startswith("/"):
        return request_target
    return _parse_absolute_target(request_target, connect_host, connect_port)


def _verify_host_value(raw_host: bytes, connect_host: str, connect_port: int) -> None:
    try:
        host_text = raw_host.decode("ascii").strip(" \t")
    except UnicodeDecodeError as err:
        raise PolicyError(400, "invalid_host", "non-ASCII Host header") from err
    if not _is_visible_ascii(host_text) or any(
        ch in host_text for ch in _AUTHORITY_FORBIDDEN
    ):
        raise PolicyError(400, "invalid_host", "malformed Host header")
    if ":" in host_text:
        try:
            host_only, port = parse_connect_authority(host_text)
        except PolicyError as err:
            raise PolicyError(400, "invalid_host", "malformed Host header") from err
        if port != connect_port:
            raise PolicyError(403, "host_mismatch", "Host port does not match tunnel")
    else:
        if connect_port != 443:
            raise PolicyError(403, "host_mismatch", "Host port does not match tunnel")
        host_only = host_text.lower()
    if host_only != connect_host.lower():
        raise PolicyError(403, "host_mismatch", "Host header does not match tunnel")


def is_refresh_endpoint(
    provider: Provider, host: str, method: str, target: str
) -> bool:
    """Return whether `(provider, host, method, target)` is an OAuth refresh stub."""
    if method.upper() != "POST":
        return False
    expected = REFRESH_ENDPOINTS.get(provider)
    if expected is None or host.lower() != expected[0]:
        return False
    return expected[1] in _candidate_normalized_paths(target)


def _has_unsupported_content_encoding(headers: Sequence[tuple[bytes, bytes]]) -> bool:
    for name, value in headers:
        if name.lower() != b"content-encoding":
            continue
        try:
            text = value.decode("ascii")
        except UnicodeDecodeError:
            return True
        codings = [part.strip(" \t").lower() for part in text.split(",")]
        if any(coding and coding != "identity" for coding in codings):
            return True
    return False


def _refresh_media_type(headers: Sequence[tuple[bytes, bytes]]) -> str | None:
    ct_vals = [v for k, v in headers if k.lower() == b"content-type"]
    if len(ct_vals) != 1:
        return None
    try:
        raw = ct_vals[0].decode("ascii")
    except UnicodeDecodeError:
        return None
    media, *params = raw.split(";")
    for param in params:
        key, sep, val = param.partition("=")
        if sep and key.strip(" \t").lower() == "charset":
            charset = val.strip(" \t").strip('"').lower()
            if charset not in ("utf-8", "utf8", "ascii", "us-ascii"):
                return None
    return media.strip(" \t").lower()


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = val
    return out


def _matches_json_refresh(text: str, expected_token: str) -> bool:
    try:
        obj = json.loads(text, object_pairs_hook=_unique_json_object)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(obj, dict)
        and obj.get("grant_type") == "refresh_token"
        and obj.get("refresh_token") == expected_token
    )


def _matches_form_refresh(text: str, expected_token: str) -> bool:
    try:
        pairs = parse_qsl(text, keep_blank_values=True, errors="strict")
    except (UnicodeDecodeError, ValueError):
        return False
    grant_types = [val for key, val in pairs if key == "grant_type"]
    refresh_tokens = [val for key, val in pairs if key == "refresh_token"]
    return grant_types == ["refresh_token"] and refresh_tokens == [expected_token]


def is_placeholder_refresh_request(
    provider: Provider,
    headers: Sequence[tuple[bytes, bytes]],
    body: bytes,
) -> bool:
    """Return whether a refresh POST carries `provider`'s placeholder refresh token."""
    expected = PLACEHOLDER_REFRESH_TOKENS.get(provider)
    if expected is None or _has_unsupported_content_encoding(headers):
        return False
    media_type = _refresh_media_type(headers)
    if media_type not in ("application/json", "application/x-www-form-urlencoded"):
        return False
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if media_type == "application/json":
        return _matches_json_refresh(text, expected)
    return _matches_form_refresh(text, expected)


def build_refresh_stub_body(
    provider: Provider,
    *,
    now: float,
    chatgpt_account_id: str | None = None,
    account_email: str | None = None,
) -> bytes:
    """Build the JSON payload bytes for a placeholder token-refresh stub."""
    payload: dict[str, object]
    if provider == "codex":
        jwt = build_placeholder_codex_jwt(
            now=now,
            chatgpt_account_id=chatgpt_account_id,
            account_email=account_email,
        )
        payload = {
            "access_token": jwt,
            "id_token": jwt,
            "refresh_token": PLACEHOLDER_CODEX_REFRESH_TOKEN,
            "token_type": "Bearer",
            "expires_in": PLACEHOLDER_TTL_S,
        }
    elif provider == "claude":
        payload = {
            "access_token": PLACEHOLDER_CLAUDE_ACCESS_TOKEN,
            "refresh_token": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
            "token_type": "Bearer",
            "expires_in": PLACEHOLDER_TTL_S,
        }
    else:
        payload = {
            "access_token": PLACEHOLDER_AGY_ACCESS_TOKEN,
            "token_type": "Bearer",
            "expires_in": PLACEHOLDER_TTL_S,
            "scope": (
                "https://www.googleapis.com/auth/cloud-platform "
                "openid https://www.googleapis.com/auth/userinfo.email"
            ),
        }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def rewrite_request_headers(
    headers: Sequence[tuple[bytes, bytes]],
    *,
    provider: Provider,
    real_access_token: str,
    expected_chatgpt_account_id: str | None = None,
) -> list[tuple[bytes, bytes]]:
    """Strip proxy headers, verify Codex account header, and inject Bearer token."""
    if not _is_visible_ascii(real_access_token):
        raise ValueError("invalid real_access_token")
    token_bytes = real_access_token.encode("ascii")
    out: list[tuple[bytes, bytes]] = []
    auth_seen = 0
    codex_acct_seen = 0
    for name, value in headers:
        lower = name.lower()
        if lower in STRIPPED_PROXY_HEADERS:
            continue
        if lower == b"authorization":
            auth_seen += 1
            if auth_seen > 1:
                raise PolicyError(400, "duplicate_auth", "duplicate Authorization")
            lower_val = value.lstrip(b" \t").lower()
            is_bearer = lower_val == b"bearer" or lower_val.startswith(
                (b"bearer ", b"bearer\t")
            )
            if is_bearer:
                out.append((name, b"Bearer " + token_bytes))
            else:
                out.append((name, value))
            continue
        if provider == "codex" and lower == b"chatgpt-account-id":
            codex_acct_seen += 1
            if codex_acct_seen > 1:
                raise PolicyError(
                    400, "duplicate_account_header", "duplicate chatgpt-account-id"
                )
            if (
                expected_chatgpt_account_id is not None
                and value.strip(b" \t").decode("latin-1") != expected_chatgpt_account_id
            ):
                raise PolicyError(
                    403,
                    "account_header_mismatch",
                    "chatgpt-account-id does not match leased account",
                )
        out.append((name, value))
    return out
