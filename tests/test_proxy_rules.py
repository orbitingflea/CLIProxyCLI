"""Tests for header-only proxy rules, path denylists, and refresh stubs."""

from __future__ import annotations

import base64
import json

import pytest

from cliproxycli.config import DEFAULT_PROXY_CONFIG, ProxyConfig
from cliproxycli.model import Provider
from cliproxycli.proxy.rules import (
    PolicyError,
    _has_ctl,
    _is_visible_ascii,
    build_refresh_stub_body,
    is_host_allowed,
    is_path_denied,
    is_placeholder_refresh_request,
    is_refresh_endpoint,
    parse_connect_authority,
    rewrite_request_headers,
    validate_tunnel_target_and_host,
)
from cliproxycli.tokens import (
    PLACEHOLDER_AGY_REFRESH_TOKEN,
    PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    PLACEHOLDER_CODEX_REFRESH_TOKEN,
)


def test_parse_connect_authority_and_host_allowlist() -> None:
    assert parse_connect_authority("API.Anthropic.com:443") == (
        "api.anthropic.com",
        443,
    )
    for bad in (
        "",
        "api.anthropic.com",
        "https://api.anthropic.com:443",
        "api.anthropic.com:0443",
        "api.anthropic.com:0",
        "api.anthropic.com:70000",
        "user@api.anthropic.com:443",
        "api.anthropic.com:443/path",
        "api.anthropic.com\x00:443",
        "api.anthropic.com\x7f:443",
        "api.anthropic.com\\foo:443",
        "[::1]:443",
        "a:b:443",
        "api.anthropic.com:" + "9" * 5000,
    ):
        with pytest.raises(PolicyError):
            parse_connect_authority(bad)

    assert is_host_allowed("claude", "api.anthropic.com", DEFAULT_PROXY_CONFIG)
    assert not is_host_allowed("claude", "chatgpt.com", DEFAULT_PROXY_CONFIG)
    assert not is_host_allowed("claude", "sub.api.anthropic.com", DEFAULT_PROXY_CONFIG)
    assert is_host_allowed("codex", "chatgpt.com", DEFAULT_PROXY_CONFIG)
    assert is_host_allowed(
        "agy", "daily-cloudcode-pa.googleapis.com", DEFAULT_PROXY_CONFIG
    )
    direct_cfg = ProxyConfig(
        allowed_domains={
            "claude": (
                "API.Anthropic.com",
                "127.0.0.1",
                "localhost",
                "sub.localhost",
                "ab.chatgpt.com",
            )
        }
    )
    assert is_host_allowed("claude", "api.anthropic.com", direct_cfg)
    for bad_host in ("127.0.0.1", "localhost", "sub.localhost", "ab.chatgpt.com"):
        assert not is_host_allowed("claude", bad_host, direct_cfg)


@pytest.mark.parametrize(
    ("provider", "target", "expected"),
    [
        ("claude", "/api/oauth/create_api_key", True),
        ("claude", "/api/oauth/create_api_key?foo=1", True),
        ("claude", "/api/oauth/create_api_key/extra", True),
        ("claude", "/api/oauth/../oauth/create_api_key", True),
        ("claude", "//api//oauth/create_api_key", True),
        ("claude", "/api/oauth/%63reate_api_key", True),
        ("claude", "/api/oauth/%2563reate_api_key", True),
        ("claude", "/api/oauth/%252563reate_api_key", True),
        ("claude", "/foo#/../api/oauth/create_api_key", True),
        ("claude", "/api/oauth/create_api_key%3Ffoo=1", True),
        ("claude", "/api/oauth/create_api_key%23foo", True),
        ("claude", "/api/oauth/create_api_key;v=1", True),
        ("claude", "/api;x=1/oauth/create_api_key", True),
        ("claude", "/api/oauth/..;/oauth/create_api_key", True),
        ("claude", r"/api\oauth\..;x=1\oauth\create_api_key", True),
        ("claude", r"/api\auth\logout", True),
        ("claude", "/API/AUTH/LOGOUT", True),
        ("claude", "/api/organizations/billing/invoices", True),
        ("claude", "/api/organizations/billing_status", False),
        ("claude", "/v1/messages?beta=true", False),
        ("codex", "/oauth/revoke", True),
        ("codex", "/backend-api/accounts/logout", True),
        ("codex", "/backend-api/codex/responses", False),
        ("agy", "/o/oauth2/revoke?token=x", True),
        ("agy", "/revoke", True),
        ("agy", "/v1internal:loadCodeAssist", False),
    ],
)
def test_path_denylist_blocks_traversal_and_encoding(
    provider: Provider, target: str, expected: bool
) -> None:
    assert is_path_denied(provider, target, DEFAULT_PROXY_CONFIG) is expected


def test_path_denylist_rejects_encoded_controls_and_excessive_encoding() -> None:
    empty_cfg = ProxyConfig(denied_path_prefixes={"claude": ()})
    for bad in (
        "/api/oauth/create_api_key%00",
        "/api/oauth/create_api_key%09",
        "/api/oauth/create_api_key%7f",
        "/api/oauth/%" + "25" * 9 + "63reate_api_key",
    ):
        with pytest.raises(PolicyError) as err:
            is_path_denied("claude", bad, empty_cfg)
        assert err.value.status_code == 400


def test_validate_tunnel_target_and_host_blocks_domain_fronting() -> None:
    headers = ((b"Host", b"api.anthropic.com"),)
    assert (
        validate_tunnel_target_and_host(
            "api.anthropic.com", 443, "/v1/messages?beta=true", headers
        )
        == "/v1/messages?beta=true"
    )
    assert (
        validate_tunnel_target_and_host(
            "api.anthropic.com",
            443,
            "https://api.anthropic.com/v1/messages?beta=true",
            ((b"Host", b"api.anthropic.com:443"),),
        )
        == "/v1/messages?beta=true"
    )
    for port, target, hdrs, code in (
        (443, "/v1/messages", (), 400),
        (443, "/v1/messages", ((b"Host", b"evil.example.com"),), 403),
        (443, "https://evil.example.com/v1/messages", headers, 403),
        (443, "/foo#/../api/oauth/create_api_key", headers, 400),
        (443, "https://api.anthropic.com/v1/messages#frag", headers, 400),
        (443, "https://evil@api.anthropic.com/v1/messages", headers, 400),
        (443, "https://api.anthropic.com:0443/v1/messages", headers, 400),
        (443, "https://api.anthropic.com:/v1/messages", headers, 400),
        (443, "/v1/messages", ((b"Host", b"api.anthropic.com:0443"),), 400),
        (443, "/v1/messages", ((b"Host", b"api.anthropic.com:" + b"9" * 5000),), 400),
        (443, "/v1/messages", ((b"Host", b"api.anthropic.com\r\n"),), 400),
        (8443, "/v1/messages", headers, 403),
    ):
        with pytest.raises(PolicyError) as err:
            validate_tunnel_target_and_host("api.anthropic.com", port, target, hdrs)
        assert err.value.status_code == code


def test_rewrite_request_headers_rejects_codex_account_mismatch() -> None:
    with pytest.raises(PolicyError) as mismatch:
        rewrite_request_headers(
            (
                (b"authorization", b"Bearer dummy"),
                (b"chatgpt-account-id", b"wrong-acct"),
            ),
            provider="codex",
            real_access_token="real-secret-token",
            expected_chatgpt_account_id="acct-123",
        )
    assert mismatch.value.status_code == 403

    # Duplicate Authorization header must be rejected.
    with pytest.raises(PolicyError) as dup:
        rewrite_request_headers(
            ((b"Authorization", b"Bearer a"), (b"authorization", b"Bearer b")),
            provider="claude",
            real_access_token="real-secret-token",
        )
    assert dup.value.status_code == 400

    # Invalid access tokens must be rejected before header injection.
    for bad_token in (
        "",
        "tok\n",
        "tok\r\n",
        "tok\x00",
        "tok\x7f",
        "tok\u0080",
        "tok with space",
    ):
        with pytest.raises(ValueError, match="real_access_token"):
            rewrite_request_headers(
                ((b"Authorization", b"Bearer dummy"),),
                provider="claude",
                real_access_token=bad_token,
            )


def test_visible_ascii_and_ctl_exact_unicode_equivalence() -> None:
    for cp in range(0x110000):
        ch = chr(cp)
        assert _is_visible_ascii(ch) is (0x21 <= cp <= 0x7E)
        assert _has_ctl(ch) is (cp < 0x20 or cp == 0x7F)

    for text, expected in (
        ("", False),
        ("!", True),
        ("~", True),
        ("api.anthropic.com:443", True),
        ("eyJhbGciOiJSUzI1NiJ9.payload.sig", True),
        ("abc\n", False),
        ("abc\r", False),
        ("abc\r\n", False),
        ("\nabc", False),
        ("a\nb", False),
        (" ", False),
        ("a b", False),
        ("a\tb", False),
        ("a\x00b", False),
        ("a\x1fb", False),
        ("a\x7fb", False),
        ("a\x80b", False),
        ("tok\u00e9", False),
        ("tok\U0010ffff", False),
    ):
        assert _is_visible_ascii(text) is expected, repr(text)

    for text, expected in (
        ("", False),
        (" ", False),
        ("/v1/messages?beta=true", False),
        ("abc\u0080\u009f\u00e9\U0010ffff", False),
        ("\x00", True),
        ("/path\x00tail", True),
        ("/path\ttail", True),
        ("/path\n", True),
        ("/path\r", True),
        ("/path\r\n", True),
        ("/path\x1f", True),
        ("/path\x7f", True),
        ("\u00e9\x00", True),
        ("\u00e9\x7f", True),
    ):
        assert _has_ctl(text) is expected, repr(text)

    with pytest.raises(PolicyError):
        parse_connect_authority("api.anthropic.com:443\n")
    with pytest.raises(PolicyError):
        validate_tunnel_target_and_host(
            "api.anthropic.com",
            443,
            "/v1/messages\n",
            ((b"Host", b"api.anthropic.com"),),
        )


def test_refresh_endpoints_and_stub_payloads() -> None:
    assert is_refresh_endpoint(
        "claude", "platform.claude.com", "POST", "/v1/oauth/token"
    )
    assert is_refresh_endpoint(
        "claude", "platform.claude.com", "POST", "/V1/OAUTH/TOKEN"
    )
    assert is_refresh_endpoint(
        "claude", "platform.claude.com", "POST", "/v1/oauth/%252574oken"
    )
    assert is_refresh_endpoint(
        "claude", "platform.claude.com", "POST", "/v1/oauth/token;v=1"
    )
    assert not is_refresh_endpoint(
        "claude", "platform.claude.com", "GET", "/v1/oauth/token"
    )
    assert is_refresh_endpoint("codex", "auth.openai.com", "POST", "/OAuth/Token")
    assert is_refresh_endpoint("agy", "oauth2.googleapis.com", "POST", "/TOKEN")

    codex_body = build_refresh_stub_body(
        "codex",
        chatgpt_account_id="acct-uuid-9",
        account_email="user@example.test",
        now=1700000000.0,
    )
    body = json.loads(codex_body)
    assert body["token_type"] == "Bearer"
    jwt_parts = body["id_token"].split(".")
    assert len(jwt_parts) == 3
    pad = "=" * (-len(jwt_parts[1]) % 4)
    claims = json.loads(base64.urlsafe_b64decode(jwt_parts[1] + pad))
    assert claims["email"] == "user@example.test"
    assert claims["https://api.openai.com/auth"]["chatgpt_account_id"] == "acct-uuid-9"
    assert claims["exp"] == 1700003600


@pytest.mark.parametrize(
    ("provider", "token"),
    [
        ("claude", PLACEHOLDER_CLAUDE_REFRESH_TOKEN),
        ("codex", PLACEHOLDER_CODEX_REFRESH_TOKEN),
        ("agy", PLACEHOLDER_AGY_REFRESH_TOKEN),
    ],
)
def test_is_placeholder_refresh_request_accepts_provider_placeholder(
    provider: Provider, token: str
) -> None:
    json_body = json.dumps(
        {"grant_type": "refresh_token", "refresh_token": token, "client_id": "cid"}
    ).encode()
    form_body = f"client_id=cid&grant_type=refresh_token&refresh_token={token}".encode()
    assert is_placeholder_refresh_request(
        provider, ((b"Content-Type", b"application/json"),), json_body
    )
    assert is_placeholder_refresh_request(
        provider,
        (
            (b"Content-Type", b'application/json; charset="UTF-8"'),
            (b"Content-Encoding", b"identity"),
        ),
        json_body,
    )
    assert is_placeholder_refresh_request(
        provider,
        ((b"Content-Type", b"application/x-www-form-urlencoded; charset=utf-8"),),
        form_body,
    )


def test_is_placeholder_refresh_request_rejects_non_placeholder_and_malformed() -> None:
    agy_form = (
        f"grant_type=refresh_token&refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}"
    ).encode()
    claude_json = json.dumps(
        {
            "grant_type": "refresh_token",
            "refresh_token": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
        }
    ).encode()
    json_ct = ((b"Content-Type", b"application/json"),)
    form_ct = ((b"Content-Type", b"application/x-www-form-urlencoded"),)

    rejected: list[tuple[Provider, tuple[tuple[bytes, bytes], ...], bytes]] = [
        (
            "agy",
            form_ct,
            b"grant_type=refresh_token&refresh_token=1//real-google-token",
        ),
        (
            "claude",
            json_ct,
            b'{"grant_type":"refresh_token","refresh_token":"sk-ant-ort-real"}',
        ),
        (
            "codex",
            json_ct,
            b'{"grant_type":"refresh_token","refresh_token":"rt-real-codex"}',
        ),
        ("agy", form_ct, claude_json),
        ("claude", json_ct, agy_form),
        (
            "agy",
            form_ct,
            f"grant_type=refresh_token&refresh_token={PLACEHOLDER_CLAUDE_REFRESH_TOKEN}".encode(),
        ),
        (
            "claude",
            json_ct,
            json.dumps(
                {
                    "grant_type": "refresh_token",
                    "refresh_token": PLACEHOLDER_CODEX_REFRESH_TOKEN,
                }
            ).encode(),
        ),
        (
            "agy",
            form_ct,
            f"refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}".encode(),
        ),
        (
            "agy",
            form_ct,
            f"grant_type=authorization_code&refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}".encode(),
        ),
        (
            "agy",
            form_ct,
            (
                f"grant_type=refresh_token&refresh_token=1//real"
                f"&refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}"
            ).encode(),
        ),
        (
            "agy",
            form_ct,
            (
                f"grant_type=authorization_code&grant_type=refresh_token"
                f"&refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}"
            ).encode(),
        ),
        (
            "claude",
            json_ct,
            (
                '{"grant_type":"refresh_token","refresh_token":"sk-ant-ort-real",'
                f'"refresh_token":"{PLACEHOLDER_CLAUDE_REFRESH_TOKEN}"}}'
            ).encode(),
        ),
        ("agy", (), agy_form),
        ("agy", form_ct + form_ct, agy_form),
        ("agy", ((b"Content-Type", b"text/plain"),), agy_form),
        (
            "agy",
            ((b"Content-Type", b"application/x-www-form-urlencoded; charset=utf-16"),),
            agy_form,
        ),
        (
            "agy",
            (*form_ct, (b"Content-Encoding", b"gzip")),
            agy_form,
        ),
        (
            "claude",
            json_ct,
            b'[{"grant_type":"refresh_token","refresh_token":"'
            + PLACEHOLDER_CLAUDE_REFRESH_TOKEN.encode()
            + b'"}]',
        ),
        ("claude", json_ct, b'{"grant_type":"refresh_token","refresh_token":123}'),
        ("agy", form_ct, b"grant_type=refresh_token&refresh_token=%ff"),
        ("agy", form_ct, b"\xff\xfe"),
    ]
    for provider, headers, body in rejected:
        assert not is_placeholder_refresh_request(provider, headers, body), (
            provider,
            headers,
            body,
        )
