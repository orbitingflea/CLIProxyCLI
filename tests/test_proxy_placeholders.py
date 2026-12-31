"""Unit tests for Claude and Agy proxy-mode placeholder credential payloads."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import pytest
from test_daemon_server import PROXY_KEY, _http_json
from test_forced_switch_proxy import _start_proxy_stack

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.daemon import DaemonOptions
from cliproxycli.daemon.codec import format_acquire, format_credential
from cliproxycli.daemon.types import AcquireOutcome
from cliproxycli.hook.protocol import prepare
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    HookConfig,
    HookError,
    parse_credential,
)
from cliproxycli.model import AccountSpec, Lease
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import IssuedCredential
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.normalize import (
    build_agy_placeholder_payload,
    build_claude_placeholder_payload,
    build_codex_placeholder_payload,
)
from cliproxycli.proxy.rules import build_refresh_stub_body
from cliproxycli.tokens import (
    PLACEHOLDER_AGY_ACCESS_TOKEN,
    PLACEHOLDER_CLAUDE_ACCESS_TOKEN,
    PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    PLACEHOLDER_CODEX_JWT_SIGNATURE,
    PLACEHOLDER_CODEX_REFRESH_TOKEN,
    validate_proxy_placeholder_payload,
)

SIGN_KEY = b"0123456789abcdef0123456789abcdef"
NOW = 1_750_000_000.0
DEFAULT_CLAUDE_SCOPES = [
    "user:inference",
    "user:profile",
    "user:sessions:claude_code",
]


def test_claude_placeholder_copies_non_secret_metadata_and_defaults_scopes() -> None:
    acct = {
        "accountUuid": "acct-uuid-1",
        "organizationUuid": "org-uuid-1",
        "emailAddress": "alice@example.invalid",
    }
    bare = build_claude_placeholder_payload(acct, now=NOW)
    assert bare["credentials"]["scopes"] == DEFAULT_CLAUDE_SCOPES
    assert "subscriptionType" not in bare["credentials"]
    assert "rateLimitTier" not in bare["credentials"]
    assert bare["oauth_account"] == acct

    source_scopes = ["user:profile", "user:inference"]
    oauth = MappingProxyType(
        {
            "accessToken": "sk-ant-oat-secret-token",
            "refreshToken": "sk-ant-ort-secret-refresh",
            "expiresAt": int((NOW + 999) * 1000),
            "scopes": source_scopes,
            "subscriptionType": "max",
            "rateLimitTier": "default_claude_max_20x",
            "idToken": "secret-id-token",
            "clientSecret": "secret-client-secret",
        }
    )
    payload = build_claude_placeholder_payload(acct, now=NOW, oauth=oauth)
    creds = payload["credentials"]
    assert creds["accessToken"] == "cliproxycli-placeholder-claude-token"
    assert creds["refreshToken"] == "cliproxycli-placeholder-claude-refresh"
    assert creds["scopes"] == ["user:profile", "user:inference"]
    assert creds["subscriptionType"] == "max"
    assert creds["rateLimitTier"] == "default_claude_max_20x"
    source_scopes.append("mutated")
    assert creds["scopes"] == ["user:profile", "user:inference"]
    serialized = json.dumps(payload)
    for secret in (
        "sk-ant-oat-secret-token",
        "sk-ant-ort-secret-refresh",
        "secret-id-token",
        "secret-client-secret",
    ):
        assert secret not in serialized

    for bad_scopes in ([], "user:inference", [123, ""], ["   ", "\t"], None):
        fallback = build_claude_placeholder_payload(
            acct,
            now=NOW,
            oauth={
                "scopes": bad_scopes,
                "subscriptionType": "",
                "rateLimitTier": 42,
            },
        )
        assert fallback["credentials"]["scopes"] == DEFAULT_CLAUDE_SCOPES
        assert "subscriptionType" not in fallback["credentials"]
        assert "rateLimitTier" not in fallback["credentials"]


def test_claude_adapter_proxy_mode_preserves_metadata_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    cfg = parse_config({"refresh_margin_s": 60.0})

    home_full = tmp_path / "cl-full"
    home_full.mkdir(mode=0o700)
    (home_full / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acct-uuid-full",
                    "organizationUuid": "org-uuid-full",
                    "emailAddress": "full@example.invalid",
                }
            }
        ),
        encoding="utf-8",
    )
    (home_full / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "sk-ant-oat-real-full",
                    "refreshToken": "sk-ant-ort-real-full",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "scopes": ["user:inference", "user:profile"],
                    "subscriptionType": "max",
                    "rateLimitTier": "default_claude_max_20x",
                    "clientSecret": "real-extra-secret",
                }
            }
        ),
        encoding="utf-8",
    )
    adapter_full = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-full", "claude"), str(home_full)),
        cfg,
        clock=lambda: NOW,
    )
    pcred = adapter_full.issue_credential()
    creds = pcred.payload["credentials"]
    assert creds["scopes"] == ["user:inference", "user:profile"]
    assert creds["subscriptionType"] == "max"
    assert creds["rateLimitTier"] == "default_claude_max_20x"
    assert pcred.payload["oauth_account"]["accountUuid"] == "acct-uuid-full"
    assert pcred.access_token == "sk-ant-oat-real-full"
    serialized = json.dumps(pcred.payload)
    for secret in ("sk-ant-oat-real-full", "sk-ant-ort-real-full", "real-extra-secret"):
        assert secret not in serialized

    home_min = tmp_path / "cl-min"
    home_min.mkdir(mode=0o700)
    (home_min / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "sk-ant-oat-real-min",
                    "refreshToken": "sk-ant-ort-real-min",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "scopes": ["user:inference"],
                }
            }
        ),
        encoding="utf-8",
    )
    adapter_min = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-min", "claude"), str(home_min)),
        cfg,
        clock=lambda: NOW,
    )
    pcred_min = adapter_min.issue_credential()
    assert pcred_min.payload["credentials"]["scopes"] == ["user:inference"]
    assert "subscriptionType" not in pcred_min.payload["credentials"]
    assert "rateLimitTier" not in pcred_min.payload["credentials"]


def test_agy_placeholder_sets_auth_method_and_defaults_consumer() -> None:
    default_doc = build_agy_placeholder_payload(email="carol@example.invalid", now=NOW)
    assert default_doc["auth_method"] == "consumer"
    assert default_doc["id_token_email"] == "carol@example.invalid"
    assert default_doc["token"]["access_token"] == "cliproxycli-placeholder-agy-token"
    assert (
        default_doc["token"]["refresh_token"] == "cliproxycli-placeholder-agy-refresh"
    )
    assert default_doc["token"]["token_type"] == "Bearer"

    custom_doc = build_agy_placeholder_payload(
        email=None, now=NOW, auth_method="enterprise"
    )
    assert custom_doc["auth_method"] == "enterprise"
    assert "id_token_email" not in custom_doc

    blank_doc = build_agy_placeholder_payload(email=None, now=NOW, auth_method="   ")
    assert blank_doc["auth_method"] == "consumer"


def test_agy_adapter_proxy_mode_preserves_auth_method_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    cfg = parse_config({})
    fresh_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 7200.0))

    def make_home(name: str, extra: dict[str, object]) -> Path:
        home = tmp_path / name
        tok_path = home / AGY_TOKEN_FILE
        tok_path.parent.mkdir(parents=True, mode=0o700)
        doc: dict[str, object] = {
            "token": {
                "access_token": f"ya29.real-{name}",
                "refresh_token": f"1//real-{name}",
                "token_type": "Bearer",
                "expiry": fresh_iso,
            },
            "id_token_email": f"{name}@example.invalid",
            "id_token": f"secret-jwt-{name}",
            **extra,
        }
        tok_path.write_text(json.dumps(doc), encoding="utf-8")
        os.chmod(tok_path, 0o600)
        return home

    home_consumer = make_home("ag-consumer", {"auth_method": "consumer"})
    adapter_consumer = AgyAdapter(
        AccountConfig(AccountSpec("ag-consumer", "agy"), str(home_consumer)),
        cfg,
        clock=lambda: NOW,
    )
    pcred = adapter_consumer.issue_credential()
    assert pcred.payload["auth_method"] == "consumer"
    assert pcred.payload["id_token_email"] == "ag-consumer@example.invalid"
    assert pcred.access_token == "ya29.real-ag-consumer"
    serialized = json.dumps(pcred.payload)
    for secret in (
        "ya29.real-ag-consumer",
        "1//real-ag-consumer",
        "secret-jwt-ag-consumer",
    ):
        assert secret not in serialized

    home_custom = make_home("ag-custom", {"auth_method": "enterprise"})
    adapter_custom = AgyAdapter(
        AccountConfig(AccountSpec("ag-custom", "agy"), str(home_custom)),
        cfg,
        clock=lambda: NOW,
    )
    pcred_custom = adapter_custom.issue_credential()
    assert pcred_custom.payload["auth_method"] == "enterprise"


def test_shared_placeholder_validation_and_refresh_stubs() -> None:
    cl = build_claude_placeholder_payload({"accountUuid": "u1"}, now=NOW)
    cx = build_codex_placeholder_payload(
        chatgpt_account_id="acct-1", email="u@example.invalid", now=NOW
    )
    ag = build_agy_placeholder_payload(email="u@example.invalid", now=NOW)
    for prov, payload in (("claude", cl), ("codex", cx), ("agy", ag)):
        validate_proxy_placeholder_payload(prov, payload, secret_token="real-secret-99")

    cl_stub = json.loads(build_refresh_stub_body("claude", now=NOW))
    cx_stub = json.loads(
        build_refresh_stub_body("codex", now=NOW, chatgpt_account_id="acct-1")
    )
    ag_stub = json.loads(build_refresh_stub_body("agy", now=NOW))
    assert cl_stub["access_token"] == PLACEHOLDER_CLAUDE_ACCESS_TOKEN
    assert cl_stub["refresh_token"] == PLACEHOLDER_CLAUDE_REFRESH_TOKEN
    validate_proxy_placeholder_payload(
        "codex",
        {
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": None,
            "tokens": {
                "access_token": cx_stub["access_token"],
                "id_token": cx_stub["id_token"],
                "refresh_token": cx_stub["refresh_token"],
            },
        },
    )
    assert cx_stub["refresh_token"] == PLACEHOLDER_CODEX_REFRESH_TOKEN
    assert ag_stub["access_token"] == PLACEHOLDER_AGY_ACCESS_TOKEN

    secret = "real-claude-secret-token"
    stripped = build_claude_placeholder_payload(
        {
            "accountUuid": "u1",
            "displayName": "Alice",
            "profileFetchedAt": 1_750_000_000_000,
            "ccOnboardingFlags": ["done"],
            "accessToken": secret,
        },
        now=NOW,
    )
    assert stripped["oauth_account"] == {
        "accountUuid": "u1",
        "displayName": "Alice",
        "profileFetchedAt": 1_750_000_000_000,
        "ccOnboardingFlags": ["done"],
    }
    validate_proxy_placeholder_payload("claude", stripped, secret_token=secret)

    hdr = cx["tokens"]["access_token"].split(".")[0]
    bad_claims = "eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsInN1YiI6InJlYWwifQ"
    forged_jwt = f"{hdr}.{bad_claims}.{PLACEHOLDER_CODEX_JWT_SIGNATURE}"
    cx_jwt_leak = build_codex_placeholder_payload(
        chatgpt_account_id="acct-1", email=secret, now=NOW
    )
    bad_cases: list[tuple[str, object, str | None]] = [
        ("claude", {"credentials": {"accessToken": secret, "refreshToken": ""}}, None),
        ("claude", {**cl, "credentials": {**cl["credentials"], "extra": secret}}, None),
        ("claude", {**cl, "oauth_account": {"accessToken": secret}}, None),
        ("claude", {**cl, "oauth_account": {"emailAddress": f"x-{secret}"}}, secret),
        ("codex", {**cx, "OPENAI_API_KEY": secret}, None),
        ("codex", {**cx, "tokens": {**cx["tokens"], "access_token": forged_jwt}}, None),
        ("codex", {**cx, "tokens": {**cx["tokens"], "refresh_token": secret}}, None),
        ("codex", cx_jwt_leak, secret),
        ("agy", {**ag, "id_token": secret}, None),
        ("agy", {**ag, "token": {**ag["token"], "access_token": secret}}, None),
        ("unknown", cl, None),
        ("claude", ["not-a-mapping"], None),
    ]
    for prov, bad_payload, secret_tok in bad_cases:
        with pytest.raises(ValueError) as exc_info:
            validate_proxy_placeholder_payload(
                prov, bad_payload, secret_token=secret_tok
            )
        assert secret not in str(exc_info.value)


def test_daemon_serialization_and_acquire_block_real_proxy_secrets(
    tmp_path: Path,
) -> None:
    secret = "real-claude-leaked-token"
    real_payload = {"credentials": {"accessToken": secret, "refreshToken": ""}}
    lease = Lease("sbx", "l-1", "claude", "cl-1", "long", 1, NOW, NOW + 60)
    bad_cred = IssuedCredential(
        "claude", "cl-1", real_payload, "sha-1", access_token=secret
    )
    with pytest.raises(ValueError) as exc_info:
        format_credential(bad_cred)
    assert secret not in str(exc_info.value)
    with pytest.raises(ValueError, match="mismatched credential"):
        format_acquire(AcquireOutcome(ok=True, lease=lease, credential=bad_cred))

    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0,
            "clients": [{"name": "sbx", "key": PROXY_KEY, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}
            ],
        }
    )
    with _start_proxy_stack(cfg, daemon_options=DaemonOptions(start_pool=False)) as (
        daemon,
        eng,
        _ca,
        _clock,
        _seen,
    ):
        with patch.object(
            eng.adapters["cl-1"], "issue_credential", return_value=bad_cred
        ):
            code, body = _http_json(
                daemon.base_url,
                "POST",
                "/v1/leases/acquire",
                key=PROXY_KEY,
                body={"lease_id": "leak-1", "provider": "claude", "lane": "long"},
            )
        assert code == 500 and body == {"error": "internal_error"}
        assert secret not in json.dumps(body) and eng.active_leases() == []


def test_hook_parse_and_prepare_block_real_proxy_secrets(tmp_path: Path) -> None:
    cl_ok = build_claude_placeholder_payload({"accountUuid": "u1"}, now=NOW)
    cx_ok = build_codex_placeholder_payload(
        chatgpt_account_id="acct-1", email="u@example.invalid", now=NOW
    )
    ag_ok = build_agy_placeholder_payload(email="u@example.invalid", now=NOW)
    for prov, payload in (("claude", cl_ok), ("codex", cx_ok), ("agy", ag_ok)):
        cred = {"provider": prov, "payload": payload}
        assert parse_credential(prov, cred) == cred

    real_payloads = {
        "claude": {"credentials": {"accessToken": "real-claude", "refreshToken": ""}},
        "codex": {
            "auth_mode": "chatgpt",
            "tokens": {
                "access_token": "real",
                "id_token": "real",
                "refresh_token": "real",
            },
        },
        "agy": {"token": {"access_token": "ya29.real", "refresh_token": "1//real"}},
    }
    bad_c = {"provider": "claude", "payload": real_payloads["claude"]}
    assert parse_credential("claude", bad_c) is None

    root = tmp_path / "containers"
    hcfg = HookConfig("http://127.0.0.1:1", PROXY_KEY, str(root), str(tmp_path))
    for epoch, (prov, bad_payload) in enumerate(real_payloads.items(), start=1):
        sid = f"prep-{prov}"
        bad_acq = {
            "lease_id": sid,
            "lease_epoch": epoch,
            "lease_token": f"tok-{epoch}",
            "provider": prov,
            "credential": {
                "provider": prov,
                "payload": bad_payload,
            },
        }
        released: list[tuple[str, int]] = []
        with (
            patch(
                "cliproxycli.hook.protocol._acquire_from_daemon", return_value=bad_acq
            ),
            patch(
                "cliproxycli.hook.protocol.release_lease",
                side_effect=lambda _cfg, owner, *_a, out=released: out.append(
                    (owner.lease_id, owner.lease_epoch)
                ),
            ),
            pytest.raises(HookError) as err_info,
        ):
            prepare(hcfg, {"v": 1, "session_id": sid, "provider": prov})
        assert err_info.value.exit_code == EXIT_DAEMON_ERROR
        assert err_info.value.error == "invalid_daemon_response"
        assert released == [(sid, epoch)] and not (root / sid).exists()
