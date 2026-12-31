"""Tests for native usage `plan`, Codex CLI reset credits, and Claude opt-in switch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import http_json
from _reset_credit_helpers import (
    NOW,
    USAGE_KEY,
    account_usage,
    base_config,
    claude_balance,
    claude_command,
    codex_command,
    codex_credit,
    codex_state,
    post_consume,
    run_daemon,
    write_script,
)

from cliproxycli._config_features import ClaudeResetCreditsConfig
from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.server import CLIProxyDaemon
from cliproxycli.providers.base import Command, ProviderCommands
from cliproxycli.reset_credits import (
    parse_claude_reset_credits,
    parse_codex_reset_credits,
    resolve_agy_plan,
    resolve_claude_plan,
    resolve_codex_plan,
)

RUNNER_KEY = "runner-key-0123456789abcdef"
SCOPED_ADMIN_KEY = "scoped-admin-key-0123456789"
MGMT_KEY = "mgmt-key-" + "0" * 18


def _agy_command(tmp_path: Path) -> Command:
    home = tmp_path / "state" / "accounts" / "ag-1" / "home"
    token = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    token.parent.mkdir(parents=True, mode=0o700)
    login = {
        "token": {
            "access_token": "ya29.fake-ag-1",
            "refresh_token": "1//fake-ag-1",
            "expiry": "2099-01-01T00:00:00Z",
        },
        "auth_method": "consumer",
        "id_token_email": "ag1@example.test",
    }
    token.write_text(json.dumps(login))
    token.chmod(0o600)
    bucket = {
        "id": "gemini-5h",
        "window": "5h",
        "remaining_fraction": 0.9,
        "reset_time": "2026-06-15T15:00:00Z",
    }
    data = {"groups": [{"name": "Gemini", "buckets": [bucket]}]}
    reply = {"status": "SUCCESS", "command": {"name": "usage", "data": data}}
    script = write_script(tmp_path / "fake_agy.py", f"print({json.dumps(reply)!r})\n")
    return lambda h: ([str(script)], {"HOME": h})


def test_claude_reset_credits_config_defaults_and_validation() -> None:
    cfg = parse_config({})
    assert cfg.claude_reset_credits == ClaudeResetCreditsConfig(enabled=False)
    cfg_on = parse_config(
        {
            "claude_reset_credits": {
                "enabled": True,
                "bun_path": "/usr/local/bin/bun",
                "claude_path": "/usr/local/bin/claude",
                "read_interval_s": 3600,
                "retry_interval_s": 60,
            }
        }
    )
    assert cfg_on.claude_reset_credits.enabled is True
    assert cfg_on.claude_reset_credits.bun_path == "/usr/local/bin/bun"
    for bad in (
        {"claude_reset_credits": {"unknown": True}},
        {"claude_reset_credits": {"enabled": "true"}},
        {"claude_reset_credits": {"bun_path": ""}},
        {"claude_reset_credits": {"read_interval_s": 10}},
        {"claude_reset_credits": {"retry_interval_s": 5}},
    ):
        with pytest.raises(ValueError):
            parse_config(bad)


def test_plan_and_reset_credit_parsers() -> None:
    assert resolve_claude_plan("max", "default_claude_max_20x") == "max_20x"
    assert resolve_claude_plan("max", "default_claude_max_5x") == "max_5x"
    assert resolve_claude_plan("pro", "default_claude_ai") == "pro"
    assert resolve_codex_plan("pro", "plus") == "pro"
    assert resolve_codex_plan("unknown", "plus") == "plus"
    assert resolve_agy_plan({"current_tier": {"name": "Ultra"}}) == "Ultra"
    assert resolve_agy_plan({}) is None

    cx = parse_codex_reset_credits(
        {
            "availableCount": 2,
            "credits": [
                {"id": "c2", "status": "available", "expiresAt": 2000},
                {"id": "c1", "status": "available", "expiresAt": 1000},
                {"id": "c0", "status": "used", "expiresAt": 500},
            ],
        }
    )
    assert cx is not None
    assert cx.available_count == 2
    assert cx.next_expires_at == 1000.0
    assert cx.next_credit_id == "c1"

    cl = parse_claude_reset_credits(
        {
            "eligible": True,
            "next_grant_id": "g_wk",
            "grants": [
                {
                    "id": "g_exp",
                    "resets_left": 1,
                    "ends_at": "2020-01-01T00:00:00Z",
                    "paused": False,
                    "usable_now": True,
                    "type": "session",
                },
                {
                    "id": "g_wk",
                    "resets_left": 2,
                    "ends_at": "2099-01-01T00:00:00Z",
                    "paused": False,
                    "usable_now": True,
                    "type": "weekly",
                },
                {
                    "id": "g_fable",
                    "resets_left": 1,
                    "ends_at": "2099-02-01T00:00:00Z",
                    "paused": False,
                    "usable_now": True,
                    "gives_back_weekly": True,
                },
            ],
        },
        NOW,
    )
    assert cl is not None
    assert cl.available_count == 3
    assert cl.next_credit_id == "g_wk"
    assert [o.kind for o in cl.options] == ["weekly", "fable"]


def _assert_codex_retry_and_refresh(
    daemon: CLIProxyDaemon, engine: PoolEngine, config: dict[str, Any], tmp_path: Path
) -> None:
    assert post_consume(daemon, "cx-1", "cx_cred_1") == (502, {"error": "needs_login"})
    engine.reload(parse_config({**config, "poll_interval_s": 120.0}))
    limited = (429, {"error": "rate_limited", "retryable": True})
    assert post_consume(daemon, "cx-1", "cx_cred_1") == limited
    code, res = post_consume(daemon, "cx-1", "cx_cred_1")
    assert (code, res["outcome"], res["refreshed"]) == (200, "reset", True)
    assert res["reset_credits"]["available_count"] == 1
    assert res["reset_credits"]["next_credit_id"] == "cx_cred_2"
    calls = codex_state(tmp_path)["consume_calls"]
    assert [call["creditId"] for call in calls] == ["cx_cred_1"] * 3
    assert calls[0]["idempotencyKey"]
    assert len({call["idempotencyKey"] for call in calls}) == 3


def _assert_claude_hot_reload_flow(
    daemon: CLIProxyDaemon,
    engine: PoolEngine,
    config: dict[str, Any],
    claude_calls: list[str | None],
) -> None:
    engine.reload(parse_config({**config, "claude_reset_credits": {"enabled": True}}))
    engine.refresh_account("cl-1")
    assert len(claude_calls) == 1
    balance = account_usage(daemon, "cl-1")["reset_credits"]
    assert balance["available_count"] == 1
    assert balance["next_credit_id"] == "grant_cl_1"

    assert daemon.management_url is not None
    path = "/v1/management/accounts/cl-1/reset-credits/consume"
    code, res = http_json(daemon.management_url, "POST", path, MGMT_KEY, {})
    assert (code, res["outcome"], res["refreshed"]) == (200, "reset", True)
    assert res["credit_id"] == "grant_cl_1"

    engine.reload(parse_config(config))
    assert account_usage(daemon, "cl-1")["reset_credits"] is None


def test_usage_plan_codex_credits_and_claude_default_off_http(tmp_path: Path) -> None:
    claude_calls: list[str | None] = []

    def fake_claude_send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        claude_calls.append(body)
        if body is None:
            return 200, claude_balance(["grant_cl_1"])
        return 200, '{"result":"reset"}'

    config = base_config(
        tmp_path,
        {"id": "cl-1", "provider": "claude"},
        {"id": "cx-1", "provider": "codex"},
        {"id": "ag-1", "provider": "agy"},
    )
    config["management"] = {"listen": "127.0.0.1", "key": MGMT_KEY}
    config["clients"] += [
        {"name": "runner", "key": RUNNER_KEY, "role": "runner"},
        {
            "name": "scoped-admin",
            "key": SCOPED_ADMIN_KEY,
            "role": "admin",
            "allowed_providers": ["codex"],
        },
    ]
    offered = [
        codex_credit("cx_cred_2", NOW + 2e6),
        codex_credit("cx_cred_1", NOW + 1e6),
    ]
    commands = ProviderCommands(
        claude=claude_command(tmp_path),
        codex=codex_command(
            tmp_path,
            offered,
            {"code": 401, "message": "unauthorized"},
            {"code": 429, "message": "rate limit"},
            "reset",
            plan="plus",
        ),
        agy=_agy_command(tmp_path),
    )
    with run_daemon(config, [NOW], commands, fake_claude_send) as (engine, daemon):
        engine.tick()
        claude, codex, agy = (
            account_usage(daemon, account_id) for account_id in ("cl-1", "cx-1", "ag-1")
        )
        plans = (claude["plan"], codex["plan"], agy["plan"])
        assert plans == ("max_20x", "pro", "consumer")
        assert claude["reset_credits"] is None and agy["reset_credits"] is None
        assert codex["reset_credits"]["available_count"] == 2
        assert codex["reset_credits"]["next_expires_at"] == NOW + 1e6
        assert codex["reset_credits"]["next_credit_id"] == "cx_cred_1"

        for key in (RUNNER_KEY, USAGE_KEY):
            assert post_consume(daemon, "cx-1", key=key)[0] == 403
        assert post_consume(daemon, "cl-1", key=SCOPED_ADMIN_KEY)[0] == 403

        code, res = post_consume(daemon, "ag-1")
        assert (code, res["error"]) == (400, "unsupported_provider")
        code, res = post_consume(daemon, "cl-1", "grant_cl_1")
        assert (code, res["error"]) == (403, "claude_reset_credits_disabled")
        assert claude_calls == []

        _assert_codex_retry_and_refresh(daemon, engine, config, tmp_path)
        _assert_claude_hot_reload_flow(daemon, engine, config, claude_calls)
