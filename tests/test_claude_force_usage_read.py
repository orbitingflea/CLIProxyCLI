"""Regression tests for Claude forced usage reads and post-reset staleness checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    claude_balance,
    claude_config,
    claude_home,
    mark_limited,
    post_consume,
    run_daemon,
    seed_claude_home,
    write_script,
)

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec
from cliproxycli.providers.base import (
    ProviderCommands,
    ensure_claude_ids_in_doc,
    read_claude_config,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.telemetry import enforce_claude_telemetry_settings


def _set_state(path: Path, **changes: Any) -> dict[str, Any]:
    """Change and return what the cache-aware fake Claude CLI reports."""
    state = (json.loads(path.read_text()) if path.exists() else {}) | changes
    path.write_text(json.dumps(state))
    return state


def _commands(tmp_path: Path, script: Path) -> ProviderCommands:
    """Seed account cl-1 and return its fake CLI."""
    seed_claude_home(claude_home(tmp_path))
    return ProviderCommands(claude=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}))


def _write_cache_aware_claude(tmp_path: Path, state_path: Path) -> Path:
    """Fake Claude CLI mirroring `cachedUsageUtilization` 60s cache / 1h fallback."""
    return write_script(
        tmp_path / "fake_claude_cached.py",
        f"""
import json, os, sys

home = os.environ["CLAUDE_CONFIG_DIR"]
cfg_path = os.path.join(home, ".claude.json")
state_path = {str(state_path)!r}

def respond(rid, resp):
    print(
        json.dumps({{
            "type": "control_response",
            "response": {{"request_id": rid, "subtype": "success", "response": resp}},
        }}),
        flush=True,
    )

for line in sys.stdin:
    msg = json.loads(line)
    req = msg.get("request", {{}})
    rid = msg.get("request_id")
    sub = req.get("subtype")
    if sub == "initialize":
        acct = {{"email": "cl1@example.test", "subscriptionType": "max"}}
        respond(rid, {{"account": acct}})
        continue
    if sub != "get_usage":
        continue
    st = json.loads(open(state_path, encoding="utf-8").read())
    now_ms = int(st["now"] * 1000)
    cfg = json.loads(open(cfg_path, encoding="utf-8").read())
    cached = cfg.get("cachedUsageUtilization")
    if isinstance(cached, dict) and isinstance(cached.get("fetchedAtMs"), (int, float)):
        age_ms = now_ms - cached["fetchedAtMs"]
        if age_ms < 60_000:
            lim = cached["rate_limits"]
            respond(rid, {{"rate_limits_available": True, "rate_limits": lim}})
            continue
    st["live_fetches"] = st.get("live_fetches", 0) + 1
    open(state_path, "w", encoding="utf-8").write(json.dumps(st))
    if st.get("upstream_fail"):
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("fetchedAtMs"), (int, float))
            and now_ms - cached["fetchedAtMs"] < 3_600_000
        ):
            lim = cached["rate_limits"]
            respond(rid, {{"rate_limits_available": True, "rate_limits": lim}})
        else:
            respond(rid, {{"rate_limits_available": False, "rate_limits": None}})
        continue
    limits = {{
        "five_hour": {{
            "utilization": st["five_hour_pct"],
            "resets_at": "2026-06-15T15:00:00Z",
        }},
        "seven_day": {{
            "utilization": 50.0,
            "resets_at": "2026-06-20T00:00:00Z",
        }},
    }}
    cfg["cachedUsageUtilization"] = {{"fetchedAtMs": now_ms, "rate_limits": limits}}
    open(cfg_path, "w", encoding="utf-8").write(json.dumps(cfg))
    respond(rid, {{"rate_limits_available": True, "rate_limits": limits}})
""",
    )


def test_claude_consume_reset_forces_fresh_usage_read_past_cache(
    tmp_path: Path,
) -> None:
    now = [NOW]
    state_path = tmp_path / "claude_state.json"
    _set_state(state_path, now=NOW, five_hour_pct=100.0, live_fetches=0)
    script = _write_cache_aware_claude(tmp_path, state_path)

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["grant_cl_1"])
        _set_state(state_path, five_hour_pct=0.0)
        return 200, json.dumps({"result": "reset"})

    cfg_path = claude_home(tmp_path) / ".claude.json"
    commands = _commands(tmp_path, script)
    with run_daemon(claude_config(tmp_path), now, commands, sender) as (engine, daemon):
        engine.tick()
        assert _set_state(state_path)["live_fetches"] == 1
        mark_limited(engine, "cl-1", "claude")

        # Advance 10s (still within Claude Code's 60s cachedUsageUtilization window).
        now[0] = NOW + 10.0
        _set_state(state_path, now=now[0])

        # Regular unforced read still uses the 60s cache (no extra upstream hit).
        unforced = engine.adapters["cl-1"].read_usage(force=False)
        assert unforced.health == "healthy"
        assert unforced.windows.five_hour is not None
        assert unforced.windows.five_hour.used_fraction == pytest.approx(1.0)
        assert _set_state(state_path)["live_fetches"] == 1

        # Reset-credit consume must bypass cachedUsageUtilization and record 0% usage.
        code, res = post_consume(daemon, "cl-1")
        assert code == 200
        assert res["outcome"] == "reset"
        assert res["refreshed"] is True

        assert _set_state(state_path)["live_fetches"] == 2
        cfg_after = json.loads(cfg_path.read_text())
        assert cfg_after["oauthAccount"]["emailAddress"] == "cl1@example.test"
        assert cfg_after["cachedUsageUtilization"]["fetchedAtMs"] == int(
            (NOW + 10.0) * 1000
        )

        acct = account_usage(daemon, "cl-1")
        assert acct["health"] == "healthy"
        assert acct["limited_until"] is None
        assert acct["cooldown_until"] is None
        assert acct["windows"]["five_hour"]["used_fraction"] == pytest.approx(0.0)
        assert acct["read_at"] == pytest.approx(NOW + 10.0, abs=1e-6)


def test_claude_consume_reset_fails_closed_when_upstream_fails_after_cache_clear(
    tmp_path: Path,
) -> None:
    now = [NOW]
    state_path = tmp_path / "claude_state.json"
    _set_state(state_path, now=NOW, five_hour_pct=100.0, live_fetches=0)
    script = _write_cache_aware_claude(tmp_path, state_path)

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["grant_cl_1"])
        _set_state(state_path, upstream_fail=True)
        return 200, json.dumps({"result": "reset"})

    cfg_path = claude_home(tmp_path) / ".claude.json"
    commands = _commands(tmp_path, script)
    with run_daemon(claude_config(tmp_path), now, commands, sender) as (engine, daemon):
        engine.tick()
        mark_limited(engine, "cl-1", "claude")

        # Advance 120s (> 60s cache TTL, < 1h fallback window).
        now[0] = NOW + 120.0
        _set_state(state_path, now=now[0])

        code, res = post_consume(daemon, "cl-1")
        assert code == 200
        assert res["outcome"] == "reset"
        assert res["refreshed"] is False

        # Must not clear rate limits or report healthy using the pre-reset cache.
        snap = engine.snapshots["cl-1"]
        assert snap.health == "rate_limited"
        assert snap.limited_until == pytest.approx(NOW + 600.0, abs=1e-6)
        cfg_after = json.loads(cfg_path.read_text())
        assert "cachedUsageUtilization" not in cfg_after


def test_reset_rejects_stale_pre_redemption_snapshot_without_clearing_limits(
    tmp_path: Path,
) -> None:
    now = [NOW]
    stale_ms = int((NOW - 10.0) * 1000)

    # 1. ClaudeAdapter.read_usage(force=True) rejects a stale fetchedAtMs reply.
    cl_home_direct = tmp_path / "cl-direct"
    seed_claude_home(cl_home_direct)
    stale_script = write_script(
        tmp_path / "fake_claude_stale.py",
        f"""
import json, os, sys

home = os.environ["CLAUDE_CONFIG_DIR"]
cfg_path = os.path.join(home, ".claude.json")
for line in sys.stdin:
    msg = json.loads(line)
    req = msg.get("request", {{}})
    rid = msg.get("request_id")
    if req.get("subtype") == "initialize":
        resp = {{"account": {{"email": "cl1@example.test", "subscriptionType": "max"}}}}
    else:
        cfg = json.loads(open(cfg_path, encoding="utf-8").read())
        cfg["cachedUsageUtilization"] = {{"fetchedAtMs": {stale_ms}}}
        open(cfg_path, "w", encoding="utf-8").write(json.dumps(cfg))
        w5 = {{"utilization": 99.0, "resets_at": "2026-06-15T15:00:00Z"}}
        resp = {{
            "rate_limits_available": True,
            "rate_limits": {{"five_hour": w5}},
        }}
    print(
        json.dumps({{
            "type": "control_response",
            "response": {{"request_id": rid, "subtype": "success", "response": resp}},
        }}),
        flush=True,
    )
""",
    )
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-direct", "claude"), str(cl_home_direct)),
        parse_config({}),
        command=lambda h: ([str(stale_script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: now[0],
    )
    forced_stale = adapter.read_usage(force=True)
    assert forced_stale.health == "unknown"

    # 2. End-to-end consume with stale_script keeps rate_limited and refreshed=False.
    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["grant_cl_1"])
        return 200, json.dumps({"result": "reset"})

    commands = _commands(tmp_path, stale_script)
    with run_daemon(claude_config(tmp_path), now, commands, sender) as (engine, daemon):
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        mark_limited(engine, "cl-1", "claude")

        code, res = post_consume(daemon, "cl-1")

        assert code == 200
        assert res["outcome"] == "reset"
        assert res["refreshed"] is False
        snap = engine.snapshots["cl-1"]
        assert snap.health == "rate_limited"
        assert snap.limited_until == pytest.approx(NOW + 600.0, abs=1e-6)
        assert snap.windows.five_hour is not None
        assert snap.windows.five_hour.used_fraction == pytest.approx(1.0)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory mode 0500")
def test_claude_force_read_usage_fails_closed_when_cache_clear_fails(
    tmp_path: Path,
) -> None:
    home = tmp_path / "cl-ro"
    seed_claude_home(home)
    cfg_path = home / ".claude.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["cachedUsageUtilization"] = {"fetchedAtMs": int((NOW - 5.0) * 1000)}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    invoked = [0]

    def cmd(h: str) -> tuple[list[str], dict[str, str]]:
        invoked[0] += 1
        return ["/bin/false"], {"CLAUDE_CONFIG_DIR": h}

    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-ro", "claude"), str(home)),
        parse_config({}),
        command=cmd,
        clock=lambda: NOW,
    )
    ensure_claude_ids_in_doc(str(cfg_path), read_claude_config(str(cfg_path)))
    enforce_claude_telemetry_settings(str(home), replace_symlinks=False)
    os.chmod(home, 0o500)
    try:
        snap = adapter.read_usage(force=True)
        assert snap.health == "unknown"
        assert invoked[0] == 0
    finally:
        os.chmod(home, 0o700)
