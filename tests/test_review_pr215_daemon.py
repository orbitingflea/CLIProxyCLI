"""Daemon reload, credit consumption and quota history tests."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import http_json
from _reset_credit_helpers import (
    ADMIN_KEY,
    NOW,
    USAGE_KEY,
    seed_claude_home,
    write_script,
)
from test_review_pr215_fixes import _seed_agy_home

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon.apps import HttpServerLimits
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import next_wake_time
from cliproxycli.daemon.quota_history import (
    QUOTA_HISTORY_DIR,
    HistoryQuery,
    QuotaHistoryStore,
)
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import ProviderCommands

MGMT_KEY = "mgmt-key-" + "0" * 18


def test_rate_limited_claude_credits_reset_clears_limit_and_failed_refresh(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    seed_claude_home(state_dir / "accounts" / "cl-1" / "home")
    cl_ok = tmp_path / "cl_ok"
    cl_ok.write_text("1", encoding="utf-8")
    fake_cl = write_script(
        tmp_path / "fake_claude.py",
        f"""
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    req = msg.get("request", {{}})
    rid = msg.get("request_id")
    if req.get("subtype") == "initialize":
        resp = {{"account": {{"email": "cl@example.test", "subscriptionType": "max"}}}}
    elif open({str(cl_ok)!r}).read().strip() != "1":
        bad = {{"request_id": rid, "subtype": "error"}}
        print(json.dumps({{"type": "control_response", "response": bad}}), flush=True)
        continue
    else:
        w5 = {{"utilization": 0.0, "resets_at": "2026-06-15T15:00:00Z"}}
        resp = {{"rate_limits_available": True, "rate_limits": {{"five_hour": w5}}}}
    ok = {{"request_id": rid, "subtype": "success", "response": resp}}
    print(json.dumps({{"type": "control_response", "response": ok}}), flush=True)
""",
    )
    send_calls: list[str] = []

    def fake_send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        del acct, url, token, begin_by
        send_calls.append("GET" if body is None else "POST")
        if body is None:
            return 200, json.dumps(
                {
                    "five_hour": {"utilization": 100.0},
                    "cedar_ember": {
                        "eligible": True,
                        "next_grant_id": "g_1",
                        "grants": [
                            {
                                "id": "g_1",
                                "resets_left": 1,
                                "ends_at": "2099-01-01T00:00:00Z",
                                "paused": False,
                                "usable_now": True,
                                "type": "session",
                            }
                        ],
                    },
                }
            )
        return 200, json.dumps({"result": "reset"})

    base_dict: dict[str, Any] = {
        "state_dir": str(state_dir),
        "probe_s": 0.0,
        "poll_interval_s": 15.0,
        "history": {"enabled": True, "interval_s": 10.0, "retention_days": 7},
        "claude_reset_credits": {"enabled": True},
        "clients": [
            {
                "name": "admin",
                "key": ADMIN_KEY,
                "role": "admin",
                "allowed_providers": ["claude", "codex"],
            }
        ],
        "accounts": [{"id": "cl-1", "provider": "claude"}],
    }
    engine = PoolEngine(
        parse_config(base_dict),
        options=PoolOptions(
            commands=ProviderCommands(
                claude=lambda h: ([str(fake_cl)], {"CLAUDE_CONFIG_DIR": h})
            ),
            clock=lambda: NOW,
            claude_credit_sender=fake_send,
        ),
    )
    try:
        engine.snapshots["cl-1"] = UsageSnapshot(
            "cl-1", "claude", "rate_limited", NOW - 5, limited_until=NOW + 600.0
        )
        engine.tick()
        assert send_calls == ["GET"]
        assert engine.adapters["cl-1"].metadata().reset_credits is not None

        wake = next_wake_time(engine, NOW, None)
        assert wake == pytest.approx(NOW + 10.0)

        res = engine.consume_reset_credit("cl-1")
        assert res.ok and res.outcome == "reset" and res.refreshed is True
        snap_after = engine.snapshots["cl-1"]
        assert snap_after.health == "healthy"
        assert snap_after.limited_until is None
        assert res.request_id is not None
        engine.reset_credits.heard(res.request_id)

        cl_ok.write_text("0", encoding="utf-8")
        res2 = engine.consume_reset_credit("cl-1", credit_id="g_1")
        assert res2.ok and res2.outcome == "reset"
        assert res2.refreshed is False

        stale_client = engine.clients_by_name["admin"]
        narrowed = parse_config(
            {
                **base_dict,
                "clients": [
                    {
                        "name": "admin",
                        "key": ADMIN_KEY,
                        "role": "admin",
                        "allowed_providers": ["codex"],
                    }
                ],
            }
        )
        engine.reload(narrowed)
        denied = engine.consume_reset_credit(
            "cl-1", credit_id="g_1", client=stale_client
        )
        assert not denied.ok and denied.http_status == 403
    finally:
        engine.close()


def _credit_config(tmp_path: Path, home: Path, **options: Any) -> Config:
    return parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0.0,
            "claude_reset_credits": options,
            "accounts": [{"id": "cl-1", "provider": "claude", "home": str(home)}],
        }
    )


def test_claude_reload_preserves_service_forgets_rebuilt_and_guards_inflight(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    h1 = tmp_path / "h1"
    h2 = tmp_path / "h2"
    seed_claude_home(h1, access_token="tok-1")
    seed_claude_home(h2, access_token="tok-2")
    gate_started = threading.Event()
    gate_release = threading.Event()
    calls: list[tuple[str, str | None]] = []

    def gated_send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        del acct, url, begin_by
        calls.append((token, body))
        if body is None and gate_release.is_set() is False and len(calls) == 1:
            gate_started.set()
            gate_release.wait(timeout=5.0)
        if body is None:
            return 200, json.dumps(
                {
                    "five_hour": {"utilization": 10.0},
                    "cedar_ember": {
                        "eligible": True,
                        "next_grant_id": "g_old",
                        "grants": [
                            {
                                "id": "g_old",
                                "resets_left": 1,
                                "ends_at": "2099-01-01T00:00:00Z",
                                "paused": False,
                                "usable_now": True,
                                "type": "weekly",
                            }
                        ],
                    },
                }
            )
        return 500, "err"

    cfg1 = _credit_config(tmp_path, h1, enabled=True)
    engine = PoolEngine(
        cfg1,
        options=PoolOptions(clock=lambda: NOW, claude_credit_sender=gated_send),
    )
    try:
        t = threading.Thread(
            target=engine.reset_credits.refresh_claude_account,
            args=(engine, "cl-1"),
            kwargs={"force": True},
        )
        t.start()
        assert gate_started.wait(timeout=3.0)
        engine.reload(_credit_config(tmp_path, h1, enabled=False))
        gate_release.set()
        t.join(timeout=3.0)
        assert engine.adapters["cl-1"].metadata().reset_credits is None

        engine.reload(cfg1)
        first = engine.consume_reset_credit("cl-1", credit_id="g_old")
        assert first.error == "unconfirmed"
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        assert len((state_dir / "reset-claims").read_text().splitlines()) == 1
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        balance = engine.adapters["cl-1"].metadata().reset_credits
        assert balance is not None and balance.next_credit_id == "g_old"

        engine.reload(_credit_config(tmp_path, h2, enabled=True))
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        assert [token for token, body in calls if body] == ["tok-1", "tok-2"]
    finally:
        engine.close()


def test_claude_reload_preserves_service_without_send_override(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    h1 = tmp_path / "h1"
    seed_claude_home(h1, access_token="tok-1")
    cfg_real = _credit_config(tmp_path, h1, enabled=True, bun_path="/bin/true")
    eng2 = PoolEngine(cfg_real, options=PoolOptions(clock=lambda: NOW))
    try:
        first = eng2.consume_reset_credit("cl-1", credit_id="g_keep")
        assert first.error == "upstream_error"
        eng2.reload(_credit_config(tmp_path, h1, enabled=False))
        eng2.reload(_credit_config(tmp_path, h1, enabled=True, bun_path="/bin/false"))
        assert eng2.consume_reset_credit("cl-1").error == "upstream_error"
        assert not (state_dir / "reset-claims").exists()
    finally:
        eng2.close()


def test_quota_history_bounds_scoping_and_family_filter(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    h1 = tmp_path / "h1"
    h2 = tmp_path / "h2"
    _seed_agy_home(h1)
    _seed_agy_home(h2)

    def config(home: Path) -> Config:
        return parse_config(
            {
                "state_dir": str(state_dir),
                "probe_s": 0.0,
                "management": {"listen": "127.0.0.1", "key": MGMT_KEY},
                "clients": [{"name": "usage", "key": USAGE_KEY, "role": "usage"}],
                "accounts": [{"id": "a-1", "provider": "agy", "home": str(home)}],
            }
        )

    engine = PoolEngine(config(h1), options=PoolOptions(clock=lambda: NOW))
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen="127.0.0.1",
            port=0,
            proxy_port=0,
            management_port=0,
            http_limits=HttpServerLimits(max_body=32),
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        engine.snapshots["a-1"] = UsageSnapshot(
            "a-1",
            "agy",
            "healthy",
            NOW,
            families={
                "gemini": QuotaWindows(WindowUsage(0.2)),
                "secret-user@example.test": QuotaWindows(WindowUsage(0.9)),
            },
        )
        assert engine.quota_history.record(engine, NOW) is True
        raw_hist = "".join(
            p.read_text(encoding="utf-8")
            for p in (state_dir / QUOTA_HISTORY_DIR).glob("*.jsonl")
        )
        assert "secret-user@example.test" not in raw_hist
        assert "gemini" in raw_hist

        pts, trunc = engine.quota_history.query(
            HistoryQuery(since=-1e20, until=1e20, step_s=1e-305, limit=1)
        )
        assert len(pts) == 1 and trunc is False

        engine.reload(config(h2))
        code, data = http_json(
            daemon.base_url,
            "GET",
            f"/v1/usage/history?since={NOW - 60}&until={NOW + 60}",
            USAGE_KEY,
        )
        assert code == 200 and data["points"] == []

        assert daemon.management_url is not None
        code_big, _ = http_json(
            daemon.management_url,
            "POST",
            "/v1/management/accounts/a-1/reset-credits/consume",
            MGMT_KEY,
            {"credit_id": "x" * 64},
        )
        assert code_big == 413
    finally:
        daemon.stop()
        engine.close()


def test_quota_history_bounded_tail_and_downsampling(tmp_path: Path) -> None:
    store = QuotaHistoryStore(tmp_path)
    day_s = 86400.0
    hdir = tmp_path / QUOTA_HISTORY_DIR
    hdir.mkdir(parents=True, mode=0o700)
    for d in range(3):
        ts_base = NOW + d * day_s
        day_name = time.strftime("%Y-%m-%d", time.gmtime(ts_base)) + ".jsonl"
        rows = [
            json.dumps(
                {
                    "ts": ts_base + i * 60.0,
                    "accounts": [{"id": "a1", "p": "codex", "h": "healthy"}],
                }
            )
            for i in range(5)
        ]
        (hdir / day_name).write_text("\n".join(rows) + "\n", encoding="utf-8")

    pts, trunc = store.query(
        HistoryQuery(since=NOW - 10, until=NOW + 4 * day_s, limit=2)
    )
    assert trunc is True and len(pts) == 2
    assert pts[0]["ts"] == NOW + 2 * day_s + 180.0
    assert pts[1]["ts"] == NOW + 2 * day_s + 240.0

    pts_ds, trunc_ds = store.query(
        HistoryQuery(since=NOW - 10, until=NOW + 4 * day_s, step_s=120.0, limit=3)
    )
    assert trunc_ds is True
    last_day = NOW + 2 * day_s
    assert [p["ts"] - last_day for p in pts_ds] == [60.0, 180.0, 240.0]
