"""Regression tests for quota history validation and endpoint threading fixes."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import http_json

import cliproxycli.daemon.apps as daemon_apps
from cliproxycli.config import parse_config
from cliproxycli.daemon.apps import HttpServerLimits
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.quota_history import (
    QUOTA_HISTORY_DIR,
    HistoryQuery,
    QuotaHistoryStore,
)
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.providers.base import token_hash

DAY = 86400.0
RUNNER_KEY = "runner-key-0123456789abcdef"
USAGE_KEY = "usage-key-0123456789abcdef0"
MGMT_KEY = "mgmt-key-" + "0" * 18
LEASE_ID = "0123456789abcdef0123456789abcdef"


def _make_daemon(
    tmp_path: Path,
    *,
    now: float = 120.0,
    http_limits: HttpServerLimits | None = None,
) -> tuple[PoolEngine, CLIProxyDaemon]:
    state_dir = tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "probe_s": 0.0,
            "management": {"listen": "127.0.0.1", "key": MGMT_KEY},
            "clients": [
                {"name": "runner", "key": RUNNER_KEY, "role": "runner"},
                {"name": "usage", "key": USAGE_KEY, "role": "usage"},
            ],
            "accounts": [{"id": "cx-1", "provider": "codex"}],
        }
    )
    engine = PoolEngine(cfg, options=PoolOptions(clock=lambda: now))
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen="127.0.0.1",
            port=0,
            proxy_port=0,
            management_port=0,
            http_limits=http_limits,
            start_pool=False,
        ),
    )
    daemon.start()
    return engine, daemon


def test_history_endpoints_encode_json_off_shared_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, daemon = _make_daemon(tmp_path)
    try:
        assert daemon._thread is not None
        loop_tid = daemon._thread.ident
        assert loop_tid is not None
        assert daemon.management_url is not None

        hist_dir = tmp_path / "state" / QUOTA_HISTORY_DIR
        hist_dir.mkdir(parents=True, mode=0o700)
        hk = token_hash(engine.accounts["cx-1"].home)
        row = json.dumps(
            {
                "ts": 60.0,
                "accounts": [{"id": "cx-1", "p": "codex", "h": "healthy", "hk": hk}],
            }
        )
        (hist_dir / "1970-01-01.jsonl").write_text(f"{row}\n", encoding="utf-8")

        encode_tids: list[int] = []
        entered_encode = threading.Event()
        release_encode = threading.Event()
        orig_json_response = daemon_apps.json_response

        def _spy_json_response(status: int, payload: dict[str, Any]) -> Any:
            if status == 200 and "points" in payload:
                encode_tids.append(threading.get_ident())
                if not entered_encode.is_set():
                    entered_encode.set()
                    assert release_encode.wait(timeout=5.0)
            return orig_json_response(status, payload)

        monkeypatch.setattr(daemon_apps, "json_response", _spy_json_response)

        mgmt_result: dict[str, Any] = {}

        def _fetch_mgmt() -> None:
            mgmt_result["out"] = http_json(
                daemon.management_url or "",
                "GET",
                "/v1/management/usage/history?since=0&until=120",
                MGMT_KEY,
            )

        worker = threading.Thread(target=_fetch_mgmt)
        worker.start()
        try:
            assert entered_encode.wait(timeout=5.0)
            status_code, status_body = http_json(
                daemon.management_url,
                "GET",
                "/v1/management/status",
                MGMT_KEY,
            )
            assert status_code == 200
            assert status_body["status"] == "ok"
        finally:
            release_encode.set()
            worker.join(timeout=5.0)

        assert not worker.is_alive()
        mgmt_code, mgmt_data = mgmt_result["out"]
        assert mgmt_code == 200
        assert len(mgmt_data["points"]) == 1

        ctrl_code, ctrl_data = http_json(
            daemon.base_url,
            "GET",
            "/v1/usage/history?since=0&until=120",
            USAGE_KEY,
        )
        assert ctrl_code == 200
        assert len(ctrl_data["points"]) == 1

        assert len(encode_tids) == 2
        assert all(tid != loop_tid for tid in encode_tids)
    finally:
        daemon.stop()
        engine.close()


def test_history_skips_non_finite_window_values_and_corrupt_window_shapes(
    tmp_path: Path,
) -> None:
    engine, daemon = _make_daemon(tmp_path)
    try:
        assert daemon.management_url is not None
        hist_dir = tmp_path / "state" / QUOTA_HISTORY_DIR
        hist_dir.mkdir(parents=True, mode=0o700)
        hk = token_hash(engine.accounts["cx-1"].home)
        acct_prefix = f'{{"id":"cx-1","p":"codex","h":"healthy","hk":"{hk}"'
        huge_int = "9" * 400

        def _acct_row(ts: float, extra: str) -> str:
            return f'{{"ts":{ts},"accounts":[{acct_prefix},{extra}}}]}}'

        rows = [
            _acct_row(10.0, '"w5":[0.25,100.0]'),
            _acct_row(20.0, '"w5":[1e400,100.0]'),
            _acct_row(21.0, '"w7":[0.5,1e400]'),
            _acct_row(22.0, '"w5":[-1e400,null]'),
            _acct_row(23.0, '"w5":[NaN,null]'),
            _acct_row(24.0, '"w5":[Infinity,null]'),
            _acct_row(25.0, f'"w5":[{huge_int},null]'),
            _acct_row(26.0, '"f":{"gemini":{"w5":[1e400,0]}}'),
            _acct_row(27.0, '"w5":[true,null]'),
            _acct_row(28.0, '"w5":[0.5]'),
            _acct_row(29.0, '"w5":"ab"'),
            f'{{"ts":30.0,"accounts":[{{"id":1e400,"p":"codex","h":"healthy","hk":"{hk}"}}]}}',
            _acct_row(40.0, '"w5":[0.5,null],"w7":[0,200]'),
        ]
        (hist_dir / "1970-01-01.jsonl").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )

        points, truncated = engine.quota_history.query(HistoryQuery(since=0, until=DAY))
        assert truncated is False
        assert [p["ts"] for p in points] == [10.0, 40.0]
        assert points[1]["accounts"][0]["windows"] == {
            "five_hour": {"used_fraction": 0.5, "reset_at": None},
            "seven_day": {"used_fraction": 0.0, "reset_at": 200.0},
        }

        for base_url, path, key in (
            (daemon.management_url, "/v1/management/usage/history", MGMT_KEY),
            (daemon.base_url, "/v1/usage/history", USAGE_KEY),
        ):
            code, payload = http_json(base_url, "GET", f"{path}?since=0&until=120", key)
            assert code == 200
            assert [p["ts"] for p in payload["points"]] == [10.0, 40.0]
    finally:
        daemon.stop()
        engine.close()


def test_history_skips_overflowing_and_non_finite_timestamps(tmp_path: Path) -> None:
    hist_dir = tmp_path / QUOTA_HISTORY_DIR
    hist_dir.mkdir(mode=0o700)
    accts = '[{"id":"cx-1","p":"codex","h":"healthy"}]'
    huge_320 = "1" + "0" * 319
    rows = [
        f'{{"ts":10.0,"accounts":{accts}}}',
        f'{{"ts":{huge_320},"accounts":{accts}}}',
        f'{{"ts":{huge_320}.0,"accounts":{accts}}}',
        f'{{"ts":1e400,"accounts":{accts}}}',
        f'{{"ts":NaN,"accounts":{accts}}}',
        f'{{"ts":Infinity,"accounts":{accts}}}',
        f'{{"ts":true,"accounts":{accts}}}',
        f'{{"ts":"20.0","accounts":{accts}}}',
        f'{{"ts":30,"accounts":{accts}}}',
        f'{{"ts":40.0,"accounts":{accts}}}',
    ]
    (hist_dir / "1970-01-01.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    points, truncated = QuotaHistoryStore(tmp_path).query(
        HistoryQuery(since=0.0, until=DAY)
    )
    assert truncated is False
    assert [p["ts"] for p in points] == [10.0, 30.0, 40.0]


def test_control_handlers_share_body_limit_enforcement(tmp_path: Path) -> None:
    engine, daemon = _make_daemon(tmp_path, http_limits=HttpServerLimits(max_body=32))
    try:
        oversized = {"padding": "x" * 64}
        cases = [
            ("/v1/leases/acquire", RUNNER_KEY),
            ("/v1/leases/sync", RUNNER_KEY),
            (f"/v1/leases/{LEASE_ID}/release", RUNNER_KEY),
            (f"/v1/leases/{LEASE_ID}/report", RUNNER_KEY),
        ]
        for path, key in cases:
            code, payload = http_json(daemon.base_url, "POST", path, key, oversized)
            assert code == 413, (path, code, payload)
            assert payload == {"error": "payload_too_large"}
    finally:
        daemon.stop()
        engine.close()
