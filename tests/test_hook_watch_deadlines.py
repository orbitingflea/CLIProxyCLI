"""Regression tests for WatchRunner forwarding updated restart deadlines."""

from __future__ import annotations

import io
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    hook_cfg,
    hook_daemon_cfg,
    live_hook_daemon,
    parse_ndjson,
    start_sync_stub,
    wait_until,
)
from test_daemon_server import _FakeClock

from cliproxycli.hook import WatchRunner, prepare
from cliproxycli.hook.watch import (
    RestartMarker,
    has_pending_grace,
    next_restart_notice,
)


def _claude_accounts(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        {
            "id": "cl-1",
            "provider": "claude",
            "home": str(tmp_path / "cl-1"),
            "cutoff_5h": 0.90,
            "leave_when_used_up": True,
        }
    ]


def _wait_for_events(
    out: io.StringIO, count: int, timeout_s: float = 2.0
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        events = parse_ndjson(out)
        if len(events) >= count:
            return events
        time.sleep(0.02)
    return parse_ndjson(out)


def test_watch_emits_tightened_grace_deadline_and_immediate_revocation(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(time.time())
    accounts = _claude_accounts(tmp_path)
    spec = HookDaemonSpec(
        lease_ttl_s=200.0,
        switch_grace_s=120.0,
        use_fake_clock=False,
        clock=clock,
        refresh=("cl-1",),
    )
    with live_hook_daemon(tmp_path, accounts, spec) as (_, eng, daemon):
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        prep = prepare(
            hcfg,
            {"v": 1, "session_id": "grace-upd", "provider": "claude", "lane": "long"},
        )
        out = io.StringIO()
        runner = WatchRunner(hcfg, out_stream=out, initial_backoff_s=0.05)
        runner.start()
        try:
            assert wait_until(lambda: daemon.hub.stream_count() >= 1, timeout_s=10.0)
            runner.handle_command(
                {
                    "cmd": "track",
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                    "provider": "claude",
                    "host_config_dir": prep["host_config_dir"],
                }
            )
            t0 = clock()
            runner.handle_command(
                {
                    "cmd": "report",
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                }
            )
            events = _wait_for_events(out, 1)
            assert len(events) == 1
            assert events[0]["reason"] == "cutoff_reached"
            assert events[0]["deadline_at"] == pytest.approx(t0 + 120.0, abs=1e-6)

            clock.t += 10.0
            eng.reload(
                hook_daemon_cfg(
                    tmp_path,
                    accounts,
                    HookDaemonSpec(lease_ttl_s=200.0, switch_grace_s=300.0),
                )
            )
            time.sleep(0.15)
            assert len(parse_ndjson(out)) == 1

            clock.t += 10.0
            eng.reload(
                hook_daemon_cfg(
                    tmp_path,
                    accounts,
                    HookDaemonSpec(lease_ttl_s=200.0, switch_grace_s=60.0),
                )
            )
            events = _wait_for_events(out, 2)
            assert len(events) == 2
            assert events[1]["reason"] == "cutoff_reached"
            assert events[1]["deadline_at"] == pytest.approx(t0 + 80.0, abs=1e-6)

            eng.reload(
                hook_daemon_cfg(
                    tmp_path,
                    accounts,
                    HookDaemonSpec(lease_ttl_s=200.0, switch_grace_s=0.0),
                )
            )
            events = _wait_for_events(out, 3)
            assert len(events) == 3
            assert events[2]["reason"] == "cutoff_reached"
            assert events[2]["deadline_at"] is None

            eng.tick()
            time.sleep(0.15)
            assert len(parse_ndjson(out)) == 3
        finally:
            runner.stop()


def test_watch_emits_immediate_override_and_suppresses_stale_deadlines(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(time.time())
    accounts = _claude_accounts(tmp_path)
    spec = HookDaemonSpec(
        lease_ttl_s=200.0,
        switch_grace_s=120.0,
        use_fake_clock=False,
        clock=clock,
        refresh=("cl-1",),
    )
    with live_hook_daemon(tmp_path, accounts, spec) as (_, eng, daemon):
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        prep = prepare(
            hcfg,
            {"v": 1, "session_id": "grace-ovr", "provider": "claude", "lane": "long"},
        )
        out = io.StringIO()
        runner = WatchRunner(hcfg, out_stream=out, renew_interval_s=0)
        runner.handle_command(
            {
                "cmd": "track",
                "lease_id": prep["lease_id"],
                "lease_epoch": prep["lease_epoch"],
                "provider": "claude",
                "host_config_dir": prep["host_config_dir"],
            }
        )
        t0 = clock()
        runner.handle_command(
            {
                "cmd": "report",
                "lease_id": prep["lease_id"],
                "lease_epoch": prep["lease_epoch"],
                "five_hour": {"used_fraction": 0.95},
            }
        )
        runner.handle_command(
            {
                "cmd": "report",
                "lease_id": prep["lease_id"],
                "lease_epoch": prep["lease_epoch"],
                "error_kind": "needs_login",
            }
        )
        runner._emit_restart_from_dict(
            {**prep, "reason": "cutoff_reached", "deadline_at": t0 + 120.0}
        )
        runner._emit_restart_from_dict({**prep, "reason": "needs_login"})
        events = parse_ndjson(out)
        assert len(events) == 2
        assert events[0]["reason"] == "cutoff_reached"
        assert events[0]["deadline_at"] == pytest.approx(t0 + 120.0, abs=1e-6)
        assert events[1]["reason"] == "needs_login"
        assert events[1]["deadline_at"] is None

        eng.reload(
            replace(
                hook_daemon_cfg(
                    tmp_path,
                    accounts,
                    HookDaemonSpec(lease_ttl_s=200.0, switch_grace_s=120.0),
                ),
                clients=(),
            )
        )
        runner.handle_command({"cmd": "report", **prep})
        events = parse_ndjson(out)
        assert len(events) == 3
        assert events[2]["reason"] == "client_revoked"
        assert events[2]["deadline_at"] is None
        assert prep["lease_id"] not in runner._tracked


def test_watch_syncs_graced_lease_on_sse_reconnect_for_updated_deadline(
    tmp_path: Path,
) -> None:
    phase = 0
    sync_payloads = [
        {
            "status": "restart_required",
            "lease_id": "s1",
            "lease_epoch": 1,
            "reason": "cutoff_reached",
            "deadline_at": 1300.0,
        },
        {
            "status": "restart_required",
            "lease_id": "s1",
            "lease_epoch": 1,
            "reason": "cutoff_reached",
            "deadline_at": 1060.0,
        },
        {
            "status": "restart_required",
            "lease_id": "s1",
            "lease_epoch": 1,
            "reason": "cutoff_reached",
            "deadline_at": None,
        },
    ]

    def _handle_sync(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {"results": [sync_payloads[phase]]}

    stub = start_sync_stub(_handle_sync, emit_connected=False)
    try:
        cfg = hook_cfg(tmp_path, stub.base_url)
        out = io.StringIO()
        runner = WatchRunner(cfg, out_stream=out, renew_interval_s=0)
        runner.handle_command(
            {
                "cmd": "track",
                "lease_id": "s1",
                "lease_epoch": 1,
                "provider": "claude",
                "host_config_dir": str(tmp_path / "c1"),
                "lease_token": "tok-1",
            }
        )
        assert len(parse_ndjson(out)) == 1
        assert parse_ndjson(out)[0]["deadline_at"] == 1300.0

        # Simulate SSE reconnect after grace was shortened while disconnected.
        phase = 1
        runner._dispatch_sse_event("connected", {})
        events = parse_ndjson(out)
        assert len(events) == 2
        assert events[1]["deadline_at"] == 1060.0

        # Stale looser deadline is suppressed.
        runner._emit_restart_from_dict(sync_payloads[0])
        assert len(parse_ndjson(out)) == 2

        # Reconnect after immediate revocation emits deadline_at=None.
        phase = 2
        runner._dispatch_sse_event("connected", {})
        events = parse_ndjson(out)
        assert len(events) == 3
        assert events[2]["deadline_at"] is None

        # Once immediate revocation was emitted, later reconnects do not re-sync it.
        calls_before = len(stub.calls)
        runner._dispatch_sse_event("connected", {})
        assert len(stub.calls) == calls_before
    finally:
        stub.close()


def test_interleaved_same_deadline_dedup() -> None:
    """Interleaved same-deadline reasons dedup and clear grace once immediate."""
    emitted: dict[str, RestartMarker] = {}
    assert next_restart_notice(emitted, "s1", 1, "cutoff_reached", None) is not None
    assert next_restart_notice(emitted, "s1", 1, "needs_login", None) is not None
    assert next_restart_notice(emitted, "s1", 1, "cutoff_reached", None) is None
    assert next_restart_notice(emitted, "s1", 1, "needs_login", None) is None

    markers: dict[str, RestartMarker] = {}
    assert next_restart_notice(markers, "s3", 1, "quota", 1600.0) is not None
    assert has_pending_grace(markers, "s3", 1)
    assert next_restart_notice(markers, "s3", 1, "quota", 1500.0) is not None
    assert next_restart_notice(markers, "s3", 1, "quota", 1500.0) is None
    assert has_pending_grace(markers, "s3", 1)
    assert next_restart_notice(markers, "s3", 1, "quota", None) is not None
    assert not has_pending_grace(markers, "s3", 1)
    assert next_restart_notice(markers, "s3", 1, "quota", 1400.0) is None
    assert not has_pending_grace(markers, "s3", 1)
