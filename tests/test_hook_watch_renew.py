"""Regression tests for WatchRunner renewal scheduling and terminal sync states."""

from __future__ import annotations

import fcntl
import io
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    RenewLoopProbe,
    hook_cfg,
    live_hook_daemon,
    parse_ndjson,
    start_sync_stub,
    watch_sse_connected,
)
from test_daemon_server import _FakeClock

from cliproxycli.hook import WatchRunner, prepare
from cliproxycli.hook import watch as hook_watch
from cliproxycli.hook.lease_store import (
    load_lease_record,
    save_lease_record,
)


class _SyncCase(NamedTuple):
    status_code: int
    payload: dict[str, Any]
    expected_reason: str
    expect_tracked: bool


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


@pytest.mark.parametrize(
    "case",
    [
        _SyncCase(
            200,
            {
                "results": [
                    {
                        "status": "restart_required",
                        "lease_id": "s1",
                        "lease_epoch": 1,
                        "reason": "cutoff_reached",
                        "deadline_at": None,
                    }
                ]
            },
            "cutoff_reached",
            True,
        ),
        _SyncCase(
            200,
            {
                "results": [
                    {
                        "status": "restart_required",
                        "lease_id": "s1",
                        "lease_epoch": 1,
                        "reason": "client_revoked",
                        "deadline_at": None,
                    }
                ]
            },
            "client_revoked",
            False,
        ),
        _SyncCase(
            401,
            {"error": "unauthorized"},
            "client_revoked",
            False,
        ),
        _SyncCase(
            200,
            {
                "results": [
                    {
                        "status": "invalid",
                        "lease_id": None,
                        "lease_epoch": None,
                        "error": "invalid lease_token signature",
                    }
                ]
            },
            "lease_invalid",
            False,
        ),
    ],
)
def test_watch_renew_no_busyloop_on_terminal_or_restart_responses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: _SyncCase
) -> None:
    stub = start_sync_stub(
        lambda _body: (case.status_code, case.payload),
        sse_status=401 if case.status_code == 401 else 200,
    )
    try:
        cfg = hook_cfg(tmp_path, stub.base_url)
        out = io.StringIO()
        runner = WatchRunner(
            cfg,
            out_stream=out,
            initial_backoff_s=0.05,
            renew_interval_s=0.2,
        )
        probe = RenewLoopProbe(runner)
        connected = watch_sse_connected(monkeypatch, runner)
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
        runner.start()
        try:
            if case.status_code == 401:
                assert stub.wait_sse_hits(2)
            else:
                assert connected.wait(timeout=15.0)
            assert probe.cycle(2)
            events = parse_ndjson(out)
            assert len(events) == 1
            assert events[0]["event"] == "restart_required"
            assert events[0]["lease_id"] == "s1"
            assert events[0]["lease_epoch"] == 1
            assert events[0]["reason"] == case.expected_reason
            assert len(stub.calls) == 1
            assert ("s1" in runner._tracked) is case.expect_tracked
            if case.expect_tracked:
                assert runner._tracked["s1"].next_renew_at is None
        finally:
            runner.stop()
    finally:
        stub.close()


def test_watch_renew_no_busyloop_with_missing_token_and_unhandled_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clock = _FakeClock(time.time())
    stub = start_sync_stub(
        lambda _body: (200, {"results": []}),
        emit_connected=False,
    )
    try:
        with monkeypatch.context() as mp:
            mp.setattr(time, "time", clock)
            mp.setattr(hook_watch, "_monotonic", clock)
            cfg = hook_cfg(tmp_path, stub.base_url)
            out = io.StringIO()
            runner = WatchRunner(
                cfg,
                out_stream=out,
                initial_backoff_s=0.05,
                renew_interval_s=0.25,
            )
            probe = RenewLoopProbe(runner)
            runner.handle_command(
                {
                    "cmd": "track",
                    "lease_id": "with-tok",
                    "lease_epoch": 1,
                    "provider": "claude",
                    "host_config_dir": str(tmp_path / "c-tok"),
                    "lease_token": "tok-present",
                    "expires_at": clock() - 10.0,
                }
            )
            runner.handle_command(
                {
                    "cmd": "track",
                    "lease_id": "no-tok",
                    "lease_epoch": 1,
                    "provider": "claude",
                    "host_config_dir": str(tmp_path / "c-notok"),
                    "expires_at": clock() - 10.0,
                }
            )
            runner.start()
            try:
                assert stub.wait_sse_hits(1)
                assert len(stub.calls) == 1
                assert probe.cycle(1)
                assert len(stub.calls) == 1

                for expected_calls in (2, 3):
                    clock.t += 0.3
                    runner._renew_wake.set()
                    assert stub.wait_sync_calls(expected_calls)
                    assert probe.cycle(2)
                    assert len(stub.calls) == expected_calls

                assert min(probe.waits) >= 0.2
                assert "no-tok" not in runner._tracked
                assert out.getvalue() == ""
            finally:
                runner.stop()
    finally:
        stub.close()


def test_watch_live_daemon_restart_required_no_busyloop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clock = _FakeClock(time.time())
    spec = HookDaemonSpec(
        lease_ttl_s=2.0,
        switch_grace_s=300.0,
        use_fake_clock=False,
        clock=clock,
        refresh=("cl-1",),
    )
    with live_hook_daemon(tmp_path, _claude_accounts(tmp_path), spec) as (
        _,
        eng,
        daemon,
    ):
        sync_calls = 0
        connected = threading.Event()
        orig_sync = eng.sync

        def _counting_sync(*args: Any, **kwargs: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            res = orig_sync(*args, **kwargs)
            if daemon.hub.stream_count() >= 1:
                connected.set()
            return res

        monkeypatch.setattr(eng, "sync", _counting_sync)
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        prep = prepare(
            hcfg,
            {"v": 1, "session_id": "live-rr", "provider": "claude", "lane": "long"},
        )
        out = io.StringIO()
        runner = WatchRunner(
            hcfg, out_stream=out, initial_backoff_s=0.05, renew_interval_s=0.2
        )
        probe = RenewLoopProbe(runner)
        try:
            runner.handle_command(
                {
                    "cmd": "track",
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                    "provider": "claude",
                    "host_config_dir": prep["host_config_dir"],
                }
            )
            runner.handle_command(
                {
                    "cmd": "report",
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                }
            )
            assert len(eng.active_leases()) == 1
            assert prep["lease_id"] in runner._tracked
            assert runner._tracked[prep["lease_id"]].next_renew_at is None
            calls_after_report = sync_calls
            runner.start()
            assert connected.wait(timeout=15.0)
            clock.t += 2.5
            assert probe.cycle(2)
            events = parse_ndjson(out)
            assert len(events) == 1
            assert events[0]["event"] == "restart_required"
            assert events[0]["reason"] == "cutoff_reached"
            assert calls_after_report == 1
            assert sync_calls == 2
            assert eng.active_leases() == []
            assert prep["lease_id"] in runner._tracked
        finally:
            runner.stop()


def test_watch_live_daemon_invalid_token_no_busyloop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = HookDaemonSpec(
        lease_ttl_s=1.0,
        switch_grace_s=300.0,
        use_fake_clock=False,
        refresh=("cl-1",),
    )
    with live_hook_daemon(tmp_path, _claude_accounts(tmp_path), spec) as (
        _,
        eng,
        daemon,
    ):
        sync_calls = 0
        orig_sync = eng.sync

        def _counting_sync(*args: Any, **kwargs: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            return orig_sync(*args, **kwargs)

        monkeypatch.setattr(eng, "sync", _counting_sync)
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        prep = prepare(
            hcfg,
            {"v": 1, "session_id": "live-inv", "provider": "claude", "lane": "long"},
        )
        rec = load_lease_record(hcfg.containers_root, prep["lease_id"])
        assert rec is not None
        rec["lease_token"] = "v1.invalid.tampered-signature"
        save_lease_record(hcfg.containers_root, prep["lease_id"], rec)
        out = io.StringIO()
        runner = WatchRunner(
            hcfg, out_stream=out, initial_backoff_s=0.05, renew_interval_s=0.3
        )
        probe = RenewLoopProbe(runner)
        connected = watch_sse_connected(monkeypatch, runner)
        runner.handle_command(
            {
                "cmd": "track",
                "lease_id": prep["lease_id"],
                "lease_epoch": prep["lease_epoch"],
                "provider": "claude",
                "host_config_dir": prep["host_config_dir"],
            }
        )
        runner.start()
        try:
            assert connected.wait(timeout=15.0)
            assert probe.cycle(2)
            events = parse_ndjson(out)
            assert len(events) == 1
            assert events[0]["event"] == "restart_required"
            assert events[0]["lease_id"] == prep["lease_id"]
            assert events[0]["lease_epoch"] == prep["lease_epoch"]
            assert events[0]["reason"] == "lease_invalid"
            assert sync_calls == 1
        finally:
            runner.stop()


def test_lease_expiry_helpers_contain_lock_oserror_in_watch(tmp_path: Path) -> None:
    croot = tmp_path / "home" / ".agent-containers"
    now = time.time()
    save_lease_record(
        str(croot),
        "s-lock",
        {
            "lease_id": "s-lock",
            "lease_epoch": 1,
            "lease_token": "tok-1",
            "host_config_dir": str(croot / "s-lock/claude"),
            "provider": "claude",
            "container_dir": str(croot / "s-lock"),
            "expires_at": now + 60.0,
            "local_expires_at": now + 60.0,
        },
    )
    stub = start_sync_stub(
        lambda _body: (
            200,
            {
                "results": [
                    {
                        "status": "ok",
                        "lease_id": "s-lock",
                        "lease_epoch": 1,
                        "expires_at": time.time() + 60.0,
                    }
                ]
            },
        ),
        emit_connected=False,
    )
    try:
        cfg = hook_cfg(tmp_path, stub.base_url)
        cfg_dir = Path(cfg.containers_root) / "s-lock" / "claude"
        cfg_dir.mkdir(parents=True)
        out = io.StringIO()
        runner = WatchRunner(cfg, out_stream=out, renew_interval_s=0)
        with patch.object(fcntl, "flock", side_effect=OSError("lock error")):
            runner.handle_command(
                {
                    "cmd": "track",
                    "lease_id": "s-lock",
                    "lease_epoch": 1,
                    "provider": "claude",
                    "host_config_dir": str(cfg_dir),
                    "lease_token": "tok-1",
                }
            )
            assert "s-lock" in runner._tracked
            assert runner._tracked["s-lock"].next_renew_at is not None
    finally:
        stub.close()
