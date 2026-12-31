"""Regression tests for elapsed reset_at handling in event log tau fields (#209)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import MappingProxyType

from test_daemon_events import _read_events
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.events import build_selection_attempt
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import (
    AccountSpec,
    AcquireRequest,
    PoolSnapshot,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.policy import select_account

_NOW = 1_700_000_000.0
_HOUR = 3600.0


def test_build_selection_attempt_logs_none_tau_for_elapsed_reset_at() -> None:
    spec = AccountSpec("cl-1", "claude")
    for delta in (-120.0, 0.0):
        snap = UsageSnapshot(
            "cl-1",
            "claude",
            "healthy",
            _NOW - 300.0,
            QuotaWindows(
                WindowUsage(0.4, _NOW + delta),
                WindowUsage(0.5, _NOW + delta),
            ),
            MappingProxyType(
                {"sonnet": QuotaWindows(None, WindowUsage(0.6, _NOW + delta))}
            ),
        )
        req = AcquireRequest("claude", "long", "runner-a", model="claude-sonnet-4-6")
        pool = PoolSnapshot(_NOW, (spec,), {"cl-1": snap})
        attempt = build_selection_attempt(req, pool, select_account(req, pool))
        logged = attempt["candidates"][0]
        assert logged["h5"] == 1.0
        assert logged["h7"] == 1.0
        assert logged["h7_total"] == 1.0
        assert logged["h7_sonnet"] == 1.0
        assert logged["tau5_h"] is None
        assert logged["tau7_h"] is None
        assert logged["tau7_sonnet_h"] is None


def test_build_selection_attempt_logs_future_and_unknown_reset_at() -> None:
    spec = AccountSpec("cl-1", "claude")
    snap = UsageSnapshot(
        "cl-1",
        "claude",
        "healthy",
        _NOW,
        QuotaWindows(
            WindowUsage(0.2, _NOW + 10.0),
            WindowUsage(0.3, _NOW + 2.5 * _HOUR),
        ),
        MappingProxyType({"sonnet": QuotaWindows(None, WindowUsage(0.4, None))}),
    )
    req = AcquireRequest("claude", "long", "runner-a")
    pool = PoolSnapshot(_NOW, (spec,), {"cl-1": snap})
    attempt = build_selection_attempt(req, pool, select_account(req, pool))
    logged = attempt["candidates"][0]
    assert logged["tau5_h"] == 0.0
    assert logged["tau7_h"] == 2.5
    assert logged["tau7_sonnet_h"] is None


def test_acquire_event_log_tau7_matches_r6_scheduling_for_elapsed_reset(
    tmp_path: Path,
) -> None:
    clock = FakeClock(_NOW)
    state_dir = tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "policy": {"alpha_long": 100.0},
            "clients": [{"name": "runner-a", "key": KEY_A, "role": "runner"}],
            "accounts": [
                {"id": "cl-elapsed", "provider": "claude"},
                {"id": "cl-24h", "provider": "claude"},
            ],
        }
    )
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        now = clock()
        snap_elapsed = UsageSnapshot(
            "cl-elapsed",
            "claude",
            "healthy",
            now - 120.0,
            QuotaWindows(
                WindowUsage(0.0, now + 4.0 * _HOUR),
                WindowUsage(0.5, now - 60.0),
            ),
        )
        snap_24h = UsageSnapshot(
            "cl-24h",
            "claude",
            "healthy",
            now,
            QuotaWindows(
                WindowUsage(0.0, now + 4.0 * _HOUR),
                WindowUsage(0.0, now + 24.0 * _HOUR),
            ),
        )
        with engine.lock:
            engine.snapshots["cl-elapsed"] = snap_elapsed
            engine.snapshots["cl-24h"] = snap_24h

        req = AcquireRequest("claude", "long", "runner-a")
        out = engine.acquire("runner-a", "lease-1", req, client_key=KEY_A)
        assert out.ok and out.lease is not None and out.lease.account_id == "cl-24h"

    ev = _read_events(state_dir)[-1]
    by_id = {c["id"]: c for c in ev["attempts"][0]["candidates"]}
    assert by_id["cl-elapsed"]["tau7_h"] is None
    assert by_id["cl-24h"]["tau7_h"] == 24.0
