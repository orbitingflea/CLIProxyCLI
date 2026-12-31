"""Regression tests for proven leases, tunnel wakes, switch grace, and log emission."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_daemon_events_switch_dedup import _forced_switches
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon.events import EVENT_LOG_FILE, EventLogger
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_switches import wake_tunnels
from cliproxycli.daemon.types import LeaseReport, PoolEvent, PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest, ForcedSwitch


def _cfg(tmp_path: Path, **opts: Any) -> Config:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "switch_grace_s": opts.get("grace_s", 300.0),
        "clients": [
            {
                "name": "cli",
                "key": KEY_A,
                "role": "runner",
            }
        ],
        "accounts": [
            {
                "id": "a1",
                "provider": opts.get("provider", "claude"),
                "home": str(tmp_path / "h1"),
                "disabled": opts.get("disabled", False),
                "cutoff_5h": 0.90,
                "leave_when_used_up": opts.get("leave_when_used_up", True),
            },
        ],
    }
    return parse_config(raw)


def _engine(cfg: Config, clock: FakeClock) -> PoolEngine:
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    eng.tick()
    return eng


def test_wake_obligation_retries_on_waker_error_blocks_forget_and_is_aba_free(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = _engine(_cfg(tmp_path, grace_s=300.0), clock)
    calls: list[tuple[str, str, int]] = []
    should_fail = True

    class FlakyWaker:
        def wake_lease(self, client_name: str, lease_id: str, lease_epoch: int) -> int:
            calls.append((client_name, lease_id, lease_epoch))
            if should_fail:
                raise RuntimeError("transient wake failure")
            return 1

    eng.set_tunnel_waker(FlakyWaker())
    acq = eng.acquire("cli", "w1", AcquireRequest("claude", "long", "cli"))
    assert acq.ok and acq.lease is not None
    ep = acq.lease.lease_epoch

    with pytest.raises(RuntimeError, match="transient wake failure"):
        eng.revoke_lease("cli", "w1")

    with eng.lock:
        wakes = eng.lease_core.pending_wakes()
        assert len(wakes) == 1
        assert (wakes[0].client_name, wakes[0].lease_id, wakes[0].lease_epoch) == (
            "cli",
            "w1",
            ep,
        )
        old_ver = wakes[0].ver
        eng.lease_core.forget_ended(clock() + 25 * 3600)
        assert ("cli", "w1") in eng.lease_core.records
        assert not eng.lease_core.ack_wake(("cli", "w1"), ep, old_ver + 99)

    should_fail = False
    assert wake_tunnels(eng) == 1
    with eng.lock:
        assert eng.lease_core.pending_wakes() == []
        assert not eng.lease_core.ack_wake(("cli", "w1"), ep, old_ver)
    eng.close()


def test_forced_switch_survives_select_log_overflow_until_storage_recovers(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = _engine(_cfg(tmp_path, grace_s=0.0), clock)
    eng.event_log = EventLogger(tmp_path / "state", max_pending=2)
    events: list[PoolEvent] = []
    eng.subscribe(events.append)

    acq = eng.acquire("cli", "s1", AcquireRequest("claude", "long", "cli"))
    assert acq.ok and acq.lease is not None and acq.lease_token is not None
    ep = acq.lease.lease_epoch

    path = tmp_path / "state" / EVENT_LOG_FILE
    path.unlink(missing_ok=True)
    path.mkdir()

    eng.report(
        "cli",
        "s1",
        ep,
        LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 100.0),
    )
    assert len(eng.lease_core.pending_logs) == 1
    assert sum(isinstance(e, ForcedSwitch) for e in events) == 1

    for idx in range(5):
        eng.event_log.write({"event": "select", "idx": idx})
    eng.tick()
    assert eng.sync("cli", [SyncItem(acq.lease_token)])[0].status == "stale"
    assert len(eng.lease_core.pending_logs) == 1
    assert sum(isinstance(e, ForcedSwitch) for e in events) == 1

    path.rmdir()
    eng.tick()
    eng.tick()
    assert eng.lease_core.pending_logs == {}
    rows = _forced_switches(tmp_path / "state", "s1")
    assert len(rows) == 1
    assert rows[0]["reason"] == "rate_limited"
    eng.close()


def test_recycled_slot_starts_at_epoch_zero(tmp_path: Path) -> None:
    clock = FakeClock()
    eng = _engine(_cfg(tmp_path, provider="agy", grace_s=300.0), clock)
    acq = eng.acquire("cli", "neg", AcquireRequest("agy", "long", "cli"))
    assert acq.ok and acq.lease is not None and acq.lease_token is not None

    eng.release("cli", "neg", acq.lease.lease_epoch)
    clock.advance(25 * 3600)
    eng.tick()
    assert ("cli", "neg") not in eng.lease_core.records
    failed = eng.acquire(
        "cli",
        "reused",
        replace(
            AcquireRequest("agy", "long", "cli", request_seq=1),
            exclude_account_ids=frozenset({"a1"}),
        ),
    )
    assert not failed.ok
    assert eng.lease_core.records[("cli", "reused")].epoch == 0
    eng.close()
