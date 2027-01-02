"""Regression tests for `refresh_due_locked` horizon pruning and caller bounds."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import SIGN_KEY, FakeClock, _cfg, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.loop import PoolLoop
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_ops import refresh_due_credentials
from cliproxycli.daemon.pool_state import next_wake_time, refresh_due_locked
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import AcquireRequest
from cliproxycli.programs import ProgramError


def _record_asks(engine: PoolEngine, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    counts: Counter[str] = Counter()
    orig = engine.snapshots.program.ask

    def _wrapped(line: str) -> str:
        counts[line.partition("\t")[0]] += 1
        return orig(line)

    monkeypatch.setattr(engine.snapshots.program, "ask", _wrapped)
    return counts


def _multi_provider_cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    raw = _cfg(
        tmp_path,
        poll_interval_s=500.0,
        usage_ttl_s=500.0,
        lease_ttl_s=3600.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
        history={"enabled": False},
        accounts=[
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")},
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx1")},
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag1")},
        ],
    )
    raw.update(extra)
    return raw


def test_fresh_proxy_leases_skip_helper_ipcs_and_respect_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_multi_provider_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        fakes = _install_fakes(engine, clock)
        for fake in fakes.values():
            fake.expires_in_s = 7200.0
        engine.tick()

        for lid, prov in (("p-cl", "claude"), ("p-cx", "codex"), ("p-ag", "agy")):
            assert engine.acquire("px", lid, AcquireRequest(prov, "long", "px")).ok

        counts = _record_asks(engine, monkeypatch)
        refresh_due_credentials(engine, clock())
        assert counts == Counter()
        assert all(fake.issue_calls == 1 for fake in fakes.values())

        wake = next_wake_time(engine, clock(), None)
        assert wake == clock() + 500.0
        assert counts == Counter({"poll_due": 3})

        # Exact tie due == earliest in next_wake_time skips helper IPCs.
        counts.clear()
        with engine.lock:
            tok = engine.token_cache["cl-1"]
            engine.token_cache["cl-1"] = replace(
                tok, expires_at=clock() + 500.0 + 600.0
            )
        assert next_wake_time(engine, clock(), None) == clock() + 500.0
        assert counts == Counter({"poll_due": 3})

        # Exact tie due == now in refresh_due_credentials runs full check & refreshes.
        counts.clear()
        with engine.lock:
            tok = engine.token_cache["cl-1"]
            engine.token_cache["cl-1"] = replace(tok, expires_at=clock() + 600.0)
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == 2
        assert counts["show"] >= 1
        assert counts["login_due"] >= 1


def test_login_due_backoff_preserved_when_due_at_or_before_now(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_multi_provider_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["cl-1"].expires_in_s = 100.0
        engine.tick()
        assert engine.acquire("px", "p1", AcquireRequest("claude", "long", "px")).ok
        calls_after_acq = fakes["cl-1"].issue_calls

        # Token stays near-expiry -> refresh runs once and backs off by 30s.
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == calls_after_acq + 1
        with engine.lock:
            expected_backoff = engine.snapshots.login_due("cl-1")
        assert expected_backoff == clock() + 30.0

        # login_due is strictly between now and earliest (now + 500.0).
        assert next_wake_time(engine, clock(), None) == expected_backoff

        clock.advance(10.0)
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == calls_after_acq + 1
        assert next_wake_time(engine, clock(), None) == expected_backoff

        clock.advance(20.0)
        fakes["cl-1"].expires_in_s = 7200.0
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == calls_after_acq + 2
        assert next_wake_time(engine, clock(), None) > expected_backoff


def test_missing_proxy_token_retries_and_schedules_backoff_wake(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_multi_provider_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        fakes = _install_fakes(engine, clock)
        engine.tick()
        assert engine.acquire("px", "p1", AcquireRequest("codex", "long", "px")).ok

        with engine.lock:
            engine.token_cache.clear()

        fakes["cx-1"].fail_issue = True
        calls_before = fakes["cx-1"].issue_calls
        refresh_due_credentials(engine, clock())
        assert fakes["cx-1"].issue_calls == calls_before + 1
        assert "cx-1" not in engine.token_cache
        assert next_wake_time(engine, clock(), None) == clock() + 30.0

        clock.advance(30.0)
        fakes["cx-1"].fail_issue = False
        refresh_due_credentials(engine, clock())
        assert fakes["cx-1"].issue_calls == calls_before + 2
        assert "cx-1" in engine.token_cache


def test_agy_proxy_lease_caps_refresh_margin_at_600s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(
        _multi_provider_cfg(
            tmp_path,
            poll_interval_s=500.0,
            usage_ttl_s=1000.0,
            refresh_margin_s=3600.0,
        )
    )
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        fakes = _install_fakes(engine, clock)
        # 1200s > AGY_REFRESH_MARGIN_S (600s) + poll_interval_s (500s) -> fresh.
        fakes["ag-1"].expires_in_s = 1200.0
        engine.tick()
        assert engine.acquire("px", "p-ag", AcquireRequest("agy", "long", "px")).ok

        counts = _record_asks(engine, monkeypatch)
        refresh_due_credentials(engine, clock())
        assert counts == Counter()
        assert next_wake_time(engine, clock(), None) == clock() + 500.0
        assert counts == Counter({"poll_due": 3})

        # Remaining (750s) is < refresh_margin_s (3600s) but > agy margin (600s).
        clock.advance(450.0)
        counts.clear()
        refresh_due_credentials(engine, clock())
        assert counts == Counter()
        assert fakes["ag-1"].issue_calls == 1
        assert next_wake_time(engine, clock(), None) == clock() + 150.0

        # Advance to exact AGY refresh boundary -> refreshes.
        clock.advance(150.0)
        fakes["ag-1"].expires_in_s = 3600.0
        refresh_due_credentials(engine, clock())
        assert fakes["ag-1"].issue_calls == 2


def test_disabled_account_proxy_grace_refreshes_when_due_and_skips_when_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _multi_provider_cfg(
        tmp_path,
        switch_grace_s=300.0,
        accounts=[{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")}],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["cl-1"].expires_in_s = 7200.0
        engine.tick()
        assert engine.acquire("px", "p1", AcquireRequest("claude", "long", "px")).ok

        disabled_raw = dict(raw)
        disabled_raw["accounts"] = [
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "cl1"),
                "disabled": True,
            }
        ]
        engine.reload(parse_config(disabled_raw))
        grace_end = clock() + 300.0

        # Fresh token during disabled-account grace skips helper IPCs.
        counts = _record_asks(engine, monkeypatch)
        refresh_due_credentials(engine, clock())
        assert counts == Counter()
        assert next_wake_time(engine, clock(), None) == grace_end
        assert counts == Counter()

        # Expiring token during disabled-account grace still refreshes.
        with engine.lock:
            tok = engine.token_cache["cl-1"]
            engine.token_cache["cl-1"] = replace(tok, expires_at=clock() + 100.0)
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == 2


def test_mixed_eligibility_leases_sharing_one_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _multi_provider_cfg(
        tmp_path,
        lease_ttl_s=60.0,
        accounts=[{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")}],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["cl-1"].expires_in_s = 7200.0
        engine.tick()

        # First lease expires in lease_core (ineligible); second stays live and due.
        acq_exp = engine.acquire(
            "px", "p-expired", AcquireRequest("claude", "long", "px")
        )
        assert acq_exp.ok and acq_exp.lease is not None
        clock.advance(30.0)
        acq_live = engine.acquire(
            "px", "p-live", AcquireRequest("claude", "long", "px")
        )
        assert acq_live.ok and acq_live.lease is not None
        clock.advance(31.0)
        with engine.lock:
            tok = engine.token_cache["cl-1"]
            engine.token_cache["cl-1"] = replace(tok, expires_at=clock() + 100.0)
            held_exp = engine.held[("px", "p-expired")]
            held_live = engine.held[("px", "p-live")]
            assert (
                refresh_due_locked(engine, held_exp, clock(), horizon=clock()) is None
            )
            assert (
                refresh_due_locked(engine, held_live, clock(), horizon=clock())
                is not None
            )
        counts = _record_asks(engine, monkeypatch)
        calls_before = fakes["cl-1"].issue_calls
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == calls_before + 1
        assert counts["login_due"] == 1
        engine.release("px", "p-live", acq_live.lease.lease_epoch)


def test_due_proxy_leases_sharing_one_account_deduplicate_after_first_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _multi_provider_cfg(
        tmp_path,
        accounts=[{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")}],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["cl-1"].expires_in_s = 7200.0
        engine.tick()
        assert engine.acquire("px", "p1", AcquireRequest("claude", "long", "px")).ok
        assert engine.acquire("px", "p2", AcquireRequest("claude", "long", "px")).ok
        with engine.lock:
            tok = engine.token_cache["cl-1"]
            engine.token_cache["cl-1"] = replace(tok, expires_at=clock() + 100.0)
        counts = _record_asks(engine, monkeypatch)
        calls_before = fakes["cl-1"].issue_calls
        refresh_due_credentials(engine, clock())
        assert fakes["cl-1"].issue_calls == calls_before + 1
        assert counts["lease_serve"] == 1
        assert counts["login_due"] == 1


def test_dead_helper_raises_program_error_when_leases_skipped(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    raw = _multi_provider_cfg(
        tmp_path,
        switch_grace_s=300.0,
        accounts=[
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")},
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx1")},
        ],
    )
    engine = PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        fakes = _install_fakes(engine, clock)
        for fake in fakes.values():
            fake.expires_in_s = 7200.0
        engine.tick()
        assert engine.acquire("px", "p-cl", AcquireRequest("claude", "long", "px")).ok
        assert engine.acquire("dr", "d-cx", AcquireRequest("codex", "long", "dr")).ok

        # Disable all accounts so next_wake_time makes no poll_due IPCs.
        disabled_raw = dict(raw)
        disabled_raw["accounts"] = [
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "cl1"),
                "disabled": True,
            },
            {
                "id": "cx-1",
                "provider": "codex",
                "home": str(tmp_path / "cx1"),
                "disabled": True,
            },
        ]
        engine.reload(parse_config(disabled_raw))

        proc = engine.snapshots.program._proc
        proc.kill()
        proc.wait(timeout=5.0)

        with engine.lock:
            held_px = engine.held[("px", "p-cl")]
            held_cx = engine.held[("dr", "d-cx")]
            with pytest.raises(ProgramError, match="has ended"):
                refresh_due_locked(engine, held_px, clock(), horizon=clock())
            with pytest.raises(ProgramError, match="has ended"):
                refresh_due_locked(engine, held_cx, clock(), horizon=clock())

        with pytest.raises(ProgramError, match="has ended"):
            refresh_due_credentials(engine, clock())
        with pytest.raises(ProgramError, match="has ended"):
            next_wake_time(engine, clock(), None)
    finally:
        with suppress(ProgramError):
            engine.close()


def test_next_wake_time_deduplicates_same_account_refresh_checks_in_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _multi_provider_cfg(
        tmp_path,
        accounts=[{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl1")}],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["cl-1"].expires_in_s = 100.0
        engine.tick()
        for idx in range(4):
            assert engine.acquire(
                "px", f"p-{idx}", AcquireRequest("claude", "long", "px")
            ).ok
        refresh_due_credentials(engine, clock())

        counts = _record_asks(engine, monkeypatch)
        wake = next_wake_time(engine, clock(), None)
        assert wake == clock() + 30.0
        assert counts["lease_serve"] == 1
        assert counts["login_due"] == 1
        assert counts["show"] == 1


def test_pool_loop_idle_cycle_skips_throwaway_tickets_and_duplicate_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    accounts = [
        {"id": f"cl-{i}", "provider": "claude", "home": str(tmp_path / f"cl-{i}")}
        for i in range(5)
    ]
    cfg = parse_config(_multi_provider_cfg(tmp_path, probe_s=1800.0, accounts=accounts))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        _install_fakes(engine, clock)
        loop = PoolLoop(engine)
        loop.tick()
        assert loop._scheduler is not None
        for i in range(5):
            loop._scheduler.started_at[f"cl-{i}"] = clock()
        if loop._scheduler.thread is not None:
            loop._scheduler.thread.join(timeout=2.0)
        loop._scheduler.done.clear()

        counts = _record_asks(engine, monkeypatch)
        probe_due = loop._tick()
        wake = next_wake_time(engine, clock(), probe_due)
        assert probe_due == clock() + 1800.0
        assert wake == clock() + 500.0
        assert counts["ticket"] == 0
        assert counts["show"] == 5
        assert counts["lease_wakes"] == 1
