"""Forced switch evaluation and lease lifecycle boundaries."""

from __future__ import annotations

from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from test_daemon_events import _read_events
from test_daemon_events_switch_dedup import _forced_switches
from test_daemon_pool import (
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _cfg,
    _install_fakes,
)

from cliproxycli._validate import DAY_S
from cliproxycli.config import parse_config
from cliproxycli.daemon import pool_switches
from cliproxycli.daemon.events import build_selection_attempt
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest
from cliproxycli.policy import select_account
from cliproxycli.programs import ProgramError


def _forbid_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("snapshot_locked should not run when no leases are held")

    monkeypatch.setattr(pool_switches, "snapshot_locked", _fail)


def test_acquire_reads_only_requested_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(tmp_path)
    raw["accounts"].append(
        {"id": "cx-2", "provider": "codex", "home": str(tmp_path / "h3")}
    )
    cfg = parse_config(raw)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        _install_fakes(engine, clock)
        engine.tick()
        show = Mock(wraps=engine.snapshots.for_use)
        monkeypatch.setattr(engine.snapshots, "for_use", show)
        acquired = engine.acquire("dr", "s1", AcquireRequest("codex", "long", "dr"))
        assert acquired.lease is not None
        assert {read.args[0] for read in show.call_args_list} == {"cx-1", "cx-2"}
        full = engine.snapshot()
        assert set(full.snapshots) == {"cl-1", "cx-1", "cx-2"}
        with engine.lock:
            view = pool_switches.snapshot_locked(engine, clock(), provider="claude")
        assert view.accounts == full.accounts
        assert set(view.snapshots) == {"cl-1"}
        assert view.active_leases_by_account == full.active_leases_by_account
        assert view.active_leases_by_client == full.active_leases_by_client
        assert view.active_load == full.active_load


def test_provider_fallback_and_client_cap_match_full_snapshot_events(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    raw = _cfg(tmp_path)
    raw["clients"][1]["max_concurrent_leases"] = 1
    cfg = parse_config(raw)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        _install_fakes(engine, clock)
        engine.tick()
        engine.snapshots.cool_down("cl-1", engine.snapshots.ticket(), clock() + 1)
        primary = AcquireRequest("claude", "long", "dr", current_account_id="cl-1")
        alternate = AcquireRequest("codex", "long", "dr")
        full = engine.snapshot()
        expected = [
            build_selection_attempt(req, full, select_account(req, full))
            for req in (primary, alternate)
        ]
        routed = engine.acquire(
            "dr", "s1", replace(primary, alternate_providers=("codex",))
        )
        assert routed.lease is not None and routed.lease.account_id == "cx-1"
        assert _read_events(Path(cfg.state_dir))[-1]["attempts"] == expected

        clock.advance(2)
        full = engine.snapshot()
        denied = engine.acquire("dr", "s2", primary)
        assert not denied.ok and denied.no_account_reason == "concurrency_limited"
        assert _read_events(Path(cfg.state_dir))[-1]["attempts"] == [
            build_selection_attempt(primary, full, select_account(primary, full))
        ]


def test_switches_only_read_idle_accounts_when_seeking_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    accounts = [
        {"id": f"cx-{i}", "provider": "codex", "home": str(tmp_path / f"h{i}")}
        for i in range(3)
    ]
    cfg = parse_config(_cfg(tmp_path, accounts=accounts))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters = _install_fakes(engine, clock)
        engine.tick()
        acquired = engine.acquire("dr", "s1", AcquireRequest("codex", "long", "dr"))
        assert acquired.lease is not None and acquired.lease_token is not None
        aid = acquired.lease.account_id
        show = Mock(wraps=engine.snapshots._show)
        monkeypatch.setattr(engine.snapshots, "_show", show)

        with engine.lock:
            view = pool_switches.snapshot_locked(engine, clock(), lazy=True)
            assert list(view.snapshots) == list(adapters)
            assert len(view.snapshots) == len(adapters)
            assert all(key in view.snapshots for key in adapters)
            show.assert_not_called()
            assert pool_switches.collect_forced_locked(engine, clock(), []) == ()
        show.assert_called_once_with("show", aid)
        show.reset_mock()
        assert engine.sync("dr", [SyncItem(acquired.lease_token)])[0].status == "ok"
        assert {read.args[1] for read in show.call_args_list} == {aid}

        adapters[aid].used_5h = 1.0
        show.reset_mock()
        with engine.lock:
            engine.snapshots[aid] = adapters[aid].read_usage()
            switches = pool_switches.collect_forced_locked(engine, clock(), [])
        assert [sw.reason for sw in switches] == ["cutoff_reached"]
        assert sorted(read.args[1] for read in show.call_args_list) == sorted(adapters)


def test_last_release_skips_snapshot_and_preserves_wakes_and_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        waker = RecordingWaker(engine)
        engine.set_tunnel_waker(waker)
        engine.tick()

        acquired = engine.acquire("px", "s1", AcquireRequest("codex", "long", "px"))
        assert acquired.ok and acquired.lease is not None
        epoch = acquired.lease.lease_epoch

        _forbid_snapshot(monkeypatch)
        result = engine.release("px", "s1", epoch)

        assert result.status == "released"
        assert result.account_id == acquired.lease.account_id
        assert result.current_epoch == epoch
        assert result.forced_switches == ()
        assert not engine.held
        assert waker.closed == [("px", "s1", epoch)]
        assert engine.lease_core.pending_wakes() == []
        saved, last = engine.lease_table.load(engine.now())
        assert last == epoch
        assert saved[("px", "s1")].held is None
        assert saved[("px", "s1")].ended_at == clock()


def test_release_with_remaining_lease_still_evaluates_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        accounts=[
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "h1")},
            {"id": "cx-2", "provider": "codex", "home": str(tmp_path / "h2")},
        ],
    )
    cfg = parse_config(raw)
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        engine.tick()

        first = engine.acquire("dr", "s1", AcquireRequest("codex", "long", "dr"))
        second = engine.acquire("dr", "s2", AcquireRequest("codex", "long", "dr"))
        assert first.ok and first.lease is not None
        assert second.ok and second.lease is not None

        calls = 0
        orig_snapshot = pool_switches.snapshot_locked

        def _counting_snapshot(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return orig_snapshot(*args, **kwargs)

        monkeypatch.setattr(pool_switches, "snapshot_locked", _counting_snapshot)
        result = engine.release("dr", "s1", first.lease.lease_epoch)

        assert result.status == "released"
        assert calls == 1
        assert list(engine.held) == [("dr", "s2")]


def test_expired_last_lease_skips_snapshot_wakes_tunnel_and_forgets_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path, lease_ttl_s=30.0))
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        waker = RecordingWaker(engine)
        engine.set_tunnel_waker(waker)
        engine.tick()

        acquired = engine.acquire("px", "s1", AcquireRequest("codex", "long", "px"))
        assert acquired.ok and acquired.lease is not None
        epoch = acquired.lease.lease_epoch

        _forbid_snapshot(monkeypatch)
        clock.advance(31.0)
        pool_switches.prune_and_check_switches(engine)

        assert not engine.held
        assert waker.closed == [("px", "s1", epoch)]
        assert engine.lease_core.pending_wakes() == []
        saved, _ = engine.lease_table.load(engine.now())
        assert saved[("px", "s1")].held is None
        assert saved[("px", "s1")].ended_at == clock()

        clock.advance(DAY_S + 1.0)
        pool_switches.prune_and_check_switches(engine)

        assert ("px", "s1") not in engine.lease_core.records
        assert ("px", "s1") not in engine.lease_core.ended
        saved_after, _ = engine.lease_table.load(engine.now())
        assert ("px", "s1") not in saved_after


def test_reload_without_leases_skips_snapshot_and_completes_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(tmp_path)
    cfg = parse_config(raw)
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        seen_reloads: list[tuple[int, int]] = []
        engine.subscribe_config(
            lambda old, new: seen_reloads.append((len(old.accounts), len(new.accounts)))
        )

        next_raw = dict(raw)
        next_raw["accounts"] = [
            *raw["accounts"],
            {"id": "cx-2", "provider": "codex", "home": str(tmp_path / "h3")},
        ]
        next_cfg = parse_config(next_raw)

        _forbid_snapshot(monkeypatch)
        result = engine.reload(next_cfg)

        assert result.added == ("cx-2",)
        assert result.removed == ()
        assert result.forced_switches == ()
        assert seen_reloads == [(2, 3)]
        assert "cx-2" in engine.accounts
        assert "cx-2" in engine.snapshots


def test_empty_held_detects_dead_account_state_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    engine = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    try:
        _install_fakes(engine, clock)
        assert not engine.held

        proc = engine.snapshots.program._proc
        proc.kill()
        proc.wait(timeout=5.0)

        with engine.lock, pytest.raises(ProgramError, match="has ended"):
            pool_switches.snapshot_locked(engine, clock(), lazy=True)
        with engine.lock, pytest.raises(ProgramError, match="has ended"):
            pool_switches.snapshot_locked(
                engine, clock(), provider="agy", include_cooldowns=True
            )
        _forbid_snapshot(monkeypatch)
        with engine.lock, pytest.raises(ProgramError, match="has ended"):
            pool_switches.collect_forced_locked(engine, clock(), [])
    finally:
        with suppress(ProgramError):
            engine.close()


def test_pending_tunnel_wake_and_log_flush_run_when_no_leases_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        waker = RecordingWaker(engine)

        class _FlakyWaker:
            def __init__(self) -> None:
                self.fail = True

            def wake_lease(
                self, client_name: str, lease_id: str, lease_epoch: int
            ) -> int:
                if self.fail:
                    raise RuntimeError("transient wake failure")
                return waker.wake_lease(client_name, lease_id, lease_epoch)

        flaky = _FlakyWaker()
        engine.set_tunnel_waker(flaky)
        engine.tick()

        acquired = engine.acquire("px", "s1", AcquireRequest("codex", "long", "px"))
        assert acquired.ok and acquired.lease is not None
        epoch = acquired.lease.lease_epoch

        with pytest.raises(RuntimeError, match="transient wake failure"):
            engine.revoke_lease("px", "s1")

        assert not engine.held
        assert len(engine.lease_core.pending_wakes()) == 1
        assert engine.lease_core.pending_logs
        assert _forced_switches(tmp_path / "state", "s1") == []

        flaky.fail = False
        _forbid_snapshot(monkeypatch)
        pool_switches.prune_and_check_switches(engine)

        assert waker.closed == [("px", "s1", epoch)]
        assert engine.lease_core.pending_wakes() == []
        assert engine.lease_core.pending_logs == {}
        assert engine.lease_core.dirty == set()
        logged = _forced_switches(tmp_path / "state", "s1")
        assert len(logged) == 1
        assert logged[0]["reason"] == "client_revoked"
        saved, last = engine.lease_table.load(engine.now())
        assert last == epoch
        assert saved[("px", "s1")].held is None
