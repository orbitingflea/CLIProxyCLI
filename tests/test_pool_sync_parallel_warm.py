"""Parallel cold proxy-token warming during batched `sync_leases`."""

from __future__ import annotations

import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import pool_sync
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest
from cliproxycli.programs import ProgramError
from cliproxycli.providers.base import IssuedCredential, LeaseContext, RefreshError
from cliproxycli.proxy.types import ProxyLeaseContext


def _multi_account_config(path: Path, count: int) -> Config:
    return parse_config(
        {
            "state_dir": str(path),
            "clients": [{"name": "runner", "key": KEY_A, "role": "runner"}],
            "accounts": [
                {"id": f"acct-{idx}", "provider": "claude"} for idx in range(count)
            ],
        }
    )


def _acquire_distinct_cold_leases(
    engine: PoolEngine, clock: FakeClock, count: int
) -> tuple[dict[str, Any], list[tuple[str, str, int, str]]]:
    adapters = _install_fakes(engine, clock)
    engine.tick()
    leases: list[tuple[str, str, int, str]] = []
    excluded: set[str] = set()
    for idx in range(count):
        req = AcquireRequest(
            "claude",
            "long",
            "runner",
            exclude_account_ids=frozenset(excluded),
        )
        res = engine.acquire("runner", f"lease-{idx}", req, client_key=KEY_A)
        assert res.ok and res.lease is not None and res.lease_token is not None
        excluded.add(res.lease.account_id)
        leases.append(
            (
                res.lease.account_id,
                res.lease.lease_id,
                res.lease.lease_epoch,
                res.lease_token,
            )
        )
    with engine.lock:
        for aid, _, _, _ in leases:
            engine.token_cache.pop(aid, None)
    return adapters, leases


def test_sync_warms_cold_accounts_concurrently_and_publishes_fast_accounts_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _multi_account_config(tmp_path, 2)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters, leases = _acquire_distinct_cold_leases(engine, clock, 2)
        slow_aid, slow_lid, slow_ep, slow_tok = leases[0]
        fast_aid, fast_lid, fast_ep, fast_tok = leases[1]

        slow_entered = threading.Event()
        release_slow = threading.Event()
        fast_resolved_while_slow_blocked = threading.Event()
        orig_slow = adapters[slow_aid].issue_credential
        orig_fast = adapters[fast_aid].issue_credential

        def slow_issue(ctx: LeaseContext) -> IssuedCredential:
            slow_entered.set()
            assert release_slow.wait(timeout=5.0)
            return orig_slow(ctx)

        def fast_issue(ctx: LeaseContext) -> IssuedCredential:
            assert slow_entered.wait(timeout=5.0)
            return orig_fast(ctx)

        monkeypatch.setattr(adapters[slow_aid], "issue_credential", slow_issue)
        monkeypatch.setattr(adapters[fast_aid], "issue_credential", fast_issue)

        def observer() -> None:
            if not slow_entered.wait(timeout=5.0):
                return
            for _ in range(250):
                if isinstance(
                    engine.resolve_proxy_lease("runner", fast_lid, fast_ep),
                    ProxyLeaseContext,
                ):
                    fast_resolved_while_slow_blocked.set()
                    break
                threading.Event().wait(0.01)
            release_slow.set()

        watcher = threading.Thread(target=observer, daemon=True)
        watcher.start()
        try:
            entries = engine.sync("runner", [SyncItem(slow_tok), SyncItem(fast_tok)])
        finally:
            release_slow.set()
            watcher.join(timeout=5.0)

        assert fast_resolved_while_slow_blocked.is_set()
        assert [entry.status for entry in entries] == ["ok", "ok"]
        assert isinstance(
            engine.resolve_proxy_lease("runner", slow_lid, slow_ep), ProxyLeaseContext
        )
        assert isinstance(
            engine.resolve_proxy_lease("runner", fast_lid, fast_ep), ProxyLeaseContext
        )


def test_sync_caps_parallel_warm_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    total = pool_sync._WARMS_AT_ONCE + 2
    cfg = _multi_account_config(tmp_path, total)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters, leases = _acquire_distinct_cold_leases(engine, clock, total)
        state_lock = threading.Lock()
        active = 0
        peak = 0
        entered = 0
        barrier = threading.Barrier(pool_sync._WARMS_AT_ONCE, timeout=5.0)

        for aid, _, _, _ in leases:
            orig = adapters[aid].issue_credential

            def wrapped(ctx: LeaseContext, _orig: Any = orig) -> IssuedCredential:
                nonlocal active, peak, entered
                with state_lock:
                    active += 1
                    entered += 1
                    peak = max(peak, active)
                    should_wait = entered <= pool_sync._WARMS_AT_ONCE
                if should_wait:
                    barrier.wait()
                try:
                    return _orig(ctx)
                finally:
                    with state_lock:
                        active -= 1

            monkeypatch.setattr(adapters[aid], "issue_credential", wrapped)

        entries = engine.sync("runner", [SyncItem(tok) for _, _, _, tok in leases])
        assert [entry.status for entry in entries] == ["ok"] * total
        assert peak == pool_sync._WARMS_AT_ONCE
        for _, lid, epoch, _ in leases:
            assert isinstance(
                engine.resolve_proxy_lease("runner", lid, epoch), ProxyLeaseContext
            )


def test_sync_parallel_warm_isolates_provider_failures_from_healthy_accounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _multi_account_config(tmp_path, 3)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters, leases = _acquire_distinct_cold_leases(engine, clock, 3)
        login_aid, login_lid, login_ep, login_tok = leases[0]
        err_aid, err_lid, err_ep, err_tok = leases[1]
        _ok_aid, ok_lid, ok_ep, ok_tok = leases[2]

        def fail_login(_ctx: LeaseContext) -> IssuedCredential:
            raise RefreshError("revoked", needs_login=True)

        def fail_io(_ctx: LeaseContext) -> IssuedCredential:
            raise OSError("temporary failure")

        monkeypatch.setattr(adapters[login_aid], "issue_credential", fail_login)
        monkeypatch.setattr(adapters[err_aid], "issue_credential", fail_io)

        switched: list[Any] = []
        engine.subscribe(switched.append)
        entries = engine.sync(
            "runner",
            [SyncItem(login_tok), SyncItem(err_tok), SyncItem(ok_tok)],
        )
        assert [entry.status for entry in entries] == ["stale", "stale", "ok"]
        reasons = {sw.lease_id: sw.reason for sw in switched}
        assert reasons == {login_lid: "needs_login", err_lid: "account_error"}
        assert engine.resolve_proxy_lease("runner", login_lid, login_ep) is None
        assert engine.resolve_proxy_lease("runner", err_lid, err_ep) is None
        assert isinstance(
            engine.resolve_proxy_lease("runner", ok_lid, ok_ep), ProxyLeaseContext
        )


def test_sync_single_cold_account_runs_inline_on_caller_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _multi_account_config(tmp_path, 1)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters, leases = _acquire_distinct_cold_leases(engine, clock, 1)
        aid, _, _, tok = leases[0]
        caller_tid = threading.get_ident()
        seen_tids: list[int] = []
        orig = adapters[aid].issue_credential

        def record_tid(ctx: LeaseContext) -> IssuedCredential:
            seen_tids.append(threading.get_ident())
            return orig(ctx)

        monkeypatch.setattr(adapters[aid], "issue_credential", record_tid)
        entries = engine.sync("runner", [SyncItem(tok)])
        assert [entry.status for entry in entries] == ["ok"]
        assert seen_tids == [caller_tid]


def test_sync_parallel_warm_propagates_program_error_and_skips_unsubmitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    total = pool_sync._WARMS_AT_ONCE + 3
    cfg = _multi_account_config(tmp_path, total)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters, leases = _acquire_distinct_cold_leases(engine, clock, total)
        started = 0
        lock = threading.Lock()
        first_failed = threading.Event()
        workers_ready = threading.Event()
        orig_ticket = engine.snapshots.ticket
        ticket_calls = 0

        def fail_last_initial_worker() -> str:
            nonlocal ticket_calls
            with lock:
                ticket_calls += 1
                is_failing_worker = ticket_calls == total + pool_sync._WARMS_AT_ONCE
            if is_failing_worker:
                workers_ready.wait(timeout=5.0)
                raise ProgramError("account-state has ended")
            return orig_ticket()

        orig_wait = pool_sync.wait

        def release_after_failure(
            fs: Any, **kwargs: Any
        ) -> tuple[set[Any], set[Any]]:
            done, not_done = orig_wait(fs, **kwargs)
            first_failed.set()
            return done, not_done

        monkeypatch.setattr(engine.snapshots, "ticket", fail_last_initial_worker)
        monkeypatch.setattr(pool_sync, "wait", release_after_failure)
        for aid, _, _, _ in leases:
            orig = adapters[aid].issue_credential

            def immediate_after_failure(
                ctx: LeaseContext, _orig: Any = orig
            ) -> IssuedCredential:
                nonlocal started
                with lock:
                    started += 1
                    if started >= pool_sync._WARMS_AT_ONCE - 1:
                        workers_ready.set()
                first_failed.wait(timeout=5.0)
                return _orig(ctx)

            monkeypatch.setattr(
                adapters[aid], "issue_credential", immediate_after_failure
            )

        try:
            with pytest.raises(ProgramError, match="account-state has ended"):
                engine.sync("runner", [SyncItem(tok) for _, _, _, tok in leases])
        finally:
            first_failed.set()
        assert started == pool_sync._WARMS_AT_ONCE - 1
        assert not [
            thr
            for thr in threading.enumerate()
            if thr.name.startswith("cliproxycli-sync-warm")
        ]
