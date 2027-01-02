"""Forced switch outcomes during lease reconciliation."""

from collections import Counter
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_daemon_events_switch_dedup import _forced_switches
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    _install_fakes,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import pool_sync
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_ops import refresh_due_credentials
from cliproxycli.daemon.types import LeaseReport, PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest, Lease
from cliproxycli.programs import ProgramError
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.types import ProxyLeaseContext


def _config(path: Path, *, disabled: bool = False) -> Config:
    return parse_config(
        {
            "state_dir": str(path),
            "probe_s": 0.0,
            "clients": [
                {
                    "name": "runner",
                    "key": KEY_A,
                    "role": "runner",
                }
            ],
            "accounts": [
                {
                    "id": "acct",
                    "provider": "agy",
                    "disabled": disabled,
                    "allowed_cwd_prefixes": ["/allowed"],
                },
                {"id": "other", "provider": "claude", "disabled": disabled},
            ],
        }
    )


def _acquire(engine: PoolEngine, clock: FakeClock) -> tuple[Lease, str]:
    _install_fakes(engine, clock)
    engine.tick()
    request = AcquireRequest("agy", "long", "runner", cwd="/allowed", model="gemini")
    result = engine.acquire("runner", "lease", request, client_key=KEY_A)
    assert result.ok and result.lease is not None and result.lease_token is not None
    return result.lease, result.lease_token


def test_scope_change_cannot_mask_new_model_rate_limit(tmp_path: Path) -> None:
    clock = FakeClock()
    with closing(
        PoolEngine(_config(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as engine:
        lease, token = _acquire(engine, clock)
        report = LeaseReport(error_kind="rate_limit", family="3p")
        result = engine.report(*lease.key, lease.lease_epoch, report)
        assert not result.forced_switches

        item = SyncItem(token, model="claude-sonnet-4-6", cwd="/outside")
        entry = engine.sync("runner", [item])[0]
        assert entry.status == "restart_required"
        assert entry.forced_switch is not None
        assert entry.forced_switch.reason == "rate_limited"
        assert entry.forced_switch.deadline_at is None
        assert engine.resolve_proxy_lease(*lease.key, lease.lease_epoch) is None
        assert _forced_switches(tmp_path, "lease")[0]["model"] == item.model


@pytest.mark.parametrize(
    "change", ["disable", "expire", "release", "revoke", "health", "none"]
)
def test_sync_rechecks_entire_batch_after_loading_proxy_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    opts = PoolOptions(SIGN_KEY, clock=clock)
    with closing(PoolEngine(cfg, options=opts)) as original:
        lease, token = _acquire(original, clock)
    with closing(PoolEngine(cfg, options=opts)) as engine:
        adapters = _install_fakes(engine, clock)
        adapter = adapters["acct"]
        request = AcquireRequest("claude", "long", "runner")
        cached = engine.acquire("runner", "cached", request, client_key=KEY_A)
        assert cached.ok and cached.lease_token is not None
        issue = adapter.issue_credential
        deadline = clock() + cfg.switch_grace_s

        def load(ctx: LeaseContext) -> IssuedCredential:
            if change == "disable":
                engine.reload(_config(tmp_path, disabled=True))
                clock.advance(10)
            elif change == "expire":
                clock.advance(cfg.lease_ttl_s)
            elif change == "release":
                engine.release(*lease.key, lease.lease_epoch)
            elif change == "revoke":
                engine.revoke_lease("runner", "cached")
            elif change == "health":
                with engine.lock:
                    engine.snapshots["other"] = replace(
                        adapters["other"].read_usage(), health="error"
                    )
            return issue(ctx)

        monkeypatch.setattr(adapter, "issue_credential", load)
        item = SyncItem(token, model=lease.model, cwd=lease.cwd)
        warm, entry = engine.sync("runner", [SyncItem(cached.lease_token), item])
        assert warm.lease_id == "cached" and entry.lease_id == "lease"
        proxy = engine.resolve_proxy_lease(*lease.key, lease.lease_epoch)
        if change == "health":
            assert warm.status == "restart_required" and entry.status == "ok"
            assert warm.forced_switch is not None
            assert warm.forced_switch.reason == "account_error"
        elif change == "disable":
            for result in (warm, entry):
                assert result.status == "restart_required"
                assert result.forced_switch is not None
                assert result.forced_switch.reason == "account_disabled"
                assert result.forced_switch.deadline_at == deadline
                assert result.lease_id is not None
                assert len(_forced_switches(tmp_path, result.lease_id)) == 1
            assert isinstance(proxy, ProxyLeaseContext) and proxy.expires_at == deadline
        else:
            assert warm.status == ("stale" if change in ("expire", "revoke") else "ok")
            if change in ("expire", "release"):
                assert entry.status == "stale" and proxy is None
            else:
                assert entry.status == "ok" and proxy is not None


def test_reacquire_after_restart_retires_the_old_epoch(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    opts = PoolOptions(SIGN_KEY, clock=clock)
    with closing(PoolEngine(cfg, options=opts)) as engine:
        old, old_token = _acquire(engine, clock)
    clock.advance(5)
    with closing(PoolEngine(cfg, options=opts)) as engine:
        new, new_token = _acquire(engine, clock)

    clock.advance(5)
    with closing(PoolEngine(cfg, options=opts)) as engine:
        _install_fakes(engine, clock)
        items = [SyncItem(token, cwd=old.cwd) for token in (old_token, new_token)]
        assert engine.sync("runner", items[:1])[0].status == "stale"
        entry = engine.sync("runner", items[1:])[0]
        assert entry.status == "ok" and entry.lease_epoch == new.lease_epoch


def test_restart_keeps_the_saved_expiry_after_ttl_increase(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    opts = PoolOptions(SIGN_KEY, clock=clock)
    with closing(PoolEngine(cfg, options=opts)) as engine:
        lease, token = _acquire(engine, clock)
        clock.advance(5)
        item = SyncItem(token, cwd=lease.cwd)
        renewed = engine.sync("runner", [item])[0].lease
        assert renewed and renewed.expires_at > lease.expires_at

    with closing(PoolEngine(replace(cfg, lease_ttl_s=7200), options=opts)) as restarted:
        _install_fakes(restarted, clock)
        assert restarted.held[lease.key].lease.expires_at == renewed.expires_at


@pytest.mark.parametrize("change", ["client", "account", "cached", "issued"])
def test_proxy_sync_requires_current_capacity_and_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapters = _install_fakes(engine, clock)
        adapters["other"].expires_in_s = 1
        request = AcquireRequest("claude", "long", "runner")
        cached = engine.acquire("runner", "cached", request)
        assert cached.lease is not None and cached.lease_token is not None
        if change == "account":
            assert engine.acquire("runner", "other", request).ok
        agy = AcquireRequest("agy", "long", "runner", cwd="/allowed")
        cold = engine.acquire("runner", "cold", agy)
        assert cold.lease is not None and cold.lease_token is not None
        engine.token_cache.pop("acct")
        issue = adapters["acct"].issue_credential

        def load(ctx: LeaseContext) -> IssuedCredential:
            if change == "client":
                client = cfg.clients[0]
                limited = replace(
                    client, spec=replace(client.spec, max_concurrent_leases=1)
                )
                engine.reload(replace(cfg, clients=(limited,)))
            elif change == "account":
                acct, other = cfg.accounts
                limited = replace(
                    other, spec=replace(other.spec, max_concurrent_leases=1)
                )
                engine.reload(replace(cfg, accounts=(acct, limited)))
            elif change == "cached":
                clock.advance(1)
            else:
                adapters["acct"].expires_in_s = 0
            return issue(ctx)

        monkeypatch.setattr(adapters["acct"], "issue_credential", load)
        warm, fresh = engine.sync(
            "runner", [SyncItem(cached.lease_token), SyncItem(cold.lease_token)]
        )
        failed, ok = (fresh, warm) if change == "issued" else (warm, fresh)
        assert failed.status == "restart_required"
        assert failed.lease and ok.lease and ok.status == "ok"
        assert (
            engine.resolve_proxy_lease(*failed.lease.key, failed.lease.lease_epoch)
            is None
        )
        assert (
            engine.resolve_proxy_lease(*ok.lease.key, ok.lease.lease_epoch) is not None
        )


def test_sync_refreshes_now_after_warming_proxy_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    adapters = _install_fakes(engine, clock)
    adapters["other"].expires_in_s = cfg.refresh_margin_s + 5.0
    cached = engine.acquire(
        "runner", "cached", AcquireRequest("claude", "long", "runner")
    )
    cold = engine.acquire(
        "runner", "cold", AcquireRequest("agy", "long", "runner", cwd="/allowed")
    )
    assert cached.lease_token is not None and cold.lease_token is not None
    engine.token_cache.pop("acct")

    woke: list[bool] = []
    orig_wake = engine.wake_loop
    orig_issue = adapters["acct"].issue_credential

    def _slow_issue(ctx: LeaseContext) -> IssuedCredential:
        clock.advance(10.0)
        return orig_issue(ctx)

    def _spy_wake() -> None:
        woke.append(True)
        orig_wake()

    monkeypatch.setattr(adapters["acct"], "issue_credential", _slow_issue)
    monkeypatch.setattr(engine, "wake_loop", _spy_wake)
    try:
        entries = engine.sync(
            "runner",
            [SyncItem(cached.lease_token), SyncItem(cold.lease_token, cwd="/allowed")],
        )
        assert [e.status for e in entries] == ["ok", "ok"]
        assert woke
    finally:
        engine.close()


def _record_asks(engine: PoolEngine, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    counts: Counter[str] = Counter()
    orig = engine.snapshots.program.ask

    def _wrapped(line: str) -> str:
        counts[line.partition("\t")[0]] += 1
        return orig(line)

    monkeypatch.setattr(engine.snapshots.program, "ask", _wrapped)
    return counts


def test_sync_fresh_proxy_leases_skip_refresh_ipcs_and_detect_dead_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    engine = PoolEngine(_config(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        fakes = _install_fakes(engine, clock)
        for fake in fakes.values():
            fake.expires_in_s = 7200.0
        engine.tick()
        agy = engine.acquire(
            "runner", "agy-1", AcquireRequest("agy", "long", "runner", cwd="/allowed")
        )
        claude = engine.acquire(
            "runner", "cl-1", AcquireRequest("claude", "long", "runner")
        )
        assert agy.lease_token is not None and claude.lease_token is not None

        woke: list[bool] = []
        monkeypatch.setattr(engine, "wake_loop", lambda: woke.append(True))
        counts = _record_asks(engine, monkeypatch)
        items = [
            SyncItem(agy.lease_token, cwd="/allowed"),
            SyncItem(claude.lease_token),
        ]
        entries = engine.sync("runner", items)
        assert [e.status for e in entries] == ["ok", "ok"]
        assert not woke
        assert counts["show"] == 2
        assert counts["lease_serve"] == 0
        assert counts["login_due"] == 0

        orig_refresh_due = pool_sync.refresh_due_locked

        def _kill_before_refresh_due(*args: Any, **kwargs: Any) -> float | None:
            proc = engine.snapshots.program._proc
            proc.kill()
            proc.wait(timeout=5.0)
            return orig_refresh_due(*args, **kwargs)

        monkeypatch.setattr(pool_sync, "refresh_due_locked", _kill_before_refresh_due)
        with pytest.raises(ProgramError, match="has ended"):
            engine.sync("runner", items)
    finally:
        with suppress(ProgramError):
            engine.close()


def test_sync_due_lease_boundary_and_login_backoff_wake_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        fakes = _install_fakes(engine, clock)
        fakes["other"].expires_in_s = 7200.0
        engine.tick()
        acq = engine.acquire(
            "runner", "cl-1", AcquireRequest("claude", "long", "runner")
        )
        assert acq.lease_token is not None
        item = SyncItem(acq.lease_token)

        woke: list[bool] = []
        monkeypatch.setattr(engine, "wake_loop", lambda: woke.append(True))

        # 1s before refresh boundary -> pruned, no wake.
        with engine.lock:
            tok = engine.token_cache["other"]
            engine.token_cache["other"] = replace(
                tok, expires_at=clock() + cfg.refresh_margin_s + 1.0
            )
        assert engine.sync("runner", [item])[0].status == "ok"
        assert not woke

        # Exact expiry boundary due == now with login_due <= now -> wakes loop.
        clock.advance(1.0)
        assert engine.sync("runner", [item])[0].status == "ok"
        assert len(woke) == 1

        # 30s login_due backoff while token stays due -> no wake until backoff ends.
        fakes["other"].expires_in_s = 100.0
        refresh_due_credentials(engine, clock())
        woke.clear()
        clock.advance(10.0)
        assert engine.sync("runner", [item])[0].status == "ok"
        assert not woke

        clock.advance(20.0)
        assert engine.sync("runner", [item])[0].status == "ok"
        assert len(woke) == 1


def test_sync_dead_helper_mid_loop_after_due_lease_raises_program_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        fakes = _install_fakes(engine, clock)
        fakes["other"].expires_in_s = cfg.refresh_margin_s
        fakes["acct"].expires_in_s = 7200.0
        engine.tick()
        due_acq = engine.acquire(
            "runner", "cl-due", AcquireRequest("claude", "long", "runner")
        )
        fresh_acq = engine.acquire(
            "runner",
            "agy-fresh",
            AcquireRequest("agy", "long", "runner", cwd="/allowed"),
        )
        assert due_acq.lease_token is not None and fresh_acq.lease_token is not None

        orig_refresh_due = pool_sync.refresh_due_locked
        calls = 0

        def _kill_after_first_due(*args: Any, **kwargs: Any) -> float | None:
            nonlocal calls
            calls += 1
            res = orig_refresh_due(*args, **kwargs)
            if calls == 1:
                assert res is not None and res <= clock()
                proc = engine.snapshots.program._proc
                proc.kill()
                proc.wait(timeout=5.0)
            return res

        monkeypatch.setattr(pool_sync, "refresh_due_locked", _kill_after_first_due)
        with pytest.raises(ProgramError, match="has ended"):
            engine.sync(
                "runner",
                [
                    SyncItem(due_acq.lease_token),
                    SyncItem(fresh_acq.lease_token, cwd="/allowed"),
                ],
            )
        assert calls == 2
    finally:
        with suppress(ProgramError):
            engine.close()


def test_sync_deduplicates_same_account_refresh_checks_and_detects_dead_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _config(tmp_path)
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        fakes = _install_fakes(engine, clock)
        fakes["other"].expires_in_s = cfg.refresh_margin_s
        fakes["acct"].expires_in_s = 7200.0
        engine.tick()
        tokens = []
        for idx in range(4):
            acq = engine.acquire(
                "runner", f"cl-{idx}", AcquireRequest("claude", "long", "runner")
            )
            assert acq.lease_token is not None
            tokens.append(acq.lease_token)
        items = [SyncItem(tok) for tok in tokens]

        woke: list[bool] = []
        monkeypatch.setattr(engine, "wake_loop", lambda: woke.append(True))
        counts = _record_asks(engine, monkeypatch)
        entries = engine.sync("runner", items)
        assert [e.status for e in entries] == ["ok"] * 4
        assert len(woke) == 1
        assert counts["lease_serve"] == 1
        assert counts["login_due"] == 1
        assert counts["show"] == 2

        orig_refresh_due = pool_sync.refresh_due_locked
        calls = 0

        def _kill_after_first(*args: Any, **kwargs: Any) -> float | None:
            nonlocal calls
            calls += 1
            res = orig_refresh_due(*args, **kwargs)
            if calls == 1:
                proc = engine.snapshots.program._proc
                proc.kill()
                proc.wait(timeout=5.0)
            return res

        monkeypatch.setattr(pool_sync, "refresh_due_locked", _kill_after_first)
        with pytest.raises(ProgramError, match="has ended"):
            engine.sync("runner", items)
        assert calls == 1
    finally:
        with suppress(ProgramError):
            engine.close()
