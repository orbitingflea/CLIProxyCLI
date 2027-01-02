"""Regression tests for lease-recovery credential warming and refresh concurrency."""

from __future__ import annotations

import json
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _cfg, _install_fakes
from test_daemon_server import _proxy_https_request
from test_proxy_restart_recovery import (
    _acquire_claude,
    _daemon,
    _replace_port,
    _upstream,
    _write_ca,
)
from test_proxy_restart_recovery import (
    _cfg as _recovery_cfg,
)

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.model import AcquireRequest, UsageSnapshot
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy import server as proxy_server
from cliproxycli.proxy.types import ProxyLeaseContext


def test_proxy_restart_recovers_while_idle_account_usage_poll_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = FakeClock()
    cfg = _recovery_cfg(
        tmp_path / "state",
        extra_accounts=[{"id": "cl-2", "provider": "claude"}],
    )
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-starve-poll")
            leased_aid = acq["account_id"]
            idle_aid = "cl-2" if leased_aid == "cl-1" else "cl-1"
            ca_path = _write_ca(tmp_path, acq)

        clock.advance(1.0)
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            restarted_url = _replace_port(acq["proxy"]["url"], d2.proxy_address[1])
            poll_entered = threading.Event()
            release_poll = threading.Event()
            idle_adapter = d2.engine.adapters[idle_aid]
            orig_read = idle_adapter.read_usage

            def _blocking_read(*, force: bool = False) -> UsageSnapshot:
                poll_entered.set()
                release_poll.wait(timeout=15.0)
                return orig_read(force=force)

            monkeypatch.setattr(idle_adapter, "read_usage", _blocking_read)
            d2.engine.start()
            try:
                assert poll_entered.wait(timeout=15.0)
                code, body = _proxy_https_request(
                    restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
                assert code == 200
                assert json.loads(body)["auth"] == f"Bearer real-{leased_aid}-v1"
            finally:
                release_poll.set()
                d2.engine.stop(timeout=5.0)


def _acquire_distinct_claude_pair(
    d1: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    acq1 = _acquire_claude(d1, "l-first")
    other = "cl-2" if acq1["account_id"] == "cl-1" else "cl-1"
    out = d1.engine.acquire(
        "box-1",
        "l-second",
        AcquireRequest("claude", "long", "box-1", current_account_id=other),
    )
    assert out.ok and out.lease is not None and out.proxy_credential is not None
    assert d1.proxy_address is not None
    acq2 = {
        "account_id": out.lease.account_id,
        "proxy": {"url": out.proxy_credential.proxy_url(*d1.proxy_address)},
    }
    return acq1, acq2


def test_proxy_restart_recovers_fast_lease_while_other_lease_refresh_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = FakeClock()
    cfg = _recovery_cfg(
        tmp_path / "state",
        extra_accounts=[{"id": "cl-2", "provider": "claude"}],
    )
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq1, acq2 = _acquire_distinct_claude_pair(d1)
            slow_aid = acq1["account_id"]
            fast_aid = acq2["account_id"]
            assert slow_aid != fast_aid
            ca_path = _write_ca(tmp_path, acq1)

        clock.advance(1.0)
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            fast_url = _replace_port(acq2["proxy"]["url"], d2.proxy_address[1])
            refresh_entered = threading.Event()
            release_refresh = threading.Event()
            slow_adapter = d2.engine.adapters[slow_aid]
            orig_issue = slow_adapter.issue_credential

            def _blocking_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
                refresh_entered.set()
                release_refresh.wait(timeout=15.0)
                return orig_issue(ctx)

            monkeypatch.setattr(slow_adapter, "issue_credential", _blocking_issue)
            d2.engine.start()
            try:
                assert refresh_entered.wait(timeout=15.0)
                code, body = _proxy_https_request(
                    fast_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
                assert code == 200
                assert json.loads(body)["auth"] == f"Bearer real-{fast_aid}-v1"
            finally:
                release_refresh.set()
                d2.engine.stop(timeout=5.0)


def _wait_for_token(
    eng: PoolEngine,
    client_name: str,
    lease_id: str,
    lease_epoch: int,
    expected: str,
) -> None:
    deadline = time.monotonic() + 15.0
    resolved = eng.resolve_proxy_lease(client_name, lease_id, lease_epoch)
    while (
        isinstance(resolved, ProxyLeaseContext)
        and resolved.access_token != expected
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
        resolved = eng.resolve_proxy_lease(client_name, lease_id, lease_epoch)
    assert isinstance(resolved, ProxyLeaseContext)
    assert resolved.access_token == expected


def test_tick_refreshes_expiring_lease_before_slow_usage_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        fakes["cl-1"].expires_in_s = 100.0
        acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
        assert acq.ok and acq.lease is not None
        fakes["cl-1"].token_ver = 2
        fakes["cl-1"].expires_in_s = 3600.0

        poll_entered = threading.Event()
        release_poll = threading.Event()
        poll_timed_out = False
        orig_read = fakes["cx-1"].read_usage

        def _blocking_poll(*, force: bool = False) -> UsageSnapshot:
            nonlocal poll_timed_out
            poll_entered.set()
            poll_timed_out = not release_poll.wait(timeout=60.0)
            return orig_read(force=force)

        monkeypatch.setattr(fakes["cx-1"], "read_usage", _blocking_poll)
        tick_thread = threading.Thread(target=eng.tick, daemon=True)
        tick_thread.start()
        try:
            assert poll_entered.wait(timeout=15.0)
            _wait_for_token(eng, "px", "l1", acq.lease.lease_epoch, "real-cl-1-v2")
            assert not poll_timed_out
        finally:
            release_poll.set()
            tick_thread.join(timeout=15.0)
        assert not poll_timed_out


def test_hung_credential_refresh_does_not_block_usage_poll_and_forced_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
        accounts=[
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
            {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "h2")},
        ],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        fakes["cl-1"].expires_in_s = 100.0
        fakes["cl-2"].expires_in_s = 3600.0
        acq1 = eng.acquire(
            "px",
            "l1",
            AcquireRequest("claude", "long", "px", current_account_id="cl-1"),
        )
        acq2 = eng.acquire(
            "px",
            "l2",
            AcquireRequest("claude", "long", "px", current_account_id="cl-2"),
        )
        assert acq1.ok and acq2.ok

        monkeypatch.setattr(
            fakes["cl-2"],
            "read_usage",
            lambda *, force=False: UsageSnapshot(
                "cl-2", "claude", "needs_login", clock()
            ),
        )
        refresh_entered = threading.Event()
        release_refresh = threading.Event()
        refresh_timed_out = False
        switched = threading.Event()
        orig_issue = fakes["cl-1"].issue_credential

        def _hung_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
            nonlocal refresh_timed_out
            refresh_entered.set()
            refresh_timed_out = not release_refresh.wait(timeout=60.0)
            return orig_issue(ctx)

        monkeypatch.setattr(fakes["cl-1"], "issue_credential", _hung_issue)
        eng.subscribe(lambda ev: switched.set() if ev.lease_id == "l2" else None)

        tick_thread = threading.Thread(target=eng.tick, daemon=True)
        tick_thread.start()
        try:
            assert refresh_entered.wait(timeout=15.0)
            assert switched.wait(timeout=15.0)
            assert not refresh_timed_out
            assert [ls.lease_id for ls in eng.active_leases()] == ["l1"]
            assert eng.snapshots["cl-2"].health == "needs_login"
        finally:
            release_refresh.set()
            tick_thread.join(timeout=15.0)
        assert not refresh_timed_out


def test_hung_credential_refresh_does_not_block_newly_due_sibling_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        lease_ttl_s=600.0,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
        accounts=[
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
            {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "h2")},
        ],
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        fakes["cl-1"].expires_in_s = 100.0
        fakes["cl-2"].expires_in_s = 605.0
        acq1 = eng.acquire(
            "px",
            "l1",
            AcquireRequest("claude", "long", "px", current_account_id="cl-1"),
        )
        acq2 = eng.acquire(
            "px",
            "l2",
            AcquireRequest("claude", "long", "px", current_account_id="cl-2"),
        )
        assert acq1.ok and acq2.ok and acq2.lease is not None
        fakes["cl-2"].token_ver = 2
        fakes["cl-2"].expires_in_s = 700.0

        refresh_entered = threading.Event()
        release_refresh = threading.Event()
        refresh_timed_out = False
        orig_issue = fakes["cl-1"].issue_credential

        def _hung_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
            nonlocal refresh_timed_out
            refresh_entered.set()
            refresh_timed_out = not release_refresh.wait(timeout=60.0)
            return orig_issue(ctx)

        monkeypatch.setattr(fakes["cl-1"], "issue_credential", _hung_issue)
        tick_thread = threading.Thread(target=eng.tick, daemon=True)
        tick_thread.start()
        try:
            assert refresh_entered.wait(timeout=15.0)
            clock.advance(10.0)
            _wait_for_token(eng, "px", "l2", acq2.lease.lease_epoch, "real-cl-2-v2")
            assert not refresh_timed_out

            fakes["cl-2"].fail_issue = True
            clock.advance(120.0)
            deadline = time.monotonic() + 15.0
            with eng.lock:
                backoff = eng.snapshots.login_due("cl-2")
            while backoff <= clock() and time.monotonic() < deadline:
                time.sleep(0.01)
                with eng.lock:
                    backoff = eng.snapshots.login_due("cl-2")
            assert backoff > clock()

            fakes["cl-2"].fail_issue = False
            fakes["cl-2"].token_ver = 3
            fakes["cl-2"].expires_in_s = 3600.0
            clock.advance(35.0)
            _wait_for_token(eng, "px", "l2", acq2.lease.lease_epoch, "real-cl-2-v3")
            assert not refresh_timed_out
        finally:
            release_refresh.set()
            tick_thread.join(timeout=15.0)
        assert not refresh_timed_out


def test_tick_post_poll_refresh_catches_token_expiring_during_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        fakes["cl-1"].expires_in_s = 605.0
        acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
        assert acq.ok and acq.lease is not None
        fakes["cl-1"].token_ver = 2
        fakes["cl-1"].expires_in_s = 3600.0

        orig_read = fakes["cx-1"].read_usage

        def _advancing_poll(*, force: bool = False) -> UsageSnapshot:
            clock.advance(10.0)
            return orig_read(force=force)

        monkeypatch.setattr(fakes["cx-1"], "read_usage", _advancing_poll)
        eng.tick()
        resolved = eng.resolve_proxy_lease("px", "l1", acq.lease.lease_epoch)
        assert isinstance(resolved, ProxyLeaseContext)
        assert resolved.access_token == "real-cl-1-v2"


def test_tick_refreshes_lease_acquired_mid_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw = _cfg(
        tmp_path,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
    )
    with closing(
        PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        fakes["cl-1"].expires_in_s = 605.0
        orig_read = fakes["cx-1"].read_usage
        acq_epoch: list[int] = []

        def _acquiring_poll(*, force: bool = False) -> UsageSnapshot:
            acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
            assert acq.ok and acq.lease is not None
            acq_epoch.append(acq.lease.lease_epoch)
            fakes["cl-1"].token_ver = 2
            fakes["cl-1"].expires_in_s = 3600.0
            clock.advance(10.0)
            return orig_read(force=force)

        monkeypatch.setattr(fakes["cx-1"], "read_usage", _acquiring_poll)
        eng.tick()
        assert acq_epoch
        resolved = eng.resolve_proxy_lease("px", "l1", acq_epoch[0])
        assert isinstance(resolved, ProxyLeaseContext)
        assert resolved.access_token == "real-cl-1-v2"


def test_close_abandons_hung_credential_refresh_without_waiting_or_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    raw: dict[str, Any] = _cfg(
        tmp_path,
        poll_interval_s=300.0,
        usage_ttl_s=300.0,
        refresh_margin_s=600.0,
        probe_s=0.0,
        clients=[{"name": "px", "key": KEY_A, "role": "runner"}],
        accounts=[{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}],
    )
    eng = PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    fakes["cl-1"].expires_in_s = 100.0
    acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
    assert acq.ok
    fakes["cl-1"].token_ver = 2
    fakes["cl-1"].expires_in_s = 3600.0

    entered = threading.Event()
    release = threading.Event()
    worker_threads: list[threading.Thread] = []
    worker_errors: list[BaseException] = []
    orig_issue = fakes["cl-1"].issue_credential

    def _hung_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
        worker_threads.append(threading.current_thread())
        entered.set()
        release.wait(timeout=15.0)
        return orig_issue(ctx)

    monkeypatch.setattr(fakes["cl-1"], "issue_credential", _hung_issue)

    orig_excepthook = threading.excepthook

    def _capture(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            worker_errors.append(args.exc_value)
        orig_excepthook(args)

    monkeypatch.setattr(threading, "excepthook", _capture)
    eng.start()
    try:
        assert entered.wait(timeout=15.0)
        loop_thread = eng._loop._thread
        eng.close(timeout=5.0)
        assert worker_threads and worker_threads[0].is_alive()
        assert loop_thread is not None and not loop_thread.is_alive()
    finally:
        release.set()
    worker_threads[0].join(timeout=15.0)
    assert not worker_threads[0].is_alive()
    assert worker_errors == []
    assert eng.token_cache["cl-1"].access_token == "real-cl-1-v1"
