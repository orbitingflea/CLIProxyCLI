"""Regression tests for pool acquire, sync, revocation, and report issues."""

from __future__ import annotations

import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _cfg, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import LeaseReport, PoolOptions, SyncItem
from cliproxycli.model import (
    AcquireRequest,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.limits import UpstreamObservation


def test_sync_does_not_extend_revoked_proxy_lease_capacity(tmp_path: Path) -> None:
    """#33: repeated sync must not extend a force-switched proxy lease."""
    clock = FakeClock()
    with closing(
        PoolEngine(
            parse_config(_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
        )
    ) as eng:
        _install_fakes(eng, clock)
        acq = eng.acquire(
            "px",
            "l1",
            AcquireRequest("claude", "long", "px", current_account_id="cl-1"),
        )
        assert acq.ok and acq.lease is not None and acq.lease_token is not None
        ep = acq.lease.lease_epoch
        original_expiry = acq.lease.expires_at

        eng.report(
            "px",
            "l1",
            ep,
            LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 10.0),
        )
        clock.advance(40.0)
        resync = eng.sync("px", [SyncItem(acq.lease_token)])
        assert resync[0].status == "stale"

        clock.advance(original_expiry - clock())
        eng.tick()
        assert not eng.active_leases()
        assert eng.sync("px", [SyncItem(acq.lease_token)])[0].status == "stale"


def test_commit_lease_rechecks_health_quota_and_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#34: unhealthy, exhausted, or cooled-down account fails lease commit."""
    for kind in ("needs_login", "exhausted", "cooldown"):
        sub = tmp_path / kind
        clock = FakeClock()
        raw = _cfg(
            sub,
            accounts=[
                {
                    "id": "cl-1",
                    "provider": "claude",
                    "home": str(sub / "h1"),
                    "cutoff_5h": 0.90,
                    "leave_when_used_up": True,
                }
            ],
        )
        eng = PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
        fakes = _install_fakes(eng, clock)
        orig = fakes["cl-1"].issue_credential

        def _degrade_mid_issue(
            ctx: LeaseContext | None = None,
            _kind: str = kind,
            _orig: Any = orig,
            _eng: PoolEngine = eng,
            _clock: FakeClock = clock,
        ) -> IssuedCredential:
            cred = _orig(ctx)
            if _kind == "needs_login":
                with _eng.lock:
                    _eng.snapshots["cl-1"] = UsageSnapshot(
                        "cl-1", "claude", "needs_login", _clock()
                    )
            elif _kind == "exhausted":
                with _eng.lock:
                    _eng.snapshots["cl-1"] = UsageSnapshot(
                        "cl-1",
                        "claude",
                        "healthy",
                        _clock(),
                        QuotaWindows(WindowUsage(0.95, _clock() + 3600.0)),
                    )
            else:
                _eng.observe_upstream_status(
                    UpstreamObservation(
                        "cl-1",
                        "claude",
                        "px",
                        "l0",
                        429,
                        90.0,
                        "api.anthropic.com",
                        _clock(),
                        _eng.snapshots.ticket(),
                    )
                )
            return cred

        monkeypatch.setattr(fakes["cl-1"], "issue_credential", _degrade_mid_issue)
        out = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
        assert not out.ok
        assert not eng.active_leases()
        eng.close()


def test_restart_after_stop_timeout_resumes_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = parse_config(_cfg(tmp_path, usage_ttl_s=0.05, probe_s=0))
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY))
    adapter = _install_fakes(eng, FakeClock())["cl-1"]
    original = adapter.read_usage
    polling, release, resumed = threading.Event(), threading.Event(), threading.Event()

    def poll() -> UsageSnapshot:
        if polling.is_set():
            resumed.set()
        else:
            polling.set()
            release.wait()
        return original()

    monkeypatch.setattr(adapter, "read_usage", poll)
    try:
        eng.start()
        assert polling.wait(2)
        eng.stop(timeout=0)
        eng.start()
        release.set()
        assert resumed.wait(2)
    finally:
        release.set()
        eng.close()


def test_renewed_lease_survives_restarts_until_it_expires(tmp_path: Path) -> None:
    """#48: a renewed lease outlives its first expiry, and an expired one is stale."""
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng1:
        _install_fakes(eng1, clock)
        acq = eng1.acquire("px", "l-act", AcquireRequest("claude", "long", "px"))
        assert acq.ok and acq.lease and acq.lease_token
        first_expiry = acq.lease.expires_at

    clock.advance(10.0)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng2:
        _install_fakes(eng2, clock)
        renewed = eng2.sync("px", [SyncItem(acq.lease_token)])[0]
        assert renewed.status == "ok"
        assert renewed.lease is not None and renewed.lease.expires_at > first_expiry

    clock.advance(55.0)
    assert clock() > first_expiry
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng3:
        _install_fakes(eng3, clock)
        assert eng3.sync("px", [SyncItem(acq.lease_token)])[0].status == "ok"

    clock.advance(cfg.lease_ttl_s)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng4:
        _install_fakes(eng4, clock)
        assert eng4.sync("px", [SyncItem(acq.lease_token)])[0].status == "stale"


def test_out_of_scope_client_report_cannot_mutate_account(tmp_path: Path) -> None:
    """#52: out-of-scope client cannot mutate account health or quota via reports."""
    clock = FakeClock()
    raw1 = _cfg(
        tmp_path,
        clients=[
            {
                "name": "px",
                "key": KEY_A,
                "role": "runner",
                "allowed_groups": ["g1"],
            }
        ],
        accounts=[
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "h1"),
                "groups": ["g1"],
            }
        ],
    )
    eng = PoolEngine(parse_config(raw1), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
    assert acq.ok and acq.lease is not None
    ep = acq.lease.lease_epoch

    raw2 = dict(
        raw1,
        clients=[
            {
                "name": "px",
                "key": KEY_A,
                "role": "runner",
                "allowed_groups": ["g2"],
            }
        ],
    )
    eng.reload(parse_config(raw2))
    rep = eng.report("px", "l1", ep, LeaseReport(error_kind="needs_login"))
    assert rep.status == "stale_ignored"
    assert eng.snapshot().snapshots["cl-1"].health == "healthy"

    rel = eng.release("px", "l1", ep, report=LeaseReport(error_kind="needs_login"))
    assert rel.status == "released"
    assert eng.snapshot().snapshots["cl-1"].health == "healthy"
    eng.close()


def test_concurrent_acquire_does_not_hang_with_persistence(tmp_path: Path) -> None:
    """Leases that start and end at the same time are all granted and saved."""
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    _install_fakes(eng, clock)
    errs: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            lid = f"w-{idx}"
            out = eng.acquire("dr", lid, AcquireRequest("claude", "call", "dr"))
            assert out.ok and out.lease is not None
            eng.release("dr", lid, out.lease.lease_epoch)
        except Exception as err:
            errs.append(err)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert not errs
    eng.close()
