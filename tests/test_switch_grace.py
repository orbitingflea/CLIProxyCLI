"""Tests for the unified routine switch grace period and zero-grace revocations."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from test_daemon_events_switch_dedup import _forced_switches
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _install_fakes,
)
from test_daemon_server import (
    MGMT_KEY,
    PROXY_KEY,
    _http_json,
    _proxy_https_request,
)
from test_forced_switch_proxy import (
    _assert_tunnel_closed,
    _open_tls_tunnel,
    _send_tunnel_get,
    _start_proxy_stack,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.pool_state import next_wake_time
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
    SyncItem,
)
from cliproxycli.model import AcquireRequest, ForcedSwitch, WindowUsage
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.types import ProxyLeaseContext


def _raw_cfg(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "poll_interval_s": 60.0,
        "management": {"key": MGMT_KEY},
        "clients": [
            {
                "name": "sbx",
                "key": PROXY_KEY,
                "role": "runner",
                "allowed_groups": ["g1"],
            }
        ],
        "accounts": [
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "h1"),
                "groups": ["g1"],
                "cutoff_5h": 0.90,
                "leave_when_used_up": True,
            },
            {
                "id": "cl-2",
                "provider": "claude",
                "home": str(tmp_path / "h2"),
                "groups": ["g1", "g2"],
            },
        ],
    }
    raw.update(overrides)
    return raw


def _make_cfg(tmp_path: Path, **overrides: Any) -> Config:
    return parse_config(_raw_cfg(tmp_path, **overrides))


def _acq_lease(eng: PoolEngine, lid: str, aid: str = "cl-1") -> tuple[int, str]:
    req = AcquireRequest("claude", "long", "sbx", current_account_id=aid)
    out = eng.acquire("sbx", lid, req)
    assert out.ok and out.lease is not None and out.lease_token is not None
    return out.lease.lease_epoch, out.lease_token


@contextlib.contextmanager
def _live_daemon(
    tmp_path: Path,
    *,
    clock: Any | None = None,
    start_pool: bool = False,
    **cfg_overrides: Any,
) -> Generator[
    tuple[CLIProxyDaemon, PoolEngine, CertificateAuthority, Any, list[dict[str, str]]],
    None,
    None,
]:
    with _start_proxy_stack(
        _make_cfg(tmp_path, **cfg_overrides),
        clock=clock,
        daemon_options=DaemonOptions(management_port=0, start_pool=start_pool),
    ) as stack:
        yield stack


def test_switch_grace_config_default_and_validation() -> None:
    cfg = parse_config({})
    assert cfg.switch_grace_s == 300.0
    assert parse_config({"switch_grace_s": 0}).switch_grace_s == 0.0
    assert parse_config({"switch_grace_s": 86400}).switch_grace_s == 86400.0
    for bad in (-1.0, 86401.0, float("nan"), float("inf"), True, "300"):
        with pytest.raises(ValueError, match="switch_grace_s"):
            parse_config({"switch_grace_s": bad})


def test_cutoff_grace_anchors_deadline_sync_wake_and_expiry(tmp_path: Path) -> None:
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    eng.refresh_account("cl-2")
    events: list[PoolEvent] = []
    waker = RecordingWaker(eng)
    eng.subscribe(events.append)
    eng.set_tunnel_waker(waker)

    ep, token = _acq_lease(eng, "l-cut", "cl-1")
    t0 = clock()
    rep = eng.report(
        "sbx", "l-cut", ep, LeaseReport(five_hour=WindowUsage(0.95, t0 + 3600.0))
    )
    assert rep.forced_switches[0].reason == "cutoff_reached"
    assert rep.forced_switches[0].deadline_at == pytest.approx(t0 + 300.0, abs=1e-6)
    assert waker.closed == []
    ev = [e for e in events if isinstance(e, ForcedSwitch)][-1]
    assert ev.deadline_at == pytest.approx(t0 + 300.0, abs=1e-6)
    resolved = eng.resolve_proxy_lease("sbx", "l-cut", ep)
    assert isinstance(resolved, ProxyLeaseContext)
    assert resolved.expires_at == pytest.approx(t0 + 300.0, abs=1e-6)

    # Mid-grace sync keeps original deadline and never extends lease TTL.
    clock.advance(100.0)
    orig_exp = eng.held[("sbx", "l-cut")].lease.expires_at
    synced = eng.sync("sbx", [SyncItem(token)])
    assert synced[0].status == "restart_required"
    assert synced[0].forced_switch is not None
    assert synced[0].forced_switch.deadline_at == pytest.approx(t0 + 300.0, abs=1e-6)
    assert eng.held[("sbx", "l-cut")].lease.expires_at == orig_exp
    assert waker.closed == []

    # next_wake_time schedules exact wake at deadline_at (< poll_interval_s).
    clock.advance(170.0)
    assert next_wake_time(eng, clock(), None) == pytest.approx(t0 + 300.0, abs=1e-6)
    assert eng.resolve_proxy_lease("sbx", "l-cut", ep) is not None

    # Crossing deadline_at denies proxy before tick(), then tick() closes tunnels.
    clock.advance(30.0)
    assert eng.resolve_proxy_lease("sbx", "l-cut", ep) is None
    eng.tick()
    assert ("sbx", "l-cut", ep) in waker.closed

    row = _forced_switches(tmp_path / "state", "l-cut")[0]
    assert row["deadline_at"] == pytest.approx(t0 + 300.0, abs=1e-3)
    eng.close()


def test_disable_and_scope_grace_revoke_early_on_release_and_reacquire(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    # account_disabled enters grace, then early release revokes immediately.
    ep2, _ = _acq_lease(eng, "l-rel", "cl-2")
    raw_dis = _raw_cfg(tmp_path)
    raw_dis["accounts"][1]["disabled"] = True
    rel_res = eng.reload(parse_config(raw_dis))
    sw2 = next(s for s in rel_res.forced_switches if s.lease_id == "l-rel")
    assert sw2.reason == "account_disabled"
    assert sw2.deadline_at == pytest.approx(clock() + 300.0, abs=1e-6)
    assert eng.resolve_proxy_lease("sbx", "l-rel", ep2) is not None
    assert ("sbx", "l-rel", ep2) not in waker.closed
    assert eng.release("sbx", "l-rel", ep2).status == "released"
    assert eng.resolve_proxy_lease("sbx", "l-rel", ep2) is None
    assert ("sbx", "l-rel", ep2) in waker.closed

    # scope_changed enters grace, then early re-acquire revokes old epoch immediately.
    eng.reload(_make_cfg(tmp_path))
    ep3, _ = _acq_lease(eng, "l-rea", "cl-1")
    raw_scope = _raw_cfg(tmp_path)
    raw_scope["clients"][0]["allowed_groups"] = ["g2"]
    scope_res = eng.reload(parse_config(raw_scope))
    sw3 = next(s for s in scope_res.forced_switches if s.lease_id == "l-rea")
    assert sw3.reason == "scope_changed"
    assert sw3.deadline_at == pytest.approx(clock() + 300.0, abs=1e-6)
    assert eng.resolve_proxy_lease("sbx", "l-rea", ep3) is not None
    reacq = eng.acquire("sbx", "l-rea", AcquireRequest("claude", "long", "sbx"))
    assert reacq.ok and reacq.lease is not None
    assert reacq.lease.account_id == "cl-2" and reacq.lease.lease_epoch > ep3
    assert eng.resolve_proxy_lease("sbx", "l-rea", ep3) is None
    assert ("sbx", "l-rea", ep3) in waker.closed
    assert eng.resolve_proxy_lease("sbx", "l-rea", reacq.lease.lease_epoch) is not None
    eng.close()


def test_grace_hot_reload_tightening_cap_and_immediate_override(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = PoolEngine(
        _make_cfg(tmp_path, lease_ttl_s=120.0),
        options=PoolOptions(SIGN_KEY, clock=clock),
    )
    _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    eng.refresh_account("cl-2")
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    # Grace deadline is capped at lease.expires_at (120s < 300s).
    ep, _ = _acq_lease(eng, "l-cap", "cl-1")
    t0 = clock()
    rep = eng.report(
        "sbx", "l-cap", ep, LeaseReport(five_hour=WindowUsage(0.95, t0 + 3600.0))
    )
    assert rep.forced_switches[0].deadline_at == pytest.approx(t0 + 120.0, abs=1e-6)

    # Hot-reload switch_grace_s down to 60s tightens deadline to 60s from now.
    clock.advance(20.0)
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=120.0, switch_grace_s=60.0))
    resolved = eng.resolve_proxy_lease("sbx", "l-cap", ep)
    assert isinstance(resolved, ProxyLeaseContext)
    assert resolved.expires_at == pytest.approx(t0 + 80.0, abs=1e-6)
    assert next_wake_time(eng, clock(), None) == pytest.approx(t0 + 80.0, abs=1e-6)

    # No grace revokes immediately.
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=120.0, switch_grace_s=0.0))
    assert eng.resolve_proxy_lease("sbx", "l-cap", ep) is None
    assert ("sbx", "l-cap", ep) in waker.closed

    # Immediate revocation (needs_login) during active grace overrides immediately.
    eng.reload(_make_cfg(tmp_path, switch_grace_s=300.0))
    eng.refresh_account("cl-1")
    ep2, _ = _acq_lease(eng, "l-ovr", "cl-1")
    eng.report(
        "sbx", "l-ovr", ep2, LeaseReport(five_hour=WindowUsage(0.95, clock() + 3600.0))
    )
    assert eng.resolve_proxy_lease("sbx", "l-ovr", ep2) is not None
    rep2 = eng.report("sbx", "l-ovr", ep2, LeaseReport(error_kind="needs_login"))
    assert rep2.forced_switches[0].reason == "needs_login"
    assert rep2.forced_switches[0].deadline_at is None
    assert eng.resolve_proxy_lease("sbx", "l-ovr", ep2) is None
    assert ("sbx", "l-ovr", ep2) in waker.closed
    eng.close()


def test_explicit_revoke_and_account_removal_are_zero_grace(tmp_path: Path) -> None:
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    ep, _ = _acq_lease(eng, "l-m1")
    assert eng.revoke_lease("sbx", "l-m1")[0] == 1
    assert eng.resolve_proxy_lease("sbx", "l-m1", ep) is None
    ep, _ = _acq_lease(eng, "l-m2")
    assert eng.revoke_account("cl-1")[0] == 1
    assert eng.resolve_proxy_lease("sbx", "l-m2", ep) is None
    ep, _ = _acq_lease(eng, "l-m3")
    assert eng.revoke_client("sbx")[0] == 1
    assert eng.resolve_proxy_lease("sbx", "l-m3", ep) is None

    # account_removed via home change -> immediate 0s.
    ep, _ = _acq_lease(eng, "l-home")
    raw_home = _raw_cfg(tmp_path)
    raw_home["accounts"][0]["home"] = str(tmp_path / "h1-moved")
    res_home = eng.reload(parse_config(raw_home))
    sw = next(s for s in res_home.forced_switches if s.lease_id == "l-home")
    assert sw.reason == "account_removed" and sw.deadline_at is None
    assert eng.resolve_proxy_lease("sbx", "l-home", ep) is None
    assert ("sbx", "l-home", ep) in waker.closed

    # account_removed via deletion -> immediate 0s.
    eng.reload(_make_cfg(tmp_path))
    _install_fakes(eng, clock)
    ep, _ = _acq_lease(eng, "l-rm")
    raw_rm = _raw_cfg(tmp_path)
    raw_rm["accounts"] = [raw_rm["accounts"][1]]
    res_rm = eng.reload(parse_config(raw_rm))
    sw = next(s for s in res_rm.forced_switches if s.lease_id == "l-rm")
    assert sw.reason == "account_removed" and sw.deadline_at is None
    assert eng.resolve_proxy_lease("sbx", "l-rm", ep) is None
    eng.close()


def test_client_revoked_and_expiry_are_zero_grace(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    # client_revoked (key rotated) -> immediate 0s.
    ep, _ = _acq_lease(eng, "l-rot")
    raw_rot = _raw_cfg(tmp_path)
    raw_rot["clients"][0]["key"] = KEY_A
    eng.reload(parse_config(raw_rot))
    assert eng.resolve_proxy_lease("sbx", "l-rot", ep) is None
    assert ("sbx", "l-rot", ep) in waker.closed

    # lease_expired -> immediate 0s.
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=60.0))
    _install_fakes(eng, clock)
    ep, _ = _acq_lease(eng, "l-exp")
    clock.advance(60.0)
    assert eng.resolve_proxy_lease("sbx", "l-exp", ep) is None
    eng.tick()
    assert ("sbx", "l-exp", ep) in waker.closed
    eng.close()


def test_live_proxy_grace_disable_scope_and_mgmt_revoke(tmp_path: Path) -> None:
    with _live_daemon(tmp_path) as (daemon, eng, ca, _clock, upstream_seen):
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={
                "lease_id": "px-grace",
                "provider": "claude",
                "lane": "long",
                "current_account_id": "cl-1",
            },
        )
        assert ac == 200
        url = body["proxy"]["url"]
        tls = _open_tls_tunnel(url, ca.cert_path, "api.anthropic.com")
        try:
            # Trigger account_disabled AND scope_changed (allowed_groups).
            raw = _raw_cfg(tmp_path)
            raw["accounts"][0]["disabled"] = True
            raw["clients"][0]["allowed_groups"] = ["g2"]
            eng.reload(parse_config(raw))

            # Existing open tunnel AND new CONNECT keep working during grace.
            resp = _send_tunnel_get(tls, "api.anthropic.com", "/v1/messages")
            assert resp.startswith(b"HTTP/1.1 200")
            status, _ = _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/messages"
            )
            assert status == 200

            # Open a fresh idle tunnel during grace; mgmt revoke cuts it off at 0s.
            idle = _open_tls_tunnel(url, ca.cert_path, "api.anthropic.com")
            try:
                assert daemon.management_url is not None
                mc, mb = _http_json(
                    daemon.management_url,
                    "POST",
                    "/v1/management/revoke/lease/sbx/px-grace",
                    key=MGMT_KEY,
                )
                assert mc == 200 and mb["revoked_leases"] == 1
                seen_before = len(upstream_seen)
                status, _ = _proxy_https_request(
                    url, ca.cert_path, "api.anthropic.com", "/v1/messages"
                )
                assert status == 407
                _assert_tunnel_closed(idle, timeout_s=2.0)
                assert len(upstream_seen) == seen_before
            finally:
                idle.close()
        finally:
            tls.close()


@pytest.mark.parametrize("target", ["client/sbx", "account/cl-1", "lease/sbx/s"])
def test_a_management_revocation_closes_and_counts_open_tunnels(
    tmp_path: Path, target: str
) -> None:
    with _live_daemon(tmp_path) as (daemon, _eng, ca, _clock, _seen):
        body = {
            "lease_id": "s",
            "provider": "claude",
            "lane": "long",
            "current_account_id": "cl-1",
        }
        code, lease = _http_json(
            daemon.base_url, "POST", "/v1/leases/acquire", key=PROXY_KEY, body=body
        )
        assert code == 200 and daemon.management_url is not None
        idle = _open_tls_tunnel(
            lease["proxy"]["url"], ca.cert_path, "api.anthropic.com"
        )
        with contextlib.closing(idle):
            path = f"/v1/management/revoke/{target}"
            code, reply = _http_json(daemon.management_url, "POST", path, key=MGMT_KEY)
            assert (reply["revoked_leases"], reply["closed_connections"]) == (1, 1)
            _assert_tunnel_closed(idle, timeout_s=2.0)


def test_live_pool_loop_wakes_at_grace_deadline_and_closes_tunnel(
    tmp_path: Path,
) -> None:
    with _live_daemon(
        tmp_path,
        clock=time.time,
        start_pool=True,
        switch_grace_s=0.35,
        poll_interval_s=30.0,
    ) as (daemon, _eng, ca, _clock, _upstream_seen):
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={
                "lease_id": "px-auto",
                "provider": "claude",
                "lane": "long",
                "current_account_id": "cl-1",
            },
        )
        assert ac == 200
        url = body["proxy"]["url"]
        tls = _open_tls_tunnel(url, ca.cert_path, "api.anthropic.com")
        try:
            rc, rb = _http_json(
                daemon.base_url,
                "POST",
                "/v1/leases/px-auto/report",
                key=PROXY_KEY,
                body={
                    "lease_epoch": body["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                },
            )
            assert rc == 200 and rb["forced_switches"][0]["reason"] == "cutoff_reached"
            assert rb["forced_switches"][0]["deadline_at"] is not None
            # Immediately after trigger, new proxy request still succeeds during grace.
            assert (
                _proxy_https_request(
                    url, ca.cert_path, "api.anthropic.com", "/v1/messages"
                )[0]
                == 200
            )
            # Pre-existing idle tunnel (watchdog = 1h) is closed by PoolLoop at ~0.35s,
            # not poll_interval_s=30s.
            t_start = time.monotonic()
            _assert_tunnel_closed(tls, timeout_s=3.0)
            assert time.monotonic() - t_start < 2.0
            status, _ = _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/messages"
            )
            assert status == 407
        finally:
            tls.close()
