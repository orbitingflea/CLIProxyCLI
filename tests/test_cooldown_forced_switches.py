"""Regression tests for passive upstream cooldowns during forced-switch checks."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    _install_fakes,
)
from test_daemon_server import (
    PROXY_KEY,
    _FakeClock,
    _http_json,
    _install_fake_adapters,
    _proxy_https_request,
    _start_fake_upstream,
    _upstream_dialer,
)
from test_forced_switch_proxy import (
    _assert_tunnel_closed,
    _open_tls_tunnel,
    _send_tunnel_get,
)

from cliproxycli import model as m
from cliproxycli import policy as p
from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import (
    CLIProxyDaemon,
    DaemonOptions,
    PoolEngine,
    PoolOptions,
    pool_switches,
)
from cliproxycli.daemon.types import LeaseReport, SyncItem
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.limits import UpstreamObservation
from cliproxycli.proxy.server import ProxyServerOptions

NOW = 1_700_000_000.0
HOUR = 3600.0


def _snap(
    aid: str,
    u5: float,
    *,
    provider: m.Provider = "claude",
    limited_until: float | None = None,
) -> m.UsageSnapshot:
    return m.UsageSnapshot(
        aid,
        provider,
        "healthy",
        NOW - 10.0,
        m.QuotaWindows(
            m.WindowUsage(u5, NOW + HOUR), m.WindowUsage(0.10, NOW + 24 * HOUR)
        ),
        limited_until=limited_until,
    )


def _two_account_cfg(
    tmp_path: Path,
    *,
    provider: m.Provider = "claude",
    leave_when_used_up: bool = False,
    extra_accounts: list[dict[str, Any]] | None = None,
    client_key: str = KEY_A,
) -> Config:
    accounts: list[dict[str, Any]] = [
        {
            "id": "a1",
            "provider": provider,
            "home": str(tmp_path / "h1"),
            "cutoff_5h": 0.90,
            "leave_when_used_up": leave_when_used_up,
        },
        {
            "id": "a2",
            "provider": provider,
            "home": str(tmp_path / "h2"),
            "cutoff_5h": 0.90,
        },
    ]
    if extra_accounts:
        accounts.extend(extra_accounts)
    return parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "switch_grace_s": 0.0,
            "proxy": {"upstream_cooldown_s": 120.0},
            "clients": [{"name": "px", "key": client_key, "role": "runner"}],
            "accounts": accounts,
        }
    )


def _cool_down(
    engine: PoolEngine,
    account_id: str,
    *,
    provider: m.Provider = "claude",
    status_code: int = 429,
    retry_after_s: float | None = None,
) -> None:
    engine.observe_upstream_status(
        UpstreamObservation(
            account_id=account_id,
            provider=provider,
            client_name="px",
            lease_id="obs",
            status_code=status_code,
            retry_after_s=retry_after_s,
            host="api.anthropic.com",
            observed_at=engine.now(),
            ticket=engine.snapshots.ticket(),
        )
    )


def test_policy_forced_switch_respects_start_pool_cooldowns() -> None:
    floor = m.RemainingFloor.from_cutoff(0.90)
    a1 = m.AccountSpec("a1", "claude", floor_5h=floor, leave_when_used_up=False)
    a2 = m.AccountSpec("a2", "claude", floor_5h=floor, leave_when_used_up=False)
    a3 = m.AccountSpec("a3", "claude", floor_5h=floor, leave_when_used_up=False)
    lease = m.Lease("px", "l1", "claude", "a1", "long", 1, NOW - 10, NOW + 600)

    base_pool = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.95), "a2": _snap("a2", 0.10)},
    )
    cooled_start_pool = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.95), "a2": _snap("a2", 0.10, limited_until=NOW + 120.0)},
    )
    assert (
        p.forced_switch(lease, None, base_pool, {}, start_pool=cooled_start_pool)
        is None
    )

    pool_three = m.PoolSnapshot(
        NOW,
        (a1, a2, a3),
        {"a1": _snap("a1", 0.95), "a2": _snap("a2", 0.10), "a3": _snap("a3", 0.10)},
    )
    start_three = m.PoolSnapshot(
        NOW,
        (a1, a2, a3),
        {
            "a1": _snap("a1", 0.95),
            "a2": _snap("a2", 0.10, limited_until=NOW + 120.0),
            "a3": _snap("a3", 0.10),
        },
    )
    sw_three = p.forced_switch(lease, None, pool_three, {}, start_pool=start_three)
    assert sw_three is not None and sw_three.reason == "cutoff_reached"

    healthy_pool = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.10), "a2": _snap("a2", 0.10)},
    )
    own_cooled_start = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.10, limited_until=NOW + 120.0), "a2": _snap("a2", 0.10)},
    )
    assert (
        p.forced_switch(lease, None, healthy_pool, {}, start_pool=own_cooled_start)
        is None
    )

    lease_b = m.Lease("px", "l2", "claude", "a2", "long", 1, NOW - 10, NOW + 600)
    both_exhausted = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.95), "a2": _snap("a2", 0.95)},
    )
    only_a1_usable = m.PoolSnapshot(
        NOW,
        (a1, a2),
        {"a1": _snap("a1", 0.10), "a2": _snap("a2", 0.95)},
    )
    shared_can_start: p.CanStart = {}
    sw_b = p.forced_switch(
        lease_b, None, both_exhausted, shared_can_start, start_pool=only_a1_usable
    )
    assert sw_b is not None and sw_b.reason == "cutoff_reached"
    assert (
        p.forced_switch(
            lease, None, both_exhausted, shared_can_start, start_pool=only_a1_usable
        )
        is None
    )

    reverse_can_start: p.CanStart = {}
    assert (
        p.forced_switch(
            lease, None, both_exhausted, reverse_can_start, start_pool=only_a1_usable
        )
        is None
    )
    sw_b_rev = p.forced_switch(
        lease_b, None, both_exhausted, reverse_can_start, start_pool=only_a1_usable
    )
    assert sw_b_rev is not None and sw_b_rev.reason == "cutoff_reached"


@pytest.mark.parametrize("status_code", [403, 429, 503])
def test_exhausted_lease_stays_while_only_replacement_is_in_passive_cooldown(
    tmp_path: Path, status_code: int
) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert (
            acq.ok
            and acq.lease is not None
            and acq.lease_token is not None
            and acq.lease.account_id == "a1"
        )
        epoch = acq.lease.lease_epoch

        _cool_down(eng, "a2", status_code=status_code)
        fakes["a1"].used_5h = 0.95
        rep = eng.report(
            "px",
            "s1",
            epoch,
            LeaseReport(five_hour=m.WindowUsage(0.95, clock() + 3600.0)),
        )
        assert rep.status == "accepted"
        assert rep.forced_switches == ()
        assert eng.resolve_proxy_lease("px", "s1", epoch) is not None

        eng.tick()
        assert eng.resolve_proxy_lease("px", "s1", epoch) is not None

        synced = eng.sync("px", [SyncItem(acq.lease_token)])
        assert synced[0].status == "ok"
        assert eng.resolve_proxy_lease("px", "s1", epoch) is not None

        blocked = eng.acquire("px", "s2", m.AcquireRequest("claude", "long", "px"))
        assert not blocked.ok
        assert blocked.no_account_reason == "all_exhausted"

        clock.advance(125.0)
        eng.tick()
        assert eng.resolve_proxy_lease("px", "s1", epoch) is None

        moved = eng.acquire("px", "s1", m.AcquireRequest("claude", "long", "px"))
        assert moved.ok and moved.lease is not None and moved.lease.account_id == "a2"


def test_sync_switches_once_replacement_cooldown_expires(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert acq.ok and acq.lease is not None and acq.lease_token is not None

        _cool_down(eng, "a2", status_code=429, retry_after_s=150.0)
        fakes["a1"].used_5h = 0.95
        rep = eng.report(
            "px",
            "s1",
            acq.lease.lease_epoch,
            LeaseReport(five_hour=m.WindowUsage(0.95, clock() + 3600.0)),
        )
        assert rep.status == "accepted" and rep.forced_switches == ()
        assert eng.sync("px", [SyncItem(acq.lease_token)])[0].status == "ok"

        clock.advance(155.0)
        synced = eng.sync("px", [SyncItem(acq.lease_token)])[0]
        assert synced.status == "restart_required"
        assert synced.forced_switch is not None
        assert synced.forced_switch.reason == "cutoff_reached"


def test_exhausted_lease_switches_when_third_account_is_not_cooled_down(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(
        tmp_path,
        extra_accounts=[
            {"id": "a3", "provider": "claude", "home": str(tmp_path / "h3")}
        ],
    )
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert acq.ok and acq.lease is not None
        epoch = acq.lease.lease_epoch

        _cool_down(eng, "a2", status_code=503)
        fakes["a1"].used_5h = 0.95
        rep = eng.report(
            "px",
            "s1",
            epoch,
            LeaseReport(five_hour=m.WindowUsage(0.95, clock() + 3600.0)),
        )
        assert any(sw.reason == "cutoff_reached" for sw in rep.forced_switches)
        assert eng.resolve_proxy_lease("px", "s1", epoch) is None

        moved = eng.acquire("px", "s1", m.AcquireRequest("claude", "long", "px"))
        assert moved.ok and moved.lease is not None and moved.lease.account_id == "a3"


def test_own_passive_cooldown_never_evicts_and_leave_when_used_up_still_evicts(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg_stay = _two_account_cfg(tmp_path / "stay", leave_when_used_up=False)
    with closing(
        PoolEngine(cfg_stay, options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        _install_fakes(eng, clock)
        eng.tick()
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert acq.ok and acq.lease is not None and acq.lease_token is not None
        _cool_down(eng, "a1", status_code=429)
        eng.tick()
        assert eng.sync("px", [SyncItem(acq.lease_token)])[0].status == "ok"
        assert eng.resolve_proxy_lease("px", "s1", acq.lease.lease_epoch) is not None

    cfg_leave = _two_account_cfg(tmp_path / "leave", leave_when_used_up=True)
    with closing(
        PoolEngine(cfg_leave, options=PoolOptions(SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert acq.ok and acq.lease is not None
        _cool_down(eng, "a2", status_code=429)
        fakes["a1"].used_5h = 0.95
        rep = eng.report(
            "px",
            "s1",
            acq.lease.lease_epoch,
            LeaseReport(five_hour=m.WindowUsage(0.95, clock() + 3600.0)),
        )
        assert any(sw.reason == "cutoff_reached" for sw in rep.forced_switches)
        assert eng.resolve_proxy_lease("px", "s1", acq.lease.lease_epoch) is None


@pytest.mark.parametrize("provider", ["codex", "agy"])
def test_cooldown_aware_switch_parity_and_lazy_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: m.Provider
) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(tmp_path, provider=provider)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        model = "gemini-3-pro" if provider == "agy" else None
        acq = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest(
                provider, "long", "px", model=model, current_account_id="a1"
            ),
        )
        assert acq.ok and acq.lease is not None and acq.lease_token is not None

        show = Mock(wraps=eng.snapshots._show)
        monkeypatch.setattr(eng.snapshots, "_show", show)
        with eng.lock:
            assert pool_switches.collect_forced_locked(eng, clock(), []) == ()
        assert [c.args for c in show.call_args_list] == [("show", "a1")]

        _cool_down(eng, "a2", provider=provider, status_code=429)
        fakes["a1"].used_5h = 0.95
        with eng.lock:
            eng.snapshots["a1"] = fakes["a1"].read_usage()
            show.reset_mock()
            assert pool_switches.collect_forced_locked(eng, clock(), []) == ()
        assert [c.args for c in show.call_args_list] == [
            ("show", "a1"),
            ("show_for_use", "a2"),
        ]
        assert eng.sync("px", [SyncItem(acq.lease_token)])[0].status == "ok"

        clock.advance(125.0)
        synced = eng.sync("px", [SyncItem(acq.lease_token)])[0]
        assert synced.status == "restart_required"
        assert synced.forced_switch is not None
        assert synced.forced_switch.reason == "cutoff_reached"


def test_shared_switch_cache_avoids_rereading_live_healthy_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq1 = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        acq2 = eng.acquire(
            "px",
            "s2",
            m.AcquireRequest("claude", "long", "px", current_account_id="a2"),
        )
        assert acq1.ok and acq1.lease is not None and acq1.lease.account_id == "a1"
        assert acq2.ok and acq2.lease is not None and acq2.lease.account_id == "a2"

        fakes["a1"].used_5h = 0.95
        with eng.lock:
            eng.snapshots["a1"] = fakes["a1"].read_usage()

        show = Mock(wraps=eng.snapshots._show)
        monkeypatch.setattr(eng.snapshots, "_show", show)
        with eng.lock:
            switches = pool_switches.collect_forced_locked(eng, clock(), [])

        assert [sw.account_id for sw in switches] == ["a1"]
        assert [(c.args[0], c.args[1]) for c in show.call_args_list] == [
            ("show", "a1"),
            ("show_for_use", "a2"),
        ]


def test_healthy_cooled_lease_before_exhausted_lease_prevents_eviction(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = _two_account_cfg(tmp_path)
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        acq2 = eng.acquire(
            "px",
            "s2",
            m.AcquireRequest("claude", "long", "px", current_account_id="a2"),
        )
        acq1 = eng.acquire(
            "px",
            "s1",
            m.AcquireRequest("claude", "long", "px", current_account_id="a1"),
        )
        assert acq2.ok and acq2.lease is not None and acq2.lease.account_id == "a2"
        assert acq1.ok and acq1.lease is not None and acq1.lease.account_id == "a1"

        _cool_down(eng, "a2", status_code=429)
        fakes["a1"].used_5h = 0.95
        with eng.lock:
            eng.snapshots["a1"] = fakes["a1"].read_usage()
            switches = pool_switches.collect_forced_locked(eng, clock(), [])

        assert switches == ()


def _read_tunnel_json(tls_sock: Any, host: str, path: str) -> tuple[bytes, Any]:
    resp_raw = _send_tunnel_get(tls_sock, host, path)
    while chunk := tls_sock.recv(4096):
        resp_raw += chunk
    head, _, body_bytes = resp_raw.partition(b"\r\n\r\n")
    return head, json.loads(body_bytes)


def test_e2e_proxy_429_cooldown_prevents_stranding_live_tunnel(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = _two_account_cfg(tmp_path, client_key=PROXY_KEY)
    ca = CertificateAuthority.ensure(Path(cfg.state_dir))
    upstream_seen: list[dict[str, str]] = []
    upstream_status = [429]
    up_loop, up_thread, up_port = _start_fake_upstream(
        ca, upstream_seen, upstream_status
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    fakes = _install_fake_adapters(eng, clock)
    for aid in ("a1", "a2"):
        eng.refresh_account(aid)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0,
            proxy_port=0,
            proxy_ca=ca,
            start_pool=False,
            proxy_options=ProxyServerOptions(
                upstream_dialer=_upstream_dialer(ca, up_port), clock=clock
            ),
        ),
    )
    daemon.start()
    try:
        c2, b2 = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={
                "lease_id": "probe-a2",
                "provider": "claude",
                "lane": "long",
                "current_account_id": "a2",
            },
        )
        assert c2 == 200 and b2["account_id"] == "a2"
        status_429, _ = _proxy_https_request(
            b2["proxy"]["url"], ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert status_429 == 429
        _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/probe-a2/release",
            key=PROXY_KEY,
            body={"lease_epoch": b2["lease_epoch"]},
        )

        upstream_status[0] = 200
        c1, b1 = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "live-a1", "provider": "claude", "lane": "long"},
        )
        assert c1 == 200 and b1["account_id"] == "a1"

        with closing(
            _open_tls_tunnel(b1["proxy"]["url"], ca.cert_path, "api.anthropic.com")
        ) as tls_before:
            fakes["a1"].used_5h = 0.95
            rc, rb = _http_json(
                daemon.base_url,
                "POST",
                "/v1/leases/live-a1/report",
                key=PROXY_KEY,
                body={
                    "lease_epoch": b1["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                },
            )
            assert rc == 200 and rb["forced_switches"] == []

            head, payload = _read_tunnel_json(
                tls_before, "api.anthropic.com", "/v1/messages"
            )
            assert head.startswith(b"HTTP/1.1 200")
            assert payload["auth"] == "Bearer real-a1-v1"

        with closing(
            _open_tls_tunnel(b1["proxy"]["url"], ca.cert_path, "api.anthropic.com")
        ) as tls_expire:
            clock.t += 125.0
            eng.tick()
            _assert_tunnel_closed(tls_expire)

        code_revoked, _ = _proxy_https_request(
            b1["proxy"]["url"], ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert code_revoked == 407

        c_new, b_new = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "live-a1", "provider": "claude", "lane": "long"},
        )
        assert c_new == 200 and b_new["account_id"] == "a2"
        code_a2, raw_a2 = _proxy_https_request(
            b_new["proxy"]["url"], ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert code_a2 == 200
        assert json.loads(raw_a2)["auth"] == "Bearer real-a2-v1"
    finally:
        daemon.stop()
        eng.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)
