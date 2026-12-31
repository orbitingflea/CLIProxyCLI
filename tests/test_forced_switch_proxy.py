"""Regression tests for immediate proxy revocation on forced switches."""

from __future__ import annotations

import base64
import contextlib
import socket
import ssl
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from test_daemon_pool import (
    KEY_A,
    KEY_B,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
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

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.types import LeaseReport, SyncItem
from cliproxycli.model import (
    AcquireRequest,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import ProxyServerOptions


def _pool_cfg(tmp_path: Path) -> Config:
    return parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "switch_grace_s": 0.0,
            "clients": [
                {"name": "sbx", "key": KEY_A, "role": "runner"},
                {"name": "dir", "key": KEY_B, "role": "runner"},
            ],
            "accounts": [
                {
                    "id": "cl-1",
                    "provider": "claude",
                    "home": str(tmp_path / "h1"),
                    "cutoff_5h": 0.90,
                    "leave_when_used_up": True,
                },
                {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "h2")},
            ],
        }
    )


def _open_tls_tunnel(proxy_url: str, ca_cert: str, host: str) -> ssl.SSLSocket:
    parsed = urlsplit(proxy_url)
    assert parsed.hostname and parsed.port and parsed.username and parsed.password
    raw_auth = base64.b64encode(
        f"{parsed.username}:{parsed.password}".encode()
    ).decode()
    sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5.0)
    sock.sendall(
        f"CONNECT {host}:443 HTTP/1.1\r\n"
        f"Host: {host}:443\r\n"
        f"Proxy-Authorization: Basic {raw_auth}\r\n\r\n".encode()
    )
    banner = b""
    while b"\r\n\r\n" not in banner:
        chunk = sock.recv(4096)
        assert chunk
        banner += chunk
    assert banner.startswith(b"HTTP/1.1 200")
    ctx = ssl.create_default_context(cafile=ca_cert)
    return ctx.wrap_socket(sock, server_hostname=host)


def _send_tunnel_get(tls_sock: ssl.SSLSocket, host: str, path: str) -> bytes:
    tls_sock.sendall(
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Authorization: Bearer cliproxycli-placeholder-claude-token\r\n\r\n".encode()
    )
    resp = b""
    while b"\r\n\r\n" not in resp:
        chunk = tls_sock.recv(4096)
        if not chunk:
            return resp
        resp += chunk
    return resp


def _assert_tunnel_closed(sock: ssl.SSLSocket, timeout_s: float = 2.0) -> None:
    sock.settimeout(timeout_s)
    try:
        assert sock.recv(4096) == b""
    except TimeoutError:
        pytest.fail("revoked tunnel remained open past timeout")
    except OSError:
        pass


@contextlib.contextmanager
def _start_proxy_stack(
    cfg: Config,
    *,
    clock: Any | None = None,
    refresh: tuple[str, ...] | None = None,
    daemon_options: DaemonOptions | None = None,
) -> Generator[
    tuple[CLIProxyDaemon, PoolEngine, CertificateAuthority, Any, list[dict[str, str]]],
    None,
    None,
]:
    clk = _FakeClock() if clock is None else clock
    ca = CertificateAuthority.ensure(Path(cfg.state_dir))
    upstream_seen: list[dict[str, str]] = []
    up_loop, up_thread, up_port = _start_fake_upstream(ca, upstream_seen, [200])

    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clk))
    _install_fake_adapters(eng, clk)
    for aid in list(eng.accounts) if refresh is None else refresh:
        eng.refresh_account(aid)
    base = DaemonOptions(start_pool=False) if daemon_options is None else daemon_options
    opts = replace(
        base,
        port=0,
        proxy_port=0,
        proxy_ca=ca,
        proxy_options=ProxyServerOptions(
            upstream_dialer=_upstream_dialer(ca, up_port), clock=clk
        ),
    )
    daemon = CLIProxyDaemon(eng, options=opts)
    daemon.start()
    try:
        yield daemon, eng, ca, clk, upstream_seen
    finally:
        daemon.stop()
        eng.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)


@contextlib.contextmanager
def _live_proxy_daemon(
    tmp_path: Path,
) -> Generator[
    tuple[CLIProxyDaemon, PoolEngine, CertificateAuthority, Any, list[dict[str, str]]],
    None,
    None,
]:
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "switch_grace_s": 0.0,
            "clients": [{"name": "sbx", "key": PROXY_KEY, "role": "runner"}],
            "accounts": [
                {
                    "id": "cl-1",
                    "provider": "claude",
                    "home": str(tmp_path / "h1"),
                    "cutoff_5h": 0.90,
                    "leave_when_used_up": True,
                }
            ],
        }
    )
    with _start_proxy_stack(cfg, refresh=("cl-1",)) as stack:
        yield stack


def test_forced_switch_reasons_revoke_proxy_lease_until_new_epoch(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    eng = PoolEngine(_pool_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    cases: list[tuple[str, LeaseReport]] = [
        ("cutoff_reached", LeaseReport(five_hour=WindowUsage(0.95, clock() + 3600.0))),
        (
            "rate_limited",
            LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 10.0),
        ),
        ("needs_login", LeaseReport(error_kind="needs_login")),
        ("account_error", LeaseReport(error_kind="account_error")),
    ]
    for reason, report in cases:
        with eng.lock:
            eng.snapshots["cl-1"] = UsageSnapshot("cl-1", "claude", "healthy", clock())
        lid = f"px-{reason}"
        acq = eng.acquire(
            "sbx",
            lid,
            AcquireRequest("claude", "long", "sbx", current_account_id="cl-1"),
        )
        assert acq.ok and acq.lease is not None and acq.lease_token is not None
        ep = acq.lease.lease_epoch
        assert eng.resolve_proxy_lease("sbx", lid, ep) is not None
        rep = eng.report("sbx", lid, ep, report)
        assert any(sw.reason == reason for sw in rep.forced_switches)
        assert eng.resolve_proxy_lease("sbx", lid, ep) is None
        if reason == "rate_limited":
            clock.advance(15.0)
            eng.tick()
            assert eng.resolve_proxy_lease("sbx", lid, ep) is None
            resync = eng.sync("sbx", [SyncItem(acq.lease_token)])
            assert resync[0].status == "stale"
            assert eng.resolve_proxy_lease("sbx", lid, ep) is None
        reacq = eng.acquire("sbx", lid, AcquireRequest("claude", "long", "sbx"))
        assert reacq.ok and reacq.lease is not None and reacq.lease.lease_epoch > ep
        assert eng.resolve_proxy_lease("sbx", lid, ep) is None
        assert eng.resolve_proxy_lease("sbx", lid, reacq.lease.lease_epoch) is not None
        assert eng.release("sbx", lid, reacq.lease.lease_epoch).status == "released"
    eng.close()


def test_sync_forced_switch_revokes_proxy_lease(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _pool_cfg(tmp_path)
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    with eng.lock:
        eng.snapshots["cl-1"] = UsageSnapshot("cl-1", "claude", "healthy", clock())
    pre = eng.acquire(
        "sbx",
        "px-sync",
        AcquireRequest("claude", "long", "sbx", current_account_id="cl-1"),
    )
    assert pre.ok and pre.lease is not None and pre.lease_token is not None
    pre2 = eng.acquire(
        "sbx",
        "px-sync-warm",
        AcquireRequest("claude", "long", "sbx", current_account_id="cl-1"),
    )
    assert pre2.ok and pre2.lease is not None and pre2.lease_token is not None
    eng.close()

    # Sync after restart against exhausted account immediately revokes proxy access.
    eng2 = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng2, clock)
    with eng2.lock:
        eng2.snapshots["cl-1"] = UsageSnapshot(
            "cl-1",
            "claude",
            "healthy",
            clock(),
            QuotaWindows(WindowUsage(0.95, clock() + 3600.0)),
        )
    waker = RecordingWaker(eng2)
    eng2.set_tunnel_waker(waker)
    synced = eng2.sync("sbx", [SyncItem(pre.lease_token)])
    assert synced[0].status == "restart_required"
    assert ("sbx", "px-sync", pre.lease.lease_epoch) in waker.closed
    assert eng2.resolve_proxy_lease("sbx", "px-sync", pre.lease.lease_epoch) is None
    eng2.close()

    # Sync warming failure also revokes proxy access.
    eng3 = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    fakes3 = _install_fakes(eng3, clock)
    fakes3["cl-1"].fail_issue = True
    synced3 = eng3.sync("sbx", [SyncItem(pre2.lease_token)])
    assert synced3[0].status == "stale"
    assert (
        eng3.resolve_proxy_lease("sbx", "px-sync-warm", pre2.lease.lease_epoch) is None
    )
    eng3.close()


def test_live_forced_switch_closes_tunnel_and_rejects_connect(tmp_path: Path) -> None:
    with _live_proxy_daemon(tmp_path) as (daemon, eng, ca, clock, upstream_seen):
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "px-cut", "provider": "claude", "lane": "long"},
        )
        assert ac == 200
        url = body["proxy"]["url"]
        assert (
            _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/messages"
            )[0]
            == 200
        )
        tls = _open_tls_tunnel(url, ca.cert_path, "api.anthropic.com")
        try:
            seen_before = len(upstream_seen)
            rc, rb = _http_json(
                daemon.base_url,
                "POST",
                "/v1/leases/px-cut/report",
                key=PROXY_KEY,
                body={
                    "lease_epoch": body["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                },
            )
            assert rc == 200 and rb["forced_switches"][0]["reason"] == "cutoff_reached"
            assert (
                _proxy_https_request(
                    url, ca.cert_path, "api.anthropic.com", "/v1/messages"
                )[0]
                == 407
            )
            _assert_tunnel_closed(tls)
            assert len(upstream_seen) == seen_before
        finally:
            tls.close()

        # Sync-returned forced switch also immediately rejects new CONNECT (407).
        eng.refresh_account("cl-1")
        ac2, b2 = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "px-sync-live", "provider": "claude", "lane": "long"},
        )
        assert ac2 == 200
        with eng.lock:
            eng.snapshots["cl-1"] = UsageSnapshot(
                "cl-1",
                "claude",
                "healthy",
                clock(),
                QuotaWindows(WindowUsage(0.95, clock() + 3600.0)),
            )
        assert eng.sync("sbx", [SyncItem(b2["lease_token"])])[0].status == (
            "restart_required"
        )
        seen_before = len(upstream_seen)
        assert (
            _proxy_https_request(
                b2["proxy"]["url"], ca.cert_path, "api.anthropic.com", "/v1/messages"
            )[0]
            == 407
        )
        assert len(upstream_seen) == seen_before


def test_live_forced_switch_rejects_in_tunnel_request(tmp_path: Path) -> None:
    with _live_proxy_daemon(tmp_path) as (daemon, eng, ca, _clock, upstream_seen):
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "px-intunnel", "provider": "claude", "lane": "long"},
        )
        assert ac == 200
        tls = _open_tls_tunnel(body["proxy"]["url"], ca.cert_path, "api.anthropic.com")
        try:
            seen_before = len(upstream_seen)
            saved_waker = eng.tunnel_waker
            eng.set_tunnel_waker(None)
            try:
                rc, rb = _http_json(
                    daemon.base_url,
                    "POST",
                    "/v1/leases/px-intunnel/report",
                    key=PROXY_KEY,
                    body={
                        "lease_epoch": body["lease_epoch"],
                        "error_kind": "needs_login",
                    },
                )
                assert rc == 200 and rb["forced_switches"][0]["reason"] == "needs_login"
                resp = _send_tunnel_get(tls, "api.anthropic.com", "/v1/messages")
                assert resp.startswith(b"HTTP/1.1 403")
                assert len(upstream_seen) == seen_before
            finally:
                eng.set_tunnel_waker(saved_waker)
        finally:
            tls.close()
