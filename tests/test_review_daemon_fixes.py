"""Regression tests for daemon server, proxy reload, SSE, and auth review fixes."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from test_daemon_server import (
    PROXY_KEY,
    RUNNER_KEY,
    SIGN_KEY,
    _FakeClock,
    _http_json,
    _http_raw,
    _install_fake_adapters,
    _open_sse_reader,
    _proxy_https_request,
    _start_fake_upstream,
    _upstream_dialer,
    _write_proxy_client_config,
)

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.types import SyncEntry, SyncItem
from cliproxycli.model import AcquireRequest
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import ProxyServerOptions

ALT_RUNNER_KEY = "runner-rotated-secret-01234567"


def test_daemon_serves_ca_pem_and_restarts_daemon_hub(
    tmp_path: Path,
) -> None:
    """Daemon serves /v1/ca.pem and proxy acquire; restart reopens SSE."""
    clock = _FakeClock()
    cfg_file = _write_proxy_client_config(tmp_path, "")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    daemon.start()
    try:
        assert daemon.proxy_address is not None
        assert daemon.ca_cert_pem is not None
        ca_code, _, ca_bytes = _http_raw(
            daemon.base_url, "GET", "/v1/ca.pem", key=PROXY_KEY
        )
        assert ca_code == 200 and b"BEGIN CERTIFICATE" in ca_bytes

        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "px-1", "provider": "claude", "lane": "long"},
        )
        assert ac == 200
        assert body["proxy"]["ca_pem"] == daemon.ca_cert_pem
        assert body["proxy"]["url"].startswith("http://")

        # Stopping and restarting the same CLIProxyDaemon reopens EventHub.
        daemon.stop()
        daemon.start()
        _open_sse_reader(daemon, PROXY_KEY)
    finally:
        daemon.stop()
        eng.close()


def test_config_object_reload_updates_proxy_domain_policy(tmp_path: Path) -> None:
    """PoolEngine(Config).reload(new_cfg) updates CredentialProxyServer policy."""
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    ca = CertificateAuthority.ensure(state_dir)
    upstream_seen: list[dict[str, str]] = []
    upstream_status = [200]
    up_loop, up_thread, up_port = _start_fake_upstream(
        ca, upstream_seen, upstream_status
    )

    dialer = _upstream_dialer(ca, up_port)
    cfg1 = parse_config(
        {
            "state_dir": str(state_dir),
            "clients": [{"name": "sbx", "key": PROXY_KEY, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}
            ],
        }
    )
    eng = PoolEngine(cfg1, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0,
            proxy_port=0,
            proxy_ca=ca,
            proxy_options=ProxyServerOptions(upstream_dialer=dialer, clock=clock),
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "p1", "provider": "claude", "lane": "long"},
        )
        assert ac == 200
        url = body["proxy"]["url"]
        code1, _ = _proxy_https_request(
            url, ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert code1 == 200

        # Narrow allowed_domains via Config object reload -> reject api.anthropic.com.
        cfg2 = parse_config(
            {
                "state_dir": str(state_dir),
                "proxy": {"allowed_domains": {"claude": ["claude.ai"]}},
                "clients": [{"name": "sbx", "key": PROXY_KEY, "role": "runner"}],
                "accounts": [
                    {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}
                ],
            }
        )
        eng.reload(cfg2)
        code2, _ = _proxy_https_request(
            url, ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert code2 == 403
    finally:
        daemon.stop()
        eng.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)


def _runner_cfg(tmp_path: Path, key: str) -> Any:
    return parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "clients": [{"name": "runner1", "key": key, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}
            ],
        }
    )


def test_sse_stream_closes_on_key_rotation(tmp_path: Path) -> None:
    """Rotating a client's bearer key closes its open SSE stream."""
    clock = _FakeClock()
    eng = PoolEngine(
        _runner_cfg(tmp_path, RUNNER_KEY),
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock),
    )
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    daemon.start()
    try:
        reader, _ = _open_sse_reader(daemon, RUNNER_KEY)
        eng.reload(_runner_cfg(tmp_path, ALT_RUNNER_KEY))
        reader.join(timeout=10.0)
        assert not reader.is_alive()
    finally:
        daemon.stop()
        eng.close()


def test_acquire_rejects_mid_request_key_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key rotated during acquire returns 401 and commits no lease."""
    clock = _FakeClock()
    eng = PoolEngine(
        _runner_cfg(tmp_path, ALT_RUNNER_KEY),
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock),
    )
    fakes = _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    daemon.start()
    try:
        entered = threading.Event()
        release = threading.Event()
        orig_issue = fakes["cl-1"].issue_credential

        def _slow_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
            entered.set()
            release.wait(timeout=5.0)
            return orig_issue(ctx)

        monkeypatch.setattr(fakes["cl-1"], "issue_credential", _slow_issue)
        holder: list[tuple[int, dict[str, Any]]] = []
        t_acq = threading.Thread(
            target=lambda: holder.append(
                _http_json(
                    daemon.base_url,
                    "POST",
                    "/v1/leases/acquire",
                    key=ALT_RUNNER_KEY,
                    body={"lease_id": "mid-rot", "provider": "claude", "lane": "long"},
                )
            )
        )
        t_acq.start()
        assert entered.wait(timeout=3.0)
        eng.reload(_runner_cfg(tmp_path, RUNNER_KEY))
        release.set()
        t_acq.join(timeout=3.0)
        assert holder == [(401, {"error": "unauthorized"})]
        assert not eng.active_leases()
        out = eng.acquire(
            "runner1",
            "direct-check",
            AcquireRequest("claude", "long", "runner1"),
            client_key=ALT_RUNNER_KEY,
        )
        assert not out.ok and out.error == "unauthorized"
    finally:
        daemon.stop()
        eng.close()


@pytest.mark.parametrize("mode", ["rotated", "reassigned"])
def test_sync_rejects_mid_request_key_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    clock = _FakeClock()
    eng = PoolEngine(
        _runner_cfg(tmp_path, ALT_RUNNER_KEY),
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock),
    )
    daemon = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    daemon.start()
    sync = eng.sync
    reloaded = (
        _runner_cfg(tmp_path, RUNNER_KEY)
        if mode == "rotated"
        else parse_config(
            {
                "state_dir": str(tmp_path / "state"),
                "clients": [
                    {
                        "name": "runner2",
                        "key": ALT_RUNNER_KEY,
                        "role": "runner",
                    }
                ],
                "accounts": [
                    {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}
                ],
            }
        )
    )

    def change_then_sync(name: str, items: Sequence[SyncItem]) -> list[SyncEntry]:
        eng.reload(reloaded)
        return sync(name, items)

    monkeypatch.setattr(eng, "sync", change_then_sync)
    try:
        got = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/sync",
            key=ALT_RUNNER_KEY,
            body={"leases": [{"lease_token": "any"}]},
        )
        assert got == (401, {"error": "unauthorized"})
    finally:
        daemon.stop()
        eng.close()


def test_stop_clears_waker_and_boot_rollback_closes_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    cfg_file = _write_proxy_client_config(tmp_path, "")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    daemon.start()
    try:
        assert eng.tunnel_waker is not None
        assert daemon.proxy_address is not None
    finally:
        daemon.stop()
    assert eng.tunnel_waker is None
    assert daemon.proxy_address is None
    assert daemon._proxy_counts() == ({}, {})
    summary = daemon._status_summary()
    assert summary["proxy_address"] is None
    assert summary["active_proxy_connections"] == 0

    failing = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    monkeypatch.setattr(
        eng.config_store,
        "add_proxy",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        failing.start()
    assert failing.hub._closed is True
    assert failing.hub.publish not in eng.subscribers
    assert failing.hub.reconcile_config not in eng.config_listeners
    eng.close()
