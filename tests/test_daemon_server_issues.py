"""Regression tests for daemon HTTP, SSE, proxy, and reload issues (#40-#56)."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from test_config import reload_store
from test_daemon_server import (
    MGMT_KEY,
    PROXY_KEY,
    RUNNER_KEY,
    SIGN_KEY,
    USAGE_KEY,
    _FakeClock,
    _http_json,
    _install_fake_adapters,
    _proxy_https_request,
    _start_fake_upstream,
    _upstream_dialer,
    _write_proxy_client_config,
)

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.codec import format_acquire, resolve_proxy_host
from cliproxycli.model import AcquireRequest
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import ProxyServerOptions


def test_wildcard_proxy_bind_uses_request_host_never_wildcard(tmp_path: Path) -> None:
    """#40: wildcard 0.0.0.0 / :: listeners substitute request Host, not wildcard."""
    assert resolve_proxy_host("0.0.0.0", "10.0.0.5") == "10.0.0.5"
    assert resolve_proxy_host("0.0.0.0", "cred-host.internal") == "cred-host.internal"
    assert resolve_proxy_host("0.0.0.0", "0.0.0.0") is None
    assert resolve_proxy_host("0.0.0.0", None) is None
    assert resolve_proxy_host("0.0.0.0", "fd00::1") is None
    assert resolve_proxy_host("::", "fd00::1") == "fd00::1"
    assert resolve_proxy_host("::", "[fd00::1]") == "fd00::1"
    assert resolve_proxy_host("::", "10.0.0.5") is None
    assert resolve_proxy_host("::", "::") is None
    assert resolve_proxy_host("127.0.0.1", "10.0.0.5") == "127.0.0.1"

    clock = _FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "proxy": {"listen": "0.0.0.0", "port": 8732},
            "clients": [{"name": "sbx", "key": PROXY_KEY, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")}
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)

    # Direct format_acquire with wildcard and no request_host omits host/url.
    acq = eng.acquire("sbx", "l0", AcquireRequest("claude", "long", "sbx"))
    code, doc = format_acquire(acq, proxy_address=("0.0.0.0", 8732))
    assert code == 200 and doc["proxy"]["port"] == 8732
    assert "host" not in doc["proxy"] and "url" not in doc["proxy"]

    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0,
            proxy_listen="0.0.0.0",
            proxy_port=0,
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        assert daemon.control_address is not None
        assert daemon.proxy_address is not None
        assert daemon.proxy_address[0] == "0.0.0.0"
        host, port = daemon.control_address
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        try:
            body = json.dumps(
                {"lease_id": "px-wild", "provider": "claude", "lane": "long"}
            ).encode()
            conn.request(
                "POST",
                "/v1/leases/acquire",
                body=body,
                headers={
                    "Host": f"10.20.30.40:{port}",
                    "Authorization": f"Bearer {PROXY_KEY}",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert data["proxy"]["host"] == "10.20.30.40"
            parsed = urlsplit(data["proxy"]["url"])
            assert parsed.hostname == "10.20.30.40"
            assert parsed.port == daemon.proxy_address[1]
        finally:
            conn.close()
    finally:
        daemon.stop()
        eng.close()


def test_failed_adapter_reload_does_not_relax_proxy_domains(tmp_path: Path) -> None:
    """#42: proxy must not adopt ConfigStore changes when pool adapter install fails."""
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    ca = CertificateAuthority.ensure(state_dir)
    upstream_seen: list[dict[str, str]] = []
    up_loop, up_thread, up_port = _start_fake_upstream(ca, upstream_seen, [200])

    dialer = _upstream_dialer(ca, up_port)
    cfg_file = _write_proxy_client_config(
        tmp_path, 'allowed_domains = { claude = ["claude.ai"] }'
    )
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0,
            proxy_port=0,
            management_port=0,
            proxy_ca=ca,
            proxy_options=ProxyServerOptions(upstream_dialer=dialer, clock=clock),
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        assert daemon.management_url is not None
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={"lease_id": "p1", "provider": "claude", "lane": "long"},
        )
        assert ac == 200
        url = body["proxy"]["url"]
        assert (
            _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/messages"
            )[0]
            == 403
        )

        # Write a config that relaxes allowed_domains AND fails adapter install.
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("file", encoding="utf-8")
        _write_proxy_client_config(
            tmp_path,
            'allowed_domains = { claude = ["api.anthropic.com", "claude.ai"] }',
            f'[[accounts]]\nid = "cl-bad"\nprovider = "claude"\nhome = "{blocker}"\n',
        )
        rc, _ = _http_json(
            daemon.management_url, "POST", "/v1/management/reload", key=MGMT_KEY
        )
        assert rc == 500
        assert (
            _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/messages"
            )[0]
            == 403
        )
    finally:
        daemon.stop()
        eng.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)


def test_concurrent_store_reloads_never_regress_to_older_config(
    tmp_path: Path,
) -> None:
    """#44: coalesced concurrent reloads must leave engine on newest config (v3)."""
    cfg_file = tmp_path / "config.toml"

    def _write(ttl: int) -> None:
        cfg_file.write_text(
            f'state_dir = "{tmp_path / "state"}"\nusage_ttl_s = {ttl}\n',
            encoding="utf-8",
        )

    _write(100)
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY))

    v2_entered = threading.Event()
    release_v2 = threading.Event()

    def _slow_listener(_old: Any, new: Any) -> None:
        if new.usage_ttl_s == 200.0:
            v2_entered.set()
            release_v2.wait(timeout=5.0)

    eng.subscribe_config(_slow_listener)
    try:
        # Hold drain in v2 while v3 is written and reloaded concurrently.
        _write(200)
        t_hold = threading.Thread(target=reload_store, args=(store,))
        t_hold.start()
        assert v2_entered.wait(timeout=3.0)

        # Thread A reloads v2-equivalent or v250 while Thread B writes v300.
        _write(250)
        errs: list[Exception] = []

        def _reload() -> None:
            try:
                eng.reload()
            except Exception as err:
                errs.append(err)

        t_a = threading.Thread(target=_reload)
        t_a.start()
        time.sleep(0.05)
        _write(300)
        t_b = threading.Thread(target=_reload)
        t_b.start()
        time.sleep(0.05)
        release_v2.set()

        t_hold.join(timeout=5.0)
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        assert not errs
        assert store.current.usage_ttl_s == 300.0
        assert eng.config.usage_ttl_s == 300.0
    finally:
        eng.close()


def test_usage_endpoint_enforces_client_access_restrictions(tmp_path: Path) -> None:
    """#56: GET /v1/usage filters accounts by provider, groups, and allowed_clients."""
    clock = _FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "management": {"listen": "127.0.0.1", "port": 8733, "key": MGMT_KEY},
            "clients": [
                {
                    "name": "scoped",
                    "key": USAGE_KEY,
                    "role": "usage",
                    "allowed_providers": ["claude"],
                    "allowed_groups": ["team-a"],
                },
                {
                    "name": "other",
                    "key": RUNNER_KEY,
                    "role": "runner",
                },
            ],
            "accounts": [
                {
                    "id": "cl-a",
                    "provider": "claude",
                    "home": str(tmp_path / "h1"),
                    "groups": ["team-a"],
                },
                {
                    "id": "cl-b",
                    "provider": "claude",
                    "home": str(tmp_path / "h2"),
                    "groups": ["team-b"],
                },
                {
                    "id": "cl-other-only",
                    "provider": "claude",
                    "home": str(tmp_path / "h3"),
                    "groups": ["team-a"],
                    "allowed_clients": ["other"],
                },
                {
                    "id": "cx-a",
                    "provider": "codex",
                    "home": str(tmp_path / "h4"),
                    "groups": ["team-a"],
                },
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    daemon.start()
    try:
        assert daemon.management_url is not None
        code, body = _http_json(daemon.base_url, "GET", "/v1/usage", key=USAGE_KEY)
        assert code == 200
        ids = [a["id"] for a in body["accounts"]]
        assert ids == ["cl-a"]
        dumped = json.dumps(body)
        for hidden in ("cl-b", "cl-other-only", "cx-a"):
            assert hidden not in dumped

        mcode, mbody = _http_json(
            daemon.management_url, "GET", "/v1/management/usage", key=MGMT_KEY
        )
        assert mcode == 200
        assert {a["id"] for a in mbody["accounts"]} == {
            "cl-a",
            "cl-b",
            "cl-other-only",
            "cx-a",
        }
    finally:
        daemon.stop()
        eng.close()
