"""End-to-end tests for CLIProxyDaemon: control plane, SSE, proxy, mgmt, CLI."""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import socket
import ssl
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from test_daemon_pool import SIGN_KEY
from test_daemon_pool import FakeClock as _FakeClock
from test_daemon_pool import _install_fakes as _install_fake_adapters

from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import (
    CLIProxyDaemon,
    DaemonOptions,
    HttpServerLimits,
    PoolEngine,
    PoolOptions,
)
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer
from cliproxycli.proxy.server import ProxyServerOptions

RUNNER_KEY = "runner-secret-key-0123456789"
PROXY_KEY = "proxy-secret-key-01234567890"
USAGE_KEY = "usage-secret-key-01234567890"
ADMIN_KEY = "admin-secret-key-01234567890"
MGMT_KEY = "management-secret-0123456789"


def _http_raw(
    base_url: str,
    method: str,
    path: str,
    *,
    key: str | None = None,
    data: bytes | None = None,
) -> tuple[int, str, bytes]:
    headers: dict[str, str] = {}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{base_url}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    key: str | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode() if body is not None else None
    code, _, raw = _http_raw(base_url, method, path, key=key, data=data)
    return code, json.loads(raw.decode())


def _proxy_https_request(
    proxy_url: str,
    ca_cert: str,
    host: str,
    path: str,
    *,
    auth_header: str = "Bearer cliproxycli-placeholder-claude-token",
) -> tuple[int, bytes]:
    parsed = urlsplit(proxy_url)
    assert parsed.hostname and parsed.port and parsed.username and parsed.password
    raw_auth = base64.b64encode(
        f"{parsed.username}:{parsed.password}".encode()
    ).decode()
    sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5.0)
    try:
        sock.sendall(
            f"CONNECT {host}:443 HTTP/1.1\r\n"
            f"Host: {host}:443\r\n"
            f"Proxy-Authorization: Basic {raw_auth}\r\n\r\n".encode()
        )
        banner = b""
        while b"\r\n\r\n" not in banner:
            chunk = sock.recv(4096)
            if not chunk:
                break
            banner += chunk
        status_line = banner.split(b"\r\n", 1)[0].decode()
        connect_code = int(status_line.split()[1])
        if connect_code != 200:
            return connect_code, banner.split(b"\r\n\r\n", 1)[-1]
        ctx = ssl.create_default_context(cafile=ca_cert)
        tls_sock = ctx.wrap_socket(sock, server_hostname=host)
        try:
            tls_sock.sendall(
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}\r\n"
                f"Authorization: {auth_header}\r\n"
                f"Connection: close\r\n\r\n".encode()
            )
            resp = b""
            while True:
                chunk = tls_sock.recv(4096)
                if not chunk:
                    break
                resp += chunk
            head, _, body = resp.partition(b"\r\n\r\n")
            code = int(head.split(b"\r\n", 1)[0].decode().split()[1])
            return code, body
        finally:
            tls_sock.close()
    finally:
        sock.close()


def _start_fake_upstream(
    ca: CertificateAuthority,
    upstream_seen: list[dict[str, str]],
    upstream_status: list[int],
    host: str = "api.anthropic.com",
) -> tuple[asyncio.AbstractEventLoop, threading.Thread, int]:
    async def _handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            lines = raw.decode().split("\r\n")
            hdrs: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    hdrs[k.lower().strip()] = v.strip()
            upstream_seen.append(hdrs)
            code = upstream_status[0]
            extra = "Retry-After: 90\r\n" if code == 429 else ""
            body = json.dumps(
                {"ok": code == 200, "auth": hdrs.get("authorization")}
            ).encode()
            writer.write(
                f"HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\n"
                f"{extra}Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n".encode() + body
            )
            await writer.drain()
        finally:
            writer.close()

    up_loop = asyncio.new_event_loop()
    up_ready = threading.Event()
    up_port_holder: list[int] = []

    def _run() -> None:
        asyncio.set_event_loop(up_loop)
        srv_ctx = ca.ssl_context_for_host(host)
        srv = up_loop.run_until_complete(
            asyncio.start_server(_handler, "127.0.0.1", 0, ssl=srv_ctx)
        )
        up_port_holder.append(srv.sockets[0].getsockname()[1])
        up_ready.set()
        up_loop.run_forever()
        srv.close()
        up_loop.run_until_complete(srv.wait_closed())
        up_loop.close()

    up_thread = threading.Thread(target=_run, daemon=True)
    up_thread.start()
    assert up_ready.wait(timeout=5.0)
    return up_loop, up_thread, up_port_holder[0]


def _open_sse_reader(
    daemon: CLIProxyDaemon, key: str, last: str | None = None
) -> tuple[threading.Thread, list[str]]:
    """Collect event lines until the stream closes or a line contains `last`."""
    assert daemon.control_address is not None
    host, port = daemon.control_address
    connected = threading.Event()
    lines: list[str] = []

    def _read() -> None:
        conn = http.client.HTTPConnection(host, port, timeout=60.0)
        try:
            conn.request(
                "GET", "/v1/leases/events", headers={"Authorization": f"Bearer {key}"}
            )
            resp = conn.getresponse()
            while raw := resp.readline():
                lines.append(raw.decode())
                if "event: connected" in lines[-1]:
                    connected.set()
                if last is not None and last in lines[-1]:
                    break
        finally:
            conn.close()

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    assert connected.wait(timeout=10.0)
    return reader, lines


def _write_proxy_client_config(
    tmp_path: Path, proxy: str, extra_account: str = ""
) -> Path:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n[proxy]\n{proxy}\n'
        f'[management]\nlisten = "127.0.0.1"\nkey = "{MGMT_KEY}"\n'
        f'[[clients]]\nname = "sbx"\nkey = "{PROXY_KEY}"\n'
        'role = "runner"\n'
        '[[accounts]]\nid = "cl-1"\nprovider = "claude"\n'
        f'home = "{tmp_path / "h1"}"\n{extra_account}',
        encoding="utf-8",
    )
    return cfg_file


def _upstream_dialer(ca: CertificateAuthority, up_port: int) -> UpstreamDialer:
    """Return a dialer that connects every host to the fake upstream."""

    async def _dial(
        host: str, _port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        c_ctx = ssl.create_default_context(cafile=ca.cert_path)
        return await asyncio.open_connection(
            "127.0.0.1", up_port, ssl=c_ctx, server_hostname=host
        )

    return _dial


def _check_control_and_auth(base: str, mgmt: str) -> tuple[dict[str, Any], str]:
    assert _http_json(base, "GET", "/v1/usage")[0] == 401
    assert _http_json(base, "GET", "/v1/usage", key=MGMT_KEY)[0] == 401
    assert _http_json(base, "GET", "/v1/usage", key=USAGE_KEY)[0] == 200
    assert _http_json(base, "GET", "/v1/ca.pem")[0] == 401
    assert _http_json(base, "GET", "/v1/ca.pem", key=MGMT_KEY)[0] == 401
    ca_code, ca_ct, ca_bytes = _http_raw(base, "GET", "/v1/ca.pem", key=PROXY_KEY)
    assert ca_code == 200 and "application/x-pem-file" in ca_ct
    ca_pem = ca_bytes.decode("utf-8")
    assert "-----BEGIN CERTIFICATE-----" in ca_pem and "PRIVATE KEY" not in ca_pem
    assert (
        _http_json(base, "POST", "/v1/leases/acquire", key=USAGE_KEY, body={})[0] == 403
    )
    assert _http_json(base, "GET", "/v1/leases/acquire", key=RUNNER_KEY) == (
        405,
        {"error": "method_not_allowed"},
    )
    # Management routes stay strictly off the client-facing control plane.
    for key in (ADMIN_KEY, MGMT_KEY):
        assert _http_json(base, "GET", "/v1/management/status", key=key)[0] == 404
    big_code, _, big_raw = _http_raw(
        base,
        "POST",
        "/v1/leases/acquire",
        key=RUNNER_KEY,
        data=b"{" + b"a" * 300_000 + b"}",
    )
    assert big_code == 413 and json.loads(big_raw) == {"error": "payload_too_large"}
    assert _http_json(mgmt, "GET", "/v1/management/status", key=ADMIN_KEY)[0] == 401
    st_code, st_body = _http_json(mgmt, "GET", "/v1/management/status", key=MGMT_KEY)
    assert st_code == 200 and st_body["proxy_address"] is not None

    code, cx_acq = _http_json(
        base,
        "POST",
        "/v1/leases/acquire",
        key=RUNNER_KEY,
        body={"lease_id": "cx-s1", "provider": "codex", "lane": "long"},
    )
    assert code == 200 and cx_acq["proxy"]["url"]
    assert (
        _http_json(
            base,
            "POST",
            "/codex/cx-s1/oauth/token",
            body={"grant_type": "refresh_token", "refresh_token": "anything"},
        )[0]
        == 404
    )
    return cx_acq, ca_pem


def _check_sse_and_revoke(daemon: CLIProxyDaemon, mgmt: str) -> None:
    reader, lines = _open_sse_reader(daemon, PROXY_KEY, "event: restart_required")

    for endpoint in (
        "/v1/management/leases",
        "/v1/management/clients",
        "/v1/management/usage",
    ):
        mc, mb = _http_json(mgmt, "GET", endpoint, key=MGMT_KEY)
        assert mc == 200
        dumped = json.dumps(mb)
        for secret in (
            RUNNER_KEY,
            PROXY_KEY,
            ADMIN_KEY,
            MGMT_KEY,
            "real-cl-1-v1",
            "real-cx-1-v2",
        ):
            assert secret not in dumped

    rvc, rvb = _http_json(
        mgmt, "POST", "/v1/management/revoke/client/sandbox1", key=MGMT_KEY
    )
    assert rvc == 200 and rvb["revoked_leases"] == 1
    reader.join(timeout=10.0)
    assert "event: restart_required" in lines[-1]


def _check_proxy_sse_and_management(
    daemon: CLIProxyDaemon,
    cx_acq: dict[str, Any],
    remote_ca: tuple[Path, str],
    upstream: tuple[list[dict[str, str]], list[int]],
) -> None:
    base = daemon.base_url
    mgmt = daemon.management_url
    assert mgmt is not None
    remote_ca_file, fetched_ca_pem = remote_ca
    upstream_seen, upstream_status = upstream

    pcode, pacq = _http_json(
        base,
        "POST",
        "/v1/leases/acquire",
        key=PROXY_KEY,
        body={"lease_id": "px-s1", "provider": "claude", "lane": "long"},
    )
    assert pcode == 200 and "proxy_mode" not in pacq
    assert "real-cl-1-v1" not in json.dumps(pacq)
    assert "PRIVATE KEY" not in json.dumps(pacq)
    assert pacq["proxy"]["ca_pem"] == fetched_ca_pem == daemon.ca_cert_pem
    proxy_url = pacq["proxy"]["url"]
    # Simulate remote Machine B trusting only the PEM delivered over the control plane.
    remote_ca_file.write_text(pacq["proxy"]["ca_pem"], encoding="utf-8")
    ca_cert_path = str(remote_ca_file)

    hcode, hbody = _proxy_https_request(
        proxy_url, ca_cert_path, "api.anthropic.com", "/v1/messages"
    )
    assert hcode == 200
    assert json.loads(hbody)["auth"] == "Bearer real-cl-1-v1"
    assert upstream_seen[-1]["authorization"] == "Bearer real-cl-1-v1"

    upstream_status[0] = 429
    assert (
        _proxy_https_request(
            proxy_url, ca_cert_path, "api.anthropic.com", "/v1/messages"
        )[0]
        == 429
    )
    _, usage_body = _http_json(base, "GET", "/v1/usage", key=USAGE_KEY)
    cl_entry = next(a for a in usage_body["accounts"] if a["id"] == "cl-1")
    assert cl_entry["cooldown_until"] is not None

    _check_sse_and_revoke(daemon, mgmt)

    upstream_status[0] = 200
    assert (
        _proxy_https_request(
            proxy_url, ca_cert_path, "api.anthropic.com", "/v1/messages"
        )[0]
        == 407
    )
    _check_admin_and_lifecycle(base, mgmt, cx_acq)


def _check_admin_and_lifecycle(base: str, mgmt: str, cx_acq: dict[str, Any]) -> None:
    refc, refb = _http_json(
        mgmt, "POST", "/v1/management/accounts/cl-1/refresh", key=MGMT_KEY
    )
    assert refc == 200 and refb["health"] == "healthy"
    relc, relb = _http_json(mgmt, "POST", "/v1/management/reload", key=MGMT_KEY)
    assert relc == 200 and relb["status"] == "ok"

    sc, sb = _http_json(
        base,
        "POST",
        "/v1/leases/sync",
        key=RUNNER_KEY,
        body={"leases": [{"lease_token": cx_acq["lease_token"]}]},
    )
    assert sc == 200 and sb["results"][0]["status"] == "ok"
    rpc, rpb = _http_json(
        base,
        "POST",
        "/v1/leases/cx-s1/report",
        key=RUNNER_KEY,
        body={
            "lease_epoch": cx_acq["lease_epoch"],
            "five_hour": {"used_fraction": 0.2},
        },
    )
    assert rpc == 200 and rpb["status"] == "accepted"
    assert (
        _http_json(
            mgmt, "POST", "/v1/management/revoke/lease/runner1/cx-s1", key=MGMT_KEY
        )[0]
        == 200
    )
    assert (
        _http_json(
            base,
            "POST",
            "/v1/leases/cx-s1/release",
            key=RUNNER_KEY,
            body={"lease_epoch": cx_acq["lease_epoch"]},
        )[1]["status"]
        == "stale_ignored"
    )
    assert (
        _http_json(mgmt, "POST", "/v1/management/revoke/account/cl-1", key=MGMT_KEY)[0]
        == 200
    )


def test_daemon_control_proxy_management_and_sse_end_to_end(tmp_path: Path) -> None:
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f"""
listen = "127.0.0.1"
port = 8731
state_dir = "{state_dir}"

[proxy]
listen = "127.0.0.1"
port = 8732
upstream_cooldown_s = 120

[management]
listen = "127.0.0.1"
port = 8733
key = "{MGMT_KEY}"

[[clients]]
name = "runner1"
key = "{RUNNER_KEY}"
role = "runner"

[[clients]]
name = "sandbox1"
key = "{PROXY_KEY}"
role = "runner"

[[clients]]
name = "metrics1"
key = "{USAGE_KEY}"
role = "usage"

[[clients]]
name = "admin1"
key = "{ADMIN_KEY}"
role = "admin"

[[accounts]]
id = "cl-1"
provider = "claude"
home = "{tmp_path / 'cl-1'}"

[[accounts]]
id = "cx-1"
provider = "codex"
home = "{tmp_path / 'cx-1'}"
""",
        encoding="utf-8",
    )

    ca = CertificateAuthority.ensure(state_dir)
    upstream_seen: list[dict[str, str]] = []
    upstream_status = [200]
    up_loop, up_thread, up_port = _start_fake_upstream(
        ca, upstream_seen, upstream_status
    )

    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    engine = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(engine, clock)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0,
            proxy_port=0,
            management_port=0,
            proxy_ca=ca,
            proxy_options=ProxyServerOptions(
                upstream_dialer=_upstream_dialer(ca, up_port), clock=clock
            ),
            http_limits=HttpServerLimits(sse_heartbeat_s=0.5),
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        assert daemon.management_url is not None
        assert daemon.proxy_address is not None
        cx_acq, ca_pem = _check_control_and_auth(daemon.base_url, daemon.management_url)
        _check_proxy_sse_and_management(
            daemon,
            cx_acq,
            (tmp_path / "remote-machine-b-ca.pem", ca_pem),
            (upstream_seen, upstream_status),
        )
        # Removed direct-mode Codex refresh proxy route returns 404.
        st_removed, _ = _http_json(
            daemon.base_url,
            "POST",
            f"/codex/{cx_acq['lease_id']}/oauth/token",
            body={"grant_type": "refresh_token", "refresh_token": "rt"},
        )
        assert st_removed == 404
    finally:
        daemon.stop()
        engine.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)
