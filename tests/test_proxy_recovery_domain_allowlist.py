"""Regression tests for per-lease provider domain allowlisting during recovery."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.model import Provider, QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import (
    OK,
    AccountMeta,
    IssuedCredential,
    LeaseContext,
    Outcome,
)
from cliproxycli.providers.normalize import (
    build_claude_placeholder_payload,
    build_codex_placeholder_payload,
)
from cliproxycli.proxy import server as proxy_server
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer
from cliproxycli.proxy.server import ProxyServerOptions
from cliproxycli.proxy.types import ProxyLeaseRecovering

_LOCAL = "127.0.0.1"
_SIGN_KEY = b"0123456789abcdef0123456789abcdef"
_PROXY_KEY = "proxy-secret-key-01234567890"


class _FakeClock:
    def __init__(self, now: float = 1_750_000_000.0) -> None:
        self.t = now

    def __call__(self) -> float:
        return self.t


@dataclass
class _FakeAdapter:
    account_id: str
    provider: Provider
    home: str
    clock: _FakeClock

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        del force
        return UsageSnapshot(
            self.account_id,
            self.provider,
            "healthy",
            self.clock(),
            QuotaWindows(WindowUsage(0.1, self.clock() + 3600.0)),
        )

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        del ctx
        access = f"real-{self.account_id}-v1"
        exp = self.clock() + 3600.0
        if self.provider == "codex":
            payload: dict[str, Any] = build_codex_placeholder_payload(
                chatgpt_account_id=f"chatgpt-{self.account_id}",
                email=f"{self.account_id}@example.test",
                now=self.clock(),
            )
            return IssuedCredential(
                provider=self.provider,
                account_id=self.account_id,
                payload=payload,
                sha=f"sha-{self.account_id}",
                expires_at=exp,
                email=f"{self.account_id}@example.test",
                chatgpt_account_id=f"chatgpt-{self.account_id}",
                access_token=access,
            )
        payload = build_claude_placeholder_payload(
            {"accountUuid": f"uuid-{self.account_id}"},
            now=self.clock(),
        )
        return IssuedCredential(
            provider=self.provider,
            account_id=self.account_id,
            payload=payload,
            sha=f"sha-{self.account_id}",
            expires_at=exp,
            email=f"{self.account_id}@example.test",
            access_token=access,
        )

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        del model, group
        return OK, self.read_usage(), None

    def metadata(self) -> AccountMeta:
        return AccountMeta(email=f"{self.account_id}@example.test")

    def group_disabled(self, group: str) -> bool:
        del group
        return False

    def update_config(self, cfg: Config) -> None:
        del cfg


def _cfg(
    state_dir: Path,
    *,
    max_concurrent_connections: int | None = None,
    allowed_providers: list[str] | None = None,
) -> Config:
    box: dict[str, Any] = {
        "name": "box-1",
        "key": _PROXY_KEY,
        "role": "runner",
    }
    if max_concurrent_connections is not None:
        box["max_concurrent_connections"] = max_concurrent_connections
    if allowed_providers is not None:
        box["allowed_providers"] = allowed_providers
    return parse_config(
        {
            "state_dir": str(state_dir),
            "clients": [box],
            "accounts": [
                {"id": "cl-1", "provider": "claude"},
                {"id": "cx-1", "provider": "codex"},
            ],
        }
    )


def _install_adapters(engine: PoolEngine, clock: _FakeClock) -> None:
    for aid, acct in engine.accounts.items():
        engine.adapters[aid] = _FakeAdapter(aid, acct.spec.provider, acct.home, clock)


def _http_json(
    base_url: str, path: str, body: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {_PROXY_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode())


def _acquire(daemon: CLIProxyDaemon, lease_id: str, provider: str) -> dict[str, Any]:
    code, body = _http_json(
        daemon.base_url,
        "/v1/leases/acquire",
        {"lease_id": lease_id, "provider": provider, "lane": "long"},
    )
    assert code == 200 and "proxy" in body
    return body


def _sync(daemon: CLIProxyDaemon, lease_token: str) -> None:
    code, body = _http_json(
        daemon.base_url,
        "/v1/leases/sync",
        {"leases": [{"lease_token": lease_token}]},
    )
    assert code == 200 and body["results"][0]["status"] == "ok"


def _replace_port(proxy_url: str, port: int) -> str:
    parsed = urlsplit(proxy_url)
    return f"http://{parsed.username}:{parsed.password}@{parsed.hostname}:{port}"


def _write_ca(tmp_path: Path, acq: dict[str, Any]) -> str:
    ca_file = tmp_path / "proxy-ca.pem"
    ca_file.write_text(acq["proxy"]["ca_pem"], encoding="utf-8")
    return str(ca_file)


def _proxy_https_request(
    proxy_url: str, ca_cert: str, host: str, path: str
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
        connect_code = int(banner.split(b"\r\n", 1)[0].decode().split()[1])
        if connect_code != 200:
            return connect_code, banner.split(b"\r\n\r\n", 1)[-1]
        ctx = ssl.create_default_context(cafile=ca_cert)
        tls_sock = ctx.wrap_socket(sock, server_hostname=host)
        try:
            tls_sock.sendall(
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}\r\n"
                "Authorization: Bearer cliproxycli-placeholder-token\r\n"
                "Connection: close\r\n\r\n".encode()
            )
            resp = b""
            while chunk := tls_sock.recv(4096):
                resp += chunk
            head, _, body = resp.partition(b"\r\n\r\n")
            return int(head.split(b"\r\n", 1)[0].decode().split()[1]), body
        finally:
            tls_sock.close()
    finally:
        sock.close()


@contextmanager
def _upstream(tmp_path: Path, hosts: tuple[str, ...]) -> Generator[UpstreamDialer]:
    up_ca = CertificateAuthority.ensure(tmp_path / "upstream-ca")
    loop = asyncio.new_event_loop()
    ports: dict[str, int] = {}
    ready = threading.Event()

    async def _handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            headers: dict[str, str] = {}
            for line in raw.decode("latin-1").split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            body = json.dumps({"auth": headers.get("authorization", "")}).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + body
            )
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        servers: list[asyncio.Server] = []

        async def _boot() -> None:
            for host in hosts:
                tls = await up_ca.get_ssl_context(host)
                srv = await asyncio.start_server(_handle, _LOCAL, 0, ssl=tls)
                servers.append(srv)
                ports[host] = srv.sockets[0].getsockname()[1]
            ready.set()

        loop.run_until_complete(_boot())
        try:
            loop.run_forever()
        finally:
            for srv in servers:
                srv.close()
            loop.run_until_complete(
                asyncio.gather(*(srv.wait_closed() for srv in servers))
            )
            loop.close()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    client_ctx = ssl.create_default_context(cafile=up_ca.cert_path)
    client_ctx.set_alpn_protocols(["http/1.1"])

    async def _dial(
        host: str, _port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        return await asyncio.open_connection(
            _LOCAL, ports[host], ssl=client_ctx, server_hostname=host
        )

    try:
        yield _dial
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)


@contextmanager
def _daemon(
    cfg: Config,
    clock: _FakeClock,
    dial: UpstreamDialer,
    *,
    polled: bool = True,
) -> Generator[CLIProxyDaemon]:
    engine = PoolEngine(cfg, options=PoolOptions(_SIGN_KEY, clock=clock))
    _install_adapters(engine, clock)
    if polled:
        engine.tick()
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen=_LOCAL,
            port=0,
            proxy_listen=_LOCAL,
            proxy_port=0,
            start_pool=False,
            proxy_options=ProxyServerOptions(upstream_dialer=dial, clock=clock),
        ),
    )
    daemon.start()
    try:
        yield daemon
    finally:
        daemon.stop()


def test_resolve_proxy_lease_includes_provider_while_recovering(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path, ("api.anthropic.com", "api.openai.com")) as dial:
        with _daemon(cfg, clock, dial) as d1:
            cl = _acquire(d1, "l-cl", "claude")
            cx = _acquire(d1, "l-cx", "codex")

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            cl_res = d2.engine.resolve_proxy_lease("box-1", "l-cl", cl["lease_epoch"])
            cx_res = d2.engine.resolve_proxy_lease("box-1", "l-cx", cx["lease_epoch"])
            assert isinstance(cl_res, ProxyLeaseRecovering)
            assert cl_res.provider == "claude"
            assert cl_res.remaining_s > 0.0
            assert isinstance(cx_res, ProxyLeaseRecovering)
            assert cx_res.provider == "codex"
            assert cx_res.remaining_s > 0.0


def test_recovering_lease_rejects_other_provider_domains_without_holding_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state", max_concurrent_connections=1)
    with _upstream(tmp_path, ("api.anthropic.com", "api.openai.com")) as dial:
        with _daemon(cfg, clock, dial) as d1:
            cl = _acquire(d1, "l-cl", "claude")
            cx = _acquire(d1, "l-cx", "codex")
            ca_path = _write_ca(tmp_path, cl)

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None and d2._proxy is not None
            port = d2.proxy_address[1]
            cl_url = _replace_port(cl["proxy"]["url"], port)
            cx_url = _replace_port(cx["proxy"]["url"], port)
            registry = d2._proxy.registry

            for url, disallowed_host in (
                (cl_url, "api.openai.com"),
                (cl_url, "chatgpt.com"),
                (cx_url, "api.anthropic.com"),
            ):
                t0 = time.monotonic()
                code, body = _proxy_https_request(
                    url, ca_path, disallowed_host, "/v1/messages"
                )
                assert code == 403 and time.monotonic() - t0 < 1.0
                assert json.loads(body)["error"] == "domain_not_allowed"
                assert registry.active_counts()[0].get("box-1", 0) == 0

            _sync(d2, cx["lease_token"])
            bad_result: list[tuple[int, bytes, float]] = []

            def _send_disallowed() -> None:
                t0 = time.monotonic()
                code, body = _proxy_https_request(
                    cl_url, ca_path, "api.openai.com", "/v1/responses"
                )
                bad_result.append((code, body, time.monotonic() - t0))

            bad_thread = threading.Thread(target=_send_disallowed)
            bad_thread.start()
            time.sleep(0.1)
            good_code, good_body = _proxy_https_request(
                cx_url, ca_path, "api.openai.com", "/v1/responses"
            )
            bad_thread.join(timeout=2.0)
            assert not bad_thread.is_alive()
            assert good_code == 200
            assert json.loads(good_body)["auth"] == "Bearer real-cx-1-v1"
            assert len(bad_result) == 1
            bad_code, bad_body, bad_elapsed = bad_result[0]
            assert bad_code == 403 and bad_elapsed < 1.0
            assert json.loads(bad_body)["error"] == "domain_not_allowed"


def test_grace_period_recovering_lease_allows_only_its_own_provider_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    cfg_before = _cfg(state_dir, max_concurrent_connections=1)
    cfg_after = _cfg(
        state_dir, max_concurrent_connections=1, allowed_providers=["codex"]
    )
    with _upstream(tmp_path, ("api.anthropic.com", "api.openai.com")) as dial:
        with _daemon(cfg_before, clock, dial) as d1:
            cl = _acquire(d1, "l-grace", "claude")
            ca_path = _write_ca(tmp_path, cl)

        clock.t += 1.0
        with _daemon(cfg_after, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            cl_url = _replace_port(cl["proxy"]["url"], d2.proxy_address[1])

            t0 = time.monotonic()
            bad_code, bad_body = _proxy_https_request(
                cl_url, ca_path, "api.openai.com", "/v1/responses"
            )
            assert bad_code == 403 and time.monotonic() - t0 < 1.0
            assert json.loads(bad_body)["error"] == "domain_not_allowed"

            warmer = threading.Thread(
                target=lambda: (time.sleep(0.15), d2.engine.tick())
            )
            warmer.start()
            try:
                ok_code, ok_body = _proxy_https_request(
                    cl_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
            finally:
                warmer.join(timeout=5.0)
            assert ok_code == 200
            assert json.loads(ok_body)["auth"] == "Bearer real-cl-1-v1"
