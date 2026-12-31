"""Proxy listener lifecycle tests: bind, start and stop."""

from __future__ import annotations

import asyncio
import socket
import ssl
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import StubLeaseResolver
from _proxy_helpers import (
    CLIENT_KEY,
    HOST,
    SIGNING_KEY,
    client_tls,
    connect_request,
    credential,
    new_lease,
    open_connect,
    proxy_config,
    running_proxy,
    serve_leases,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import (
    CredentialProxyServer,
    ProxyLeaseContext,
    ProxyServerOptions,
)


def _new_proxy(tmp_path: Path) -> CredentialProxyServer:
    return CredentialProxyServer(
        proxy_config(),
        SIGNING_KEY,
        StubLeaseResolver(),
        CertificateAuthority.ensure(tmp_path),
        options=ProxyServerOptions(bind_port=0),
    )


def test_stop_during_start_closes_the_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        proxy = _new_proxy(tmp_path)
        serving, release = asyncio.Event(), asyncio.Event()
        servers: list[asyncio.Server] = []
        start_serving = asyncio.Server.start_serving

        async def pause(server: asyncio.Server) -> None:
            servers.append(server)
            await start_serving(server)
            serving.set()
            await release.wait()

        monkeypatch.setattr(asyncio.Server, "start_serving", pause)
        start = asyncio.create_task(proxy.start())
        await serving.wait()
        await proxy.stop()
        release.set()
        with pytest.raises(RuntimeError, match="stopped"):
            await start
        assert proxy.bound_address is None
        assert [server.sockets for server in servers] == [()]

    asyncio.run(asyncio.wait_for(run(), timeout=2.0))


def test_bound_listener_queues_clients_until_start(tmp_path: Path) -> None:
    async def run() -> None:
        proxy = _new_proxy(tmp_path)
        await proxy.bind()
        try:
            assert proxy.bound_address is None
            assert proxy._server is not None
            addr = proxy._server.sockets[0].getsockname()
            reader, writer = await asyncio.open_connection(*addr)
            writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(reader.read(1), timeout=0.05)
            assert await proxy.start() == addr == proxy.bound_address
            assert (await reader.readline()).split()[1] == b"405"
            writer.close()
        finally:
            await proxy.stop()

    asyncio.run(asyncio.wait_for(run(), timeout=2.0))


async def _stop_on_accept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = _new_proxy(tmp_path)
    real_start = asyncio.start_server
    shutdown: asyncio.Future[asyncio.Task[None]] = (
        asyncio.get_running_loop().create_future()
    )

    async def start(callback: Any, *args: Any, **kwargs: Any) -> asyncio.Server:
        def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> Any:
            shutdown.set_result(asyncio.create_task(proxy.stop()))
            return callback(reader, writer)

        return await real_start(accept, *args, **kwargs)

    monkeypatch.setattr(asyncio, "start_server", start)
    addr = await proxy.start()
    reader, writer = await asyncio.open_connection(*addr)
    try:
        await (await shutdown)
        assert not await reader.read(1)
    finally:
        writer.close()
        await proxy.stop()


def test_stop_closes_client_before_handler_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(asyncio.wait_for(_stop_on_accept(tmp_path, monkeypatch), timeout=2.0))


def _account_config(
    *,
    key: str = CLIENT_KEY,
    domains: tuple[str, ...] = (HOST,),
    **account: Any,
) -> Config:
    return parse_config(
        {
            "proxy": {"allowed_domains": {"claude": list(domains)}},
            "clients": [{"name": "box-1", "key": key}],
            "accounts": [{"id": "cl-1", "provider": "claude", **account}],
        }
    )


@pytest.mark.parametrize(
    ("new_cfg", "stays"),
    [
        (_account_config(cutoff_5h=0.5), True),
        (_account_config(key="client-key-rotated-0123456789"), False),
        (_account_config(domains=("claude.ai",)), False),
        (_account_config(id="cl-2"), False),
    ],
)
def test_new_config_ends_the_tunnels_it_does_not_allow(
    tmp_path: Path, new_cfg: Config, stays: bool
) -> None:
    async def run() -> None:
        async with running_proxy(
            _account_config(),
            serve_leases(new_lease("l1")),
            CertificateAuthority.ensure(tmp_path),
        ) as (proxy, addr):
            reader, writer = await open_connect(addr, HOST, credential("l1"))
            with closing(writer):
                proxy.apply_config(new_cfg)
                if stays:
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(reader.read(1), timeout=0.2)
                else:
                    assert await reader.read(1) == b""

    asyncio.run(asyncio.wait_for(run(), timeout=5.0))


def test_config_change_while_a_tunnel_opens_ends_it(tmp_path: Path) -> None:
    async def run() -> None:
        class Resolver(StubLeaseResolver):
            def resolve_proxy_lease(
                self, client_name: str, lease_id: str, lease_epoch: int
            ) -> ProxyLeaseContext | None:
                proxy.apply_config(replace(proxy.config, clients=()))
                return super().resolve_proxy_lease(client_name, lease_id, lease_epoch)

        resolver = Resolver({("box-1", "l1", 1): new_lease("l1")})
        ca = CertificateAuthority.ensure(tmp_path)
        async with running_proxy(proxy_config(), resolver, ca) as (proxy, addr):
            reader, writer = await asyncio.open_connection(*addr)
            with closing(writer):
                writer.write(connect_request(f"{HOST}:443", credential("l1")))
                assert await reader.read() == b""

    asyncio.run(asyncio.wait_for(run(), timeout=5.0))


def _silent_tls_client(
    addr: tuple[str, int], ca: CertificateAuthority
) -> ssl.SSLSocket:
    sock = socket.create_connection(addr, timeout=5.0)
    sock.sendall(connect_request(f"{HOST}:443", credential("l1")))
    assert b" 200 " in sock.recv(4096)
    return client_tls(ca).wrap_socket(sock, server_hostname=HOST)


def test_stop_does_not_wait_for_a_silent_tls_client(tmp_path: Path) -> None:
    async def run() -> None:
        ca = CertificateAuthority.ensure(tmp_path)
        resolver = serve_leases(new_lease("l1"))
        async with running_proxy(proxy_config(), resolver, ca) as (proxy, addr):
            with await asyncio.to_thread(_silent_tls_client, addr, ca) as client:
                async with asyncio.timeout(2.0):
                    await proxy.stop()
                assert await asyncio.to_thread(client.recv, 1) == b""
                with pytest.raises(ConnectionRefusedError):
                    await asyncio.open_connection(*addr)

    asyncio.run(run())
