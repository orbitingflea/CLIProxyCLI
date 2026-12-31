"""Connect limits of the upstream dialer when some addresses drop packets."""

from __future__ import annotations

import asyncio
import socket
import ssl
import time
from pathlib import Path
from typing import Any

import pytest

from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import (
    UpstreamConnectError,
    make_safe_tls_dialer,
    resolve_public_addresses,
)

_HOST = "api.anthropic.com"
_DROPS = ["93.184.216.1", "93.184.216.2", "93.184.216.3"]
_LIVE = "93.184.216.34"


def _fake_network(
    monkeypatch: pytest.MonkeyPatch, addresses: list[str], live_port: int
) -> None:
    loop = asyncio.get_running_loop()
    real_connect = loop.sock_connect

    async def _resolve(*_args: Any, **_kwargs: Any) -> list[Any]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 443))
            for ip in addresses
        ]

    async def _connect(sock: socket.socket, address: Any) -> None:
        if address[0] in _DROPS:
            await asyncio.Event().wait()
        await real_connect(sock, ("127.0.0.1", live_port))

    monkeypatch.setattr(loop, "getaddrinfo", _resolve)
    monkeypatch.setattr(loop, "sock_connect", _connect)


def test_connect_limit_covers_all_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        _fake_network(monkeypatch, _DROPS, 0)
        started = time.monotonic()
        with pytest.raises(UpstreamConnectError) as err:
            await make_safe_tls_dialer(timeout_s=1.0)(_HOST, 443)
        assert (err.value.status_code, err.value.code) == (504, "upstream_timeout")
        assert time.monotonic() - started < 2.0

    asyncio.run(_run())


def test_connect_limit_covers_dns_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        async def _hang(*_args: Any, **_kwargs: Any) -> list[Any]:
            await asyncio.Event().wait()
            return []

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", _hang)
        async with asyncio.timeout(5.0):
            with pytest.raises(UpstreamConnectError) as err:
                await make_safe_tls_dialer(timeout_s=0.1)(_HOST, 443)
        assert err.value.status_code == 504

    asyncio.run(_run())


def test_live_address_is_reached_past_dropped_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ca = CertificateAuthority.ensure(tmp_path)

    async def _echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write(await reader.readexactly(4))
        await writer.drain()
        writer.close()

    async def _run() -> None:
        server = await asyncio.start_server(
            _echo, "127.0.0.1", 0, ssl=ca.ssl_context_for_host(_HOST)
        )
        port = server.sockets[0].getsockname()[1]
        _fake_network(monkeypatch, [*_DROPS, _LIVE], port)
        client_ctx = ssl.create_default_context(cafile=ca.cert_path)
        dial = make_safe_tls_dialer(ssl_context=client_ctx, timeout_s=30.0)
        async with server, asyncio.timeout(10.0):
            reader, writer = await dial(_HOST, 443)
            writer.write(b"ping")
            assert await reader.readexactly(4) == b"ping"
            writer.close()

    asyncio.run(_run())


def test_resolve_public_addresses_rejects_scoped_empty_and_bad_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _info(family: socket.AddressFamily, sockaddr: Any) -> Any:
        return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        cases: list[tuple[list[Any], int, str]] = [
            ([], 502, "upstream_dns_error"),
            ([_info(socket.AF_UNIX, "/tmp/sock")], 403, "non_public_upstream_ip"),
            (
                [_info(socket.AF_INET6, ("2606:4700:4700::1111%lo", 443, 0, 0))],
                403,
                "non_public_upstream_ip",
            ),
            (
                [_info(socket.AF_INET6, ("2606:4700:4700::1111", 443, 0, 2))],
                403,
                "non_public_upstream_ip",
            ),
            (
                [_info(socket.AF_INET, ("not-an-ip", 443))],
                403,
                "non_public_upstream_ip",
            ),
            (
                [_info(socket.AF_INET, ("2606:4700:4700::1111", 443))],
                403,
                "non_public_upstream_ip",
            ),
            (
                [
                    _info(socket.AF_INET, ("93.184.216.34", 443)),
                    _info(socket.AF_INET, ("127.0.0.1", 443)),
                ],
                403,
                "non_public_upstream_ip",
            ),
        ]
        for infos, status, code in cases:

            async def _fake(
                *_a: Any, _infos: list[Any] = infos, **_kw: Any
            ) -> list[Any]:
                return _infos

            monkeypatch.setattr(loop, "getaddrinfo", _fake)
            with pytest.raises(UpstreamConnectError) as err:
                await resolve_public_addresses(_HOST, 443)
            assert (err.value.status_code, err.value.code) == (status, code)

    asyncio.run(_run())
