"""Upstream CONNECT retry and fail-loud boundary tests for the hook forwarder."""

from __future__ import annotations

import asyncio
import socket
from contextlib import AsyncExitStack, closing

import pytest
from test_hook_forwarder import _END, _LOCAL, start_forwarder

from cliproxycli.hook import forwarder as forwarder_mod

_CONNECT_CLAUDE = (
    b"CONNECT api.anthropic.com:443 HTTP/1.1\r\n" b"Host: api.anthropic.com:443\r\n\r\n"
)


async def _connect_and_echo(port: int) -> None:
    reader, writer = await asyncio.open_connection(_LOCAL, port)
    with closing(writer):
        writer.write(_CONNECT_CLAUDE)
        await writer.drain()
        assert (await reader.readuntil(_END)).startswith(b"HTTP/1.1 200 ")
        writer.write(b"ping")
        await writer.drain()
        assert await reader.readexactly(4) == b"pong"


async def _connect_all(port: int) -> bytes:
    reader, writer = await asyncio.open_connection(_LOCAL, port)
    with closing(writer):
        writer.write(_CONNECT_CLAUDE)
        await writer.drain()
        return await reader.read()


async def _ok_connect_echo(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    with closing(writer):
        assert (await reader.readuntil(_END)).startswith(
            b"CONNECT api.anthropic.com:443 "
        )
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        assert await reader.readexactly(4) == b"ping"
        writer.write(b"pong")
        await writer.drain()


def test_forwarder_retries_upstream_connection_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_WINDOW", 2.0)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_DELAY", 0.05)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_MAX_DELAY", 0.1)

    async def _run() -> None:
        with socket.socket() as probe:
            probe.bind((_LOCAL, 0))
            upstream_port = probe.getsockname()[1]

        async def _delayed_server() -> asyncio.Server:
            await asyncio.sleep(0.15)
            return await asyncio.start_server(_ok_connect_echo, _LOCAL, upstream_port)

        async with asyncio.timeout(5), AsyncExitStack() as stack:
            base = await start_forwarder(stack, (_LOCAL, upstream_port))
            boot = asyncio.create_task(_delayed_server())
            try:
                await _connect_and_echo(base)
            finally:
                srv = await boot
                srv.close()
                await srv.wait_closed()

    asyncio.run(_run())


def test_forwarder_retries_upstream_zero_byte_eof_from_ssh_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_WINDOW", 2.0)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_DELAY", 0.05)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_MAX_DELAY", 0.1)

    async def _run() -> None:
        attempts = 0

        async def _flaky_tunnel(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                with closing(writer):
                    assert (await reader.readuntil(_END)).startswith(
                        b"CONNECT api.anthropic.com:443 "
                    )
                return
            await _ok_connect_echo(reader, writer)

        async with asyncio.timeout(5), AsyncExitStack() as stack:
            srv = await asyncio.start_server(_flaky_tunnel, _LOCAL, 0)
            await stack.enter_async_context(srv)
            base = await start_forwarder(stack, srv.sockets[0].getsockname())
            await _connect_and_echo(base)
            assert attempts == 3

    asyncio.run(_run())


def test_forwarder_does_not_retry_http_errors_or_truncated_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_WINDOW", 0.3)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_DELAY", 0.05)

    async def _run() -> None:
        calls = 0

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            nonlocal calls
            calls += 1
            with closing(writer):
                await reader.readuntil(_END)
                if calls == 1:
                    writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                else:
                    writer.write(b"HTTP/1.1 200 truncated")
                await writer.drain()

        async with asyncio.timeout(5), AsyncExitStack() as stack:
            srv = await asyncio.start_server(_upstream, _LOCAL, 0)
            await stack.enter_async_context(srv)
            base = await start_forwarder(stack, srv.sockets[0].getsockname())
            assert (await _connect_all(base)).startswith(b"HTTP/1.1 403 ")
            assert calls == 1
            assert await _connect_all(base) == b"HTTP/1.1 200 truncated"
            assert calls == 2

    asyncio.run(_run())


def test_forwarder_returns_502_when_upstream_stays_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_WINDOW", 0.15)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_DELAY", 0.05)

    async def _run() -> None:
        with socket.socket() as dead:
            dead.bind((_LOCAL, 0))
            dead_port = dead.getsockname()[1]
        async with asyncio.timeout(5), AsyncExitStack() as stack:
            base = await start_forwarder(stack, (_LOCAL, dead_port))
            assert (await _connect_all(base)).startswith(b"HTTP/1.1 502 ")

    asyncio.run(_run())
