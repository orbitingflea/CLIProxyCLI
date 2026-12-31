"""Tests for `TCP_NODELAY` on Uvicorn daemon listeners bound by `_bind_uvicorn`."""

from __future__ import annotations

import asyncio
import errno
import http.client
import json
import socket
import struct
import threading
from typing import Any

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from cliproxycli.daemon.apps import HttpServerLimits, json_response
from cliproxycli.daemon.server import _bind_uvicorn, _shutdown_all, _start_uvicorn


def _build_test_app() -> Starlette:
    large_body = json.dumps(
        {"items": [{"id": i, "pad": "x" * 100} for i in range(600)]},
        separators=(",", ":"),
    ).encode("utf-8")

    async def small(_request: Request) -> Response:
        return json_response(200, {"status": "ok"})

    async def large(_request: Request) -> Response:
        return Response(
            content=large_body, status_code=200, media_type="application/json"
        )

    return Starlette(routes=[Route("/small", small), Route("/large", large)])


def _drop_client(addr: tuple[str, int], *, reset: bool) -> None:
    raw = socket.create_connection(addr, timeout=5.0)
    try:
        if reset:
            raw.sendall(b"GET /large HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        else:
            raw.sendall(b"GET /small HTTP/1.1\r\nHost: 127.0.0.1\r\n")
    finally:
        raw.close()


async def _accepted_nodelay_flags(srv: uvicorn.Server) -> list[int]:
    flags: list[int] = []
    for protocol in list(srv.server_state.connections):
        transport: Any = getattr(protocol, "transport", None)
        peer_sock = (
            transport.get_extra_info("socket") if transport is not None else None
        )
        if peer_sock is not None:
            flags.append(
                int(peer_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
            )
    return flags


def test_bind_uvicorn_enables_tcp_nodelay_ipv4() -> None:
    app = _build_test_app()
    _srv, sock, addr = _bind_uvicorn(app, "127.0.0.1", 0, HttpServerLimits())
    try:
        assert addr[0] == "127.0.0.1"
        assert addr[1] > 0
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) != 0
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        assert sock.gettimeout() == 0.0
    finally:
        sock.close()


def test_bind_uvicorn_enables_tcp_nodelay_ipv6() -> None:
    if not socket.has_ipv6:
        pytest.skip("IPv6 not supported")
    app = _build_test_app()
    try:
        _srv, sock, addr = _bind_uvicorn(app, "::1", 0, HttpServerLimits())
    except OSError as err:
        if err.errno in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT):
            pytest.skip(f"IPv6 loopback unavailable: {err}")
        raise
    try:
        assert addr[0] == "::1"
        assert addr[1] > 0
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
    finally:
        sock.close()


def test_bind_uvicorn_propagates_bind_error() -> None:
    app = _build_test_app()
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = int(blocker.getsockname()[1])
        with pytest.raises(OSError):
            _bind_uvicorn(app, "127.0.0.1", port, HttpServerLimits())
    finally:
        blocker.close()


def test_uvicorn_accepted_keepalive_connections_inherit_tcp_nodelay() -> None:
    app = _build_test_app()
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()
        loop.close()

    thread = threading.Thread(target=_run_loop, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)

    srv, sock, addr = _bind_uvicorn(app, "127.0.0.1", 0, HttpServerLimits())
    task: asyncio.Task[None] | None = None
    conn = http.client.HTTPConnection(addr[0], addr[1], timeout=5.0)
    try:
        task = asyncio.run_coroutine_threadsafe(_start_uvicorn(srv, sock), loop).result(
            timeout=5.0
        )

        for idx in range(10):
            if idx < 4:
                _drop_client(addr, reset=(idx % 2 == 0))
            path = "/large" if idx == 5 else "/small"
            conn.request("GET", path, headers={"Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            assert resp.status == 200
            parsed = json.loads(body.decode("utf-8"))
            if path == "/small":
                assert parsed == {"status": "ok"}
            else:
                assert len(parsed["items"]) == 600

        flags = asyncio.run_coroutine_threadsafe(
            _accepted_nodelay_flags(srv), loop
        ).result(timeout=5.0)
        assert flags
        assert all(flag != 0 for flag in flags)
    finally:
        conn.close()
        if task is not None:
            asyncio.run_coroutine_threadsafe(
                _shutdown_all([(srv, task)], None, 2.0), loop
            ).result(timeout=5.0)
        else:
            sock.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
