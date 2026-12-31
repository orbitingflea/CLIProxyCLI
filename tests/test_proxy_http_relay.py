"""Regression tests for HTTP/1.1 response relay and raw WebSocket byte relay."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import cast

import h11
import pytest
from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    credential,
    new_lease,
    no_lost_errors,
    open_tls,
    proxy_config,
    running_proxy,
    serve_leases,
    tls_upstream,
    wait_zero_active,
)

from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.http_relay import (
    relay_bidirectional_raw,
    relay_response_body,
    send_client_response_head,
)
from cliproxycli.proxy.http_wire import (
    MAX_HEADER_BYTES,
    MAX_HEADER_COUNT,
    STREAM_CHUNK_SIZE,
    WireError,
    make_client_connection,
    make_server_connection,
    read_request_event,
    read_response_event,
)

type _Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


class _BufferWriter:
    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.drains = 0
        self.draining = asyncio.Event()
        self.ready = asyncio.Event()
        self.ready.set()

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    async def drain(self) -> None:
        self.drains += 1
        self.draining.set()
        await self.ready.wait()


@contextlib.asynccontextmanager
async def _tcp_relay(
    upstream_handler: _Handler,
    *,
    initial: tuple[bytes, bytes] = (b"", b""),
) -> AsyncGenerator[int]:
    active: set[asyncio.Task[None]] = set()
    writers: list[asyncio.StreamWriter] = []

    def _track(handler: _Handler) -> _Handler:
        async def _wrapped(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            task = asyncio.current_task()
            assert task is not None
            active.add(task)
            writers.append(w)
            try:
                await handler(r, w)
            finally:
                active.discard(task)
                with contextlib.suppress(OSError, RuntimeError):
                    w.close()

        return _wrapped

    up_srv = await asyncio.start_server(_track(upstream_handler), "127.0.0.1", 0)
    up_port = up_srv.sockets[0].getsockname()[1]

    async def _proxy(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        ur, uw = await asyncio.open_connection("127.0.0.1", up_port)
        writers.append(uw)
        await relay_bidirectional_raw((cr, cw), (ur, uw), initial=initial)

    px_srv = await asyncio.start_server(_track(_proxy), "127.0.0.1", 0)
    try:
        yield px_srv.sockets[0].getsockname()[1]
    finally:
        px_srv.close()
        up_srv.close()
        for w in writers:
            with contextlib.suppress(OSError, RuntimeError):
                w.transport.abort()
        for task in list(active):
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        await px_srv.wait_closed()
        await up_srv.wait_closed()


def test_relay_bidirectional_raw_preserves_upstream_frames_on_client_half_close() -> (
    None
):
    async def _run() -> None:
        with no_lost_errors():
            up_got = bytearray()

            async def _up(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
                up_got.extend(await r.read())
                w.write(b"UPSTREAM_FINAL_FRAME")
                await w.drain()
                w.close()

            async with _tcp_relay(_up, initial=(b"C0:", b"U0:")) as port:
                cr, cw = await asyncio.open_connection("127.0.0.1", port)
                try:
                    cw.write(b"CLIENT_CLOSE")
                    await cw.drain()
                    cw.write_eof()
                    got = await asyncio.wait_for(cr.read(), timeout=2.0)
                finally:
                    cw.close()
                assert bytes(up_got) == b"C0:CLIENT_CLOSE"
                assert got == b"U0:UPSTREAM_FINAL_FRAME"

    asyncio.run(_run())


def test_relay_bidirectional_raw_preserves_client_frames_on_upstream_half_close() -> (
    None
):
    async def _run() -> None:
        with no_lost_errors():
            up_got = bytearray()
            done = asyncio.Event()

            async def _up(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
                w.write(b"UP_HALF")
                await w.drain()
                w.write_eof()
                up_got.extend(await r.read())
                done.set()
                w.close()

            async with _tcp_relay(_up) as port:
                cr, cw = await asyncio.open_connection("127.0.0.1", port)
                try:
                    assert await asyncio.wait_for(cr.read(), timeout=2.0) == b"UP_HALF"
                    cw.write(b"CLIENT_FINAL")
                    await cw.drain()
                finally:
                    cw.close()
                await asyncio.wait_for(done.wait(), timeout=2.0)
                assert bytes(up_got) == b"CLIENT_FINAL"

    asyncio.run(_run())


def test_relay_bidirectional_raw_stops_when_write_eof_fails() -> None:
    class _FailingEofWriter:
        def __init__(self) -> None:
            self.closed = False

        def write(self, _data: bytes) -> None:
            pass

        async def drain(self) -> None:
            pass

        def can_write_eof(self) -> bool:
            return True

        def write_eof(self) -> None:
            raise RuntimeError("eof unsupported")

        def is_closing(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True

    async def _run() -> None:
        with no_lost_errors():
            client_r = asyncio.StreamReader()
            client_r.feed_eof()
            upstream_r = asyncio.StreamReader()
            client_w = _FailingEofWriter()
            upstream_w = _FailingEofWriter()
            await asyncio.wait_for(
                relay_bidirectional_raw(
                    (client_r, cast(asyncio.StreamWriter, client_w)),
                    (upstream_r, cast(asyncio.StreamWriter, upstream_w)),
                ),
                timeout=1.0,
            )
            assert client_w.closed and upstream_w.closed

    asyncio.run(_run())


async def _chunked_response(
    version: bytes = b"1.1",
) -> tuple[h11.Connection, asyncio.StreamReader, h11.Connection, _BufferWriter]:
    cli_conn = make_server_connection()
    cli_r = asyncio.StreamReader()
    cli_r.feed_data(b"GET / HTTP/" + version + b"\r\nHost: api.anthropic.com\r\n\r\n")
    req = await read_request_event(cli_conn, cli_r)
    assert req is not None
    assert isinstance(cli_conn.next_event(), h11.EndOfMessage)

    up_conn = make_client_connection()
    up_conn.send(h11.Request(method=b"GET", target=b"/", headers=req.headers))
    up_conn.send(h11.EndOfMessage())
    up_r = asyncio.StreamReader()
    up_r.feed_data(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
    resp = await read_response_event(up_conn, up_r)
    writer = _BufferWriter()
    await send_client_response_head(
        cli_conn, cast(asyncio.StreamWriter, writer), req, resp
    )
    return up_conn, up_r, cli_conn, writer


def test_chunked_response_drains_before_reading_more() -> None:
    async def _run() -> None:
        up, reader, client, writer = await _chunked_response()
        reader.feed_data(b"3\r\none\r\n")
        writer.draining.clear()
        writer.ready.clear()
        task = asyncio.create_task(
            relay_response_body(up, reader, client, cast(asyncio.StreamWriter, writer))
        )
        await asyncio.wait_for(writer.draining.wait(), timeout=1)
        assert writer.writes[1:] == [b"3\r\none\r\n"]
        reader.feed_data(b"3\r\ntwo\r\n1\r\n!\r\n0\r\nX-Checksum: abc\r\n\r\n")
        reader.feed_eof()
        await asyncio.sleep(0)
        assert writer.writes[1:] == [b"3\r\none\r\n"]
        writer.ready.set()
        await task
        assert writer.writes[2:] == [b"4\r\ntwo!\r\n", b"0\r\nX-Checksum: abc\r\n\r\n"]
        assert writer.drains == len(writer.writes)

    asyncio.run(_run())


@pytest.mark.parametrize("gap", [0, 1])
def test_chunked_response_bounds_buffered_batches(gap: int) -> None:
    async def _run() -> None:
        up, reader, client, writer = await _chunked_response()

        def frame(data: bytes) -> bytes:
            return b"%x\r\n%s\r\n" % (len(data), data)

        first = b"a" * (STREAM_CHUNK_SIZE // 2)
        second = b"b" * (len(first) - gap)
        # Preload h11 directly so its input exceeds a single socket read.
        up.receive_data(frame(first) + frame(second) + frame(b"zz") + b"0\r\n\r\n")
        reader.feed_eof()
        await relay_response_body(
            up, reader, client, cast(asyncio.StreamWriter, writer)
        )
        assert writer.writes[1:] == [
            frame(first + second),
            frame(b"zz"),
            b"0\r\n\r\n",
        ]
        assert writer.drains == len(writer.writes)

    asyncio.run(_run())


def test_chunked_response_strips_http10_trailers() -> None:
    async def _run() -> None:
        up, reader, client, writer = await _chunked_response(b"1.0")
        reader.feed_data(b"2\r\nhe\r\n3\r\nllo\r\n0\r\nX-Checksum: abc\r\n\r\n")
        reader.feed_eof()
        await relay_response_body(
            up, reader, client, cast(asyncio.StreamWriter, writer)
        )
        assert b"transfer-encoding" not in writer.writes[0].lower()
        assert writer.writes[1:] == [b"he", b"llo"]

    asyncio.run(_run())


@pytest.mark.parametrize("version", [b"1.0", b"1.1"])
@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param(
            b"0\r\nX-Big: " + b"a" * MAX_HEADER_BYTES + b"\r\n\r\n", id="size"
        ),
        pytest.param(
            b"0\r\n" + b"X: a\r\n" * (MAX_HEADER_COUNT + 1) + b"\r\n", id="count"
        ),
        pytest.param(b"0\r\nX-Bad: a\x01b\r\n\r\n", id="control"),
        pytest.param(b"bad-size\r\n", id="framing"),
    ],
)
def test_chunked_response_flushes_before_error(version: bytes, invalid: bytes) -> None:
    async def _run() -> None:
        up, reader, client, writer = await _chunked_response(version)
        reader.feed_data(b"2\r\nhe\r\n3\r\nllo\r\n" + invalid)
        reader.feed_eof()
        with pytest.raises(WireError) as err:
            await relay_response_body(
                up, reader, client, cast(asyncio.StreamWriter, writer)
            )
        assert err.value.status_code == 502
        if invalid.startswith(b"bad-size"):
            assert isinstance(err.value.__cause__, h11.RemoteProtocolError)
        expected = [b"5\r\nhello\r\n"] if version == b"1.1" else [b"he", b"llo"]
        assert writer.writes[1:] == expected
        assert writer.drains == len(writer.writes)

    asyncio.run(_run())


def test_proxy_relays_chunked_upstream_trailers_to_http10_client(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            assert head is not None
            writer.write(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                b"5\r\nhello\r\n0\r\nX-Checksum: abc\r\n\r\n"
            )
            await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        with caplog.at_level(logging.ERROR):
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(),
                    serve_leases(new_lease("l1")),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                r, w = await open_tls(addr, HOST, credential("l1"), ca)
                w.write(b"GET /v1/messages HTTP/1.0\r\nHost: api.anthropic.com\r\n\r\n")
                await w.drain()
                head = await asyncio.wait_for(read_response_head(r), timeout=2.0)
                assert head.status_code == 200
                body = await asyncio.wait_for(r.read(), timeout=2.0)
                assert body == b"hello"
                w.close()
                await wait_zero_active(proxy)
        assert caplog.records == []

    asyncio.run(_run())
