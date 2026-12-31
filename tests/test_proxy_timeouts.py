"""Tests for split proxy upstream connect and response timeouts and hot reload."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    Handler,
    client_tls,
    credential,
    get,
    new_lease,
    open_tls,
    proxy_config,
    running_proxy,
    send,
    serve_leases,
    tls_upstream,
)

from cliproxycli.config import Config
from cliproxycli.proxy import dialer as proxy_dialer
from cliproxycli.proxy.ca import CertificateAuthority


def _config(*, connect_s: float = 30.0, response_s: float = 300.0) -> Config:
    return proxy_config(
        upstream_connect_timeout_s=connect_s, upstream_response_timeout_s=response_s
    )


async def _get_json(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> tuple[int, Any]:
    head = await send(reader, writer, get("/v1/test"))
    length = next(int(v) for k, v in head.headers if k.lower() == b"content-length")
    return head.status_code, json.loads(await reader.readexactly(length))


_OK = b'HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{"ok":true}'


def test_slow_response_succeeds_above_connect_timeout_and_fails_above_response_timeout(
    tmp_path: Path,
) -> None:
    async def _slow(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while await read_request_head(reader) is not None:
            await asyncio.sleep(0.15)
            writer.write(_OK)
            await writer.drain()

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-ca")
        async with (
            tls_upstream(tmp_path / "upstream-ca", {HOST: _slow}) as dial,
            running_proxy(
                _config(connect_s=0.05, response_s=1.0),
                serve_leases(new_lease("l1")),
                ca,
                upstream_dialer=dial,
            ) as (proxy, addr),
        ):
            reader, writer = await open_tls(addr, HOST, credential("l1"), ca)
            assert await _get_json(reader, writer) == (200, {"ok": True})

            proxy.apply_config(_config(connect_s=1.0, response_s=0.05))
            status, err = await _get_json(reader, writer)
            assert (status, err["error"]) == (504, "upstream_timeout")
            assert "upstream response" in err["message"]
            writer.close()

    asyncio.run(_run())


def test_connect_timeout_is_independent_of_response_timeout_and_hot_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _upstream(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if await read_request_head(reader) is not None:
            writer.write(_OK)
            await writer.drain()
        writer.close()

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-ca")
        up_ca = CertificateAuthority.ensure(tmp_path / "upstream-ca")
        upstream = await asyncio.start_server(
            _upstream, "127.0.0.1", 0, ssl=await up_ca.get_ssl_context(HOST)
        )
        up_addr = upstream.sockets[0].getsockname()

        async def _resolve(
            host: str, port: int
        ) -> list[tuple[socket.AddressFamily, str]]:
            assert (host, port) == (HOST, 443)
            return [(socket.AF_INET, "203.0.113.10")]

        async def _connect(infos: Any, **_kwargs: Any) -> socket.socket:
            assert [info[4] for info in infos] == [("203.0.113.10", 443)]
            await asyncio.sleep(0.15)
            return socket.create_connection(up_addr)

        monkeypatch.setattr(proxy_dialer, "resolve_public_addresses", _resolve)
        monkeypatch.setattr(proxy_dialer, "start_connection", _connect)
        monkeypatch.setattr(
            proxy_dialer,
            "create_default_upstream_ssl_context",
            lambda: client_tls(up_ca),
        )
        async with (
            upstream,
            running_proxy(
                _config(connect_s=0.05, response_s=5.0),
                serve_leases(new_lease("l1")),
                ca,
                upstream_dialer=None,
            ) as (proxy, addr),
        ):
            reader, writer = await open_tls(addr, HOST, credential("l1"), ca)
            status, err = await _get_json(reader, writer)
            assert (status, err["error"]) == (504, "upstream_timeout")
            assert f"connecting to {HOST}" in err["message"]
            writer.close()

            proxy.apply_config(_config(connect_s=1.0, response_s=5.0))
            reader, writer = await open_tls(addr, HOST, credential("l1"), ca)
            assert await _get_json(reader, writer) == (200, {"ok": True})
            writer.close()

    asyncio.run(_run())


_BODY_LEN = 16 * 1024 * 1024


async def _send_body(writer: asyncio.StreamWriter) -> None:
    with contextlib.suppress(OSError):
        for _ in range(_BODY_LEN // 65536):
            writer.write(b"x" * 65536)
            await writer.drain()


async def _post_large_body(
    tmp_path: Path,
    upstream: Handler,
    *,
    response_timeout_s: float = 30.0,
    read_while_sending: bool = False,
) -> tuple[int, bytes, list[int]]:
    """Send a large body and return the reply and the observed statuses."""
    release = asyncio.Event()

    async def _handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        with contextlib.suppress(OSError):
            await read_request_head(reader)
            await upstream(reader, writer)
            await release.wait()
        writer.transport.abort()

    ca = CertificateAuthority.ensure(tmp_path / "proxy-ca")
    observed: list[int] = []
    async with (
        tls_upstream(tmp_path / "upstream-ca", {HOST: _handle}) as dial,
        running_proxy(
            _config(response_s=response_timeout_s),
            serve_leases(new_lease("l1")),
            ca,
            upstream_dialer=dial,
            on_upstream_status=lambda seen: observed.append(seen.status_code),
        ) as (_, addr),
        asyncio.timeout(20.0),
    ):
        try:
            reader, writer = await open_tls(addr, HOST, credential("l1"), ca)
            writer.write(
                f"POST /v1/large HTTP/1.1\r\nHost: {HOST}\r\n"
                f"Content-Length: {_BODY_LEN}\r\n\r\n".encode("ascii")
            )
            sending = asyncio.create_task(_send_body(writer))
            if not read_while_sending:
                await sending
            head = await read_response_head(reader)
            length = next(
                int(v) for k, v in head.headers if k.lower() == b"content-length"
            )
            body = await reader.readexactly(length)
            sending.cancel()
            writer.close()
            return head.status_code, body, observed
        finally:
            release.set()


@pytest.mark.parametrize("closes", [True, False])
def test_early_rejection_reaches_client_that_still_uploads(
    tmp_path: Path, closes: bool
) -> None:
    async def _reject(
        _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        writer.write(b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 4\r\n\r\nbusy")
        await writer.drain()
        if closes:
            await asyncio.sleep(0.2)
            writer.transport.abort()

    result = asyncio.run(_post_large_body(tmp_path, _reject))
    assert result == (429, b"busy", [429])


def test_upload_continues_after_early_response_head(tmp_path: Path) -> None:
    async def _count(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n")
        await writer.drain()
        got = len(await reader.readexactly(_BODY_LEN))
        writer.write(b"%08d" % got)
        await writer.drain()

    status, body, _ = asyncio.run(_post_large_body(tmp_path, _count))
    assert (status, int(body)) == (200, _BODY_LEN)


def test_upstream_that_stops_reading_times_out(tmp_path: Path) -> None:
    async def _ignore(
        _reader: asyncio.StreamReader, _writer: asyncio.StreamWriter
    ) -> None:
        return

    status, body, _ = asyncio.run(
        _post_large_body(
            tmp_path, _ignore, response_timeout_s=0.5, read_while_sending=True
        )
    )
    assert (status, json.loads(body)["error"]) == (504, "upstream_timeout")


def test_stalled_upload_ends_a_reply_that_started_early(tmp_path: Path) -> None:
    async def _reply_head_only(
        _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n")
        await writer.drain()

    with pytest.raises((asyncio.IncompleteReadError, ConnectionError)):
        asyncio.run(
            _post_large_body(
                tmp_path,
                _reply_head_only,
                response_timeout_s=0.5,
                read_while_sending=True,
            )
        )
