"""Regression tests for stacked Transfer-Encoding and header controls."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import h11
import pytest
from _http_helpers import read_request_head
from _proxy_helpers import (
    HOST,
    assert_closed,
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

from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.http_relay import (
    relay_request_body,
    relay_response_body,
    send_client_response_head,
)
from cliproxycli.proxy.http_wire import (
    MAX_HEADER_BYTES,
    UpstreamConnection,
    WireError,
    make_client_connection,
    make_server_connection,
    read_request_event,
    read_response_event,
)


class _UnusedWriter:
    def write(self, data: bytes) -> None:
        raise AssertionError(f"unexpected write: {data!r}")

    async def drain(self) -> None:
        raise AssertionError("unexpected drain")


def _unused_writer() -> asyncio.StreamWriter:
    return cast(asyncio.StreamWriter, _UnusedWriter())


def _reader_with(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


def _prepared_up_conn(method: bytes = b"GET") -> UpstreamConnection:
    up_conn = make_client_connection()
    up_conn.send(h11.Request(method=method, target=b"/", headers=[(b"Host", b"a")]))
    up_conn.send(h11.EndOfMessage())
    return up_conn


def test_stacked_transfer_encoding_unit_and_invalid_rejections() -> None:
    async def _run() -> None:
        raw_single = (
            b"HTTP/1.1 200 OK\r\n"
            b"X-A: 1\r\n"
            b"transfer-encoding: GZIP, Chunked\r\n"
            b"X-B: 2\r\n\r\n"
            b"5\r\nhello\r\n0\r\n\r\n"
        )
        resp_single = await read_response_event(
            _prepared_up_conn(), _reader_with(raw_single)
        )
        assert not resp_single.raw_eof_body
        assert resp_single.stacked_te
        assert resp_single.raw_headers == (
            (b"X-A", b"1"),
            (b"transfer-encoding", b"GZIP, Chunked"),
            (b"X-B", b"2"),
        )

        raw_multi = (
            b"HTTP/1.1 200 OK\r\n"
            b"Transfer-Encoding: gzip\r\n"
            b"X-Mid: 1\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            b"0\r\n\r\n"
        )
        resp_multi = await read_response_event(
            _prepared_up_conn(), _reader_with(raw_multi)
        )
        assert not resp_multi.raw_eof_body
        assert resp_multi.raw_headers == (
            (b"Transfer-Encoding", b"gzip"),
            (b"X-Mid", b"1"),
            (b"Transfer-Encoding", b"chunked"),
        )

        for raw_eof in (
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\n\r\nraw",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
            b"Transfer-Encoding: gzip\r\n\r\nraw",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nraw",
        ):
            resp_eof = await read_response_event(
                _prepared_up_conn(), _reader_with(raw_eof)
            )
            assert resp_eof.raw_eof_body
            assert resp_eof.stacked_te

        head_resp = await read_response_event(
            _prepared_up_conn(b"HEAD"),
            _reader_with(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n"),
            request_method=b"HEAD",
        )
        assert not head_resp.raw_eof_body

        coalesced = (
            b"HTTP/1.1 100 Continue\r\n\r\n"
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"
            b"5\r\nhello\r\n0\r\n\r\n"
        )
        c_conn = _prepared_up_conn()
        c_reader = _reader_with(coalesced)
        info = await read_response_event(c_conn, c_reader)
        assert isinstance(info.event, h11.InformationalResponse)
        final = await read_response_event(c_conn, c_reader)
        assert isinstance(final.event, h11.Response)
        assert final.raw_headers == ((b"Transfer-Encoding", b"gzip, chunked"),)

        for bad_te in (
            b"HTTP/1.1 204 No Content\r\nTransfer-Encoding: gzip\r\n\r\n",
            b"HTTP/1.1 204 No Content\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip, chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: \r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: bad coding, chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n"
            b"Content-Length: 5\r\n\r\n",
            b"HTTP/1.1 100 Continue\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-A: 1\r\nTransfer-Encoding: gzip\r\n"
            b" , chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-A: 1\r\nTransfer-Encoding: gzip, chunked\r\n"
            b" , chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-A: 1\r\n cont\r\n"
            b"Transfer-Encoding: gzip, chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-A: 1\r\n cont: val\r\n"
            b"Transfer-Encoding: gzip, chunked\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-A: 1\r\n\tcont\r\n\r\n",
        ):
            with pytest.raises(WireError) as err:
                await read_response_event(_prepared_up_conn(), _reader_with(bad_te))
            assert err.value.status_code == 502

        cli_10 = make_server_connection()
        req_10 = await read_request_event(
            cli_10, _reader_with(b"GET / HTTP/1.0\r\nHost: a\r\n\r\n")
        )
        assert req_10 is not None
        with pytest.raises(WireError) as err_10:
            await send_client_response_head(
                cli_10, _unused_writer(), req_10, resp_single
            )
        assert err_10.value.status_code == 502

    asyncio.run(_run())


def test_control_chars_rejected_while_bare_lf_htab_and_obstext_accepted() -> None:
    async def _run() -> None:
        for bad_req in (
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Ctl: a\x01b\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Ctl: a\x08b\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Ctl: a\x1fb\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Del: a\x7fb\r\n\r\n",
        ):
            with pytest.raises(WireError) as err:
                await read_request_event(
                    make_server_connection(), _reader_with(bad_req)
                )
            assert err.value.status_code == 400

        req_prefix = b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
        for bad_trailer in (
            b"0\r\nX-Tr: a\x01b\r\n\r\n",
            b"0\r\nX-Tr: a\x7fb\r\n\r\n",
        ):
            conn = make_server_connection()
            reader = _reader_with(req_prefix + bad_trailer)
            assert await read_request_event(conn, reader) is not None
            with pytest.raises(WireError) as tr_err:
                await relay_request_body(conn, reader, None, 64)
            assert tr_err.value.status_code == 400

        for bad_resp in (
            b"HTTP/1.1 200 OK\r\nX-Ctl: a\x01b\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nX-Del: a\x7fb\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n"
            b"X-Ctl: a\x01b\r\n\r\n",
            b"HTTP/1.1 200 O\x01K\r\nContent-Length: 0\r\n\r\n",
        ):
            with pytest.raises(WireError) as up_err:
                await read_response_event(_prepared_up_conn(), _reader_with(bad_resp))
            assert up_err.value.status_code == 502

        up_tr = _prepared_up_conn()
        up_tr_reader = _reader_with(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"0\r\nX-Tr: a\x01b\r\n\r\n"
        )
        await read_response_event(up_tr, up_tr_reader)
        with pytest.raises(WireError) as up_tr_err:
            await relay_response_body(up_tr, up_tr_reader, None, _unused_writer())
        assert up_tr_err.value.status_code == 502

        lf_req = await read_request_event(
            make_server_connection(),
            _reader_with(b"GET / HTTP/1.1\nHost: a\nX-Tab: a\tb\nX-Obs: \x80\n\n"),
        )
        assert lf_req is not None
        assert lf_req.headers.raw_items() == [
            (b"Host", b"a"),
            (b"X-Tab", b"a\tb"),
            (b"X-Obs", b"\x80"),
        ]

        lf_resp = await read_response_event(
            _prepared_up_conn(),
            _reader_with(b"HTTP/1.1 200 OK\nContent-Length: 0\nX-Tab: a\tb\n\n"),
        )
        assert isinstance(lf_resp.event, h11.Response)
        assert lf_resp.raw_headers == ((b"Content-Length", b"0"), (b"X-Tab", b"a\tb"))

    asyncio.run(_run())


@pytest.mark.parametrize("method", [b"GET", b"head"])
def test_e2e_proxy_forwards_stacked_transfer_encoding_chunked_and_eof(
    tmp_path: Path, method: bytes
) -> None:
    async def _upstream(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        # Both requests come on one connection.
        await read_request_head(reader)
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"X-First: 1\r\n"
            b"transfer-encoding: gzip, chunked\r\n"
            b"X-Last: 2\r\n\r\n"
            b"5\r\nhello\r\n"
            b"0\r\n\r\n"
        )
        await read_request_head(reader)
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"X-Raw: 1\r\n"
            b"Transfer-Encoding: chunked, gzip\r\n\r\n"
            b"raw-eof-payload"
        )
        await writer.drain()

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(
                proxy_config(), serve_leases(new_lease("l1")), ca, upstream_dialer=dial
            ) as (_, addr),
        ):
            r, w = await open_tls(addr, HOST, credential("l1"), ca)
            head = await send(r, w, get("/chunked"))
            assert head.status_code == 200
            assert head.headers == (
                (b"X-First", b"1"),
                (b"transfer-encoding", b"gzip, chunked"),
                (b"X-Last", b"2"),
            )
            assert await r.readuntil(b"0\r\n\r\n") == b"5\r\nhello\r\n0\r\n\r\n"

            head = await send(r, w, get("/eof").replace(b"GET", method))
            assert head.status_code == 200
            assert head.headers == (
                (b"X-Raw", b"1"),
                (b"Transfer-Encoding", b"chunked, gzip"),
            )
            body = await asyncio.wait_for(r.read(), timeout=2.0)
            assert body == b"raw-eof-payload"
            w.close()

    asyncio.run(_run())


def test_bodyless_response_drains_coalesced_trailing_bytes() -> None:
    async def _run() -> None:
        unsolicited = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nevil"
        for method, head in (
            (b"GET", b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"),
            (b"GET", b"HTTP/1.1 204 No Content\r\n\r\n"),
            (b"GET", b"HTTP/1.1 304 Not Modified\r\n\r\n"),
            (b"HEAD", b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n"),
        ):
            up_conn = _prepared_up_conn(method)
            reader = asyncio.StreamReader()
            reader.feed_data(head + unsolicited)
            await read_response_event(up_conn, reader, request_method=method)
            await relay_response_body(up_conn, reader, None, _unused_writer())
            assert up_conn.trailing_data[0] == unsolicited

        live_conn = _prepared_up_conn()
        live_reader = asyncio.StreamReader()
        live_reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
        await read_response_event(live_conn, live_reader)
        await relay_response_body(live_conn, live_reader, None, _unused_writer())
        assert not any(live_conn.trailing_data)

    asyncio.run(_run())


def test_e2e_bodyless_response_with_trailing_bytes_closes_upstream(
    tmp_path: Path,
) -> None:
    replies = [
        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
        b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nevil",
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok",
    ]

    async def _upstream(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await read_request_head(reader)
        writer.write(replies.pop(0))
        await writer.drain()
        await asyncio.sleep(0.2)

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(
                proxy_config(), serve_leases(new_lease("l1")), ca, upstream_dialer=dial
            ) as (_, addr),
        ):
            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, get("/req"))).status_code == 200
            await assert_closed(r)
            w.close()

            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, get("/req"))).status_code == 200
            assert await r.readexactly(2) == b"ok"
            w.close()

    asyncio.run(_run())


@pytest.mark.parametrize("upstream", [True, False])
@pytest.mark.parametrize(
    ("extra", "trailer"),
    [(0, b""), (1, b""), (0, b"X: " + b"a" * (MAX_HEADER_BYTES - 7) + b"\r\n")],
)
def test_final_chunk_and_trailers_have_separate_limits(
    upstream: bool, extra: int, trailer: bytes
) -> None:
    async def _run() -> None:
        last = b"0;" + b"x" * (MAX_HEADER_BYTES - 4 + extra) + b"\r\n"
        body = b"Transfer-Encoding: chunked\r\n\r\n" + last + trailer + b"\r\n"
        if upstream:
            conn = _prepared_up_conn()
            reader = _reader_with(b"HTTP/1.1 200 OK\r\n" + body)
            await read_response_event(conn, reader)
            relay = relay_response_body(conn, reader, None, _unused_writer())
        else:
            conn = make_server_connection()
            reader = _reader_with(b"POST / HTTP/1.1\r\nHost: a\r\n" + body)
            await read_request_event(conn, reader)
            relay = relay_request_body(conn, reader, None, 64)
        if extra:
            with pytest.raises(WireError) as err:
                await relay
            assert err.value.status_code == (502 if upstream else 431)
        elif upstream:
            await relay
        else:
            assert await relay == 0

    asyncio.run(_run())
