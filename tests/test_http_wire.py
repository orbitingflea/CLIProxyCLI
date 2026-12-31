"""Wire-level h11 framing, rules, dialer, CA, token, and lazy-import tests."""

from __future__ import annotations

import asyncio
import concurrent.futures
import socket
import ssl
import subprocess
import sys
from pathlib import Path
from typing import cast

import h11
import pytest
from test_http_wire_parity import _prepared_up_conn, _reader_with

from cliproxycli.proxy import http_wire as wire
from cliproxycli.proxy._tunnel import send_error
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamConnectError, resolve_public_addresses
from cliproxycli.proxy.http_relay import (
    RequestSink,
    relay_request_body,
    relay_response_body,
)
from cliproxycli.proxy.http_wire import (
    MAX_HEADER_BYTES,
    WireError,
    make_client_connection,
    make_server_connection,
    poll_h11_event,
    read_request_event,
    read_response_event,
    serialize_request_head,
    serialize_response_head,
    validate_request_framing,
    validate_response_framing,
)
from cliproxycli.proxy.limits import parse_retry_after
from cliproxycli.proxy.rules import PolicyError, validate_tunnel_target_and_host
from cliproxycli.tokens import load_signing_key


async def _capture_chunked_relay(raw_req: bytes) -> tuple[int, bytes]:
    captured = bytearray()
    done = asyncio.Event()

    async def _sink(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            captured.extend(await reader.read())
        finally:
            writer.close()
            done.set()

    srv = await asyncio.start_server(_sink, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    async with srv:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
        client_conn = make_server_connection()
        up_conn = make_client_connection()
        reader = _reader_with(raw_req)
        req = await read_request_event(client_conn, reader)
        assert req is not None
        hdrs = list(req.headers.raw_items())
        up_conn.send(h11.Request(method=req.method, target=req.target, headers=hdrs))
        total = await relay_request_body(
            client_conn, reader, RequestSink(up_conn, writer), 64
        )
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(done.wait(), timeout=2.0)
    return total, bytes(captured)


async def _read_upstream_resp(raw_resp: bytes) -> h11.Response:
    resp = await read_response_event(_prepared_up_conn(), _reader_with(raw_resp))
    assert isinstance(resp.event, h11.Response)
    return resp.event


def test_wire_headers_framing_chunk_sizes_trailers_and_upstream_502() -> None:
    async def _run() -> None:
        for bad_req, expected_code in (
            (b"GET / HTTP/1.1\r\nHost: a\rX-Injected: 1\r\n\r\n", 400),
            (b"GET / HTTP/1.1\r\nHost: a\x00b\r\n\r\n", 400),
            (b"GET / HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n", 400),
            (
                b"POST / HTTP/1.1\r\nHost: a\r\n"
                b"Transfer-Encoding: chunked, chunked\r\n\r\n",
                501,
            ),
            (
                b"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: "
                + b"9" * 5000
                + b"\r\n\r\n",
                400,
            ),
            (b"GET / HTTP/2.0\r\nHost: a\r\n\r\n", 505),
        ):
            with pytest.raises(WireError) as err:
                await read_request_event(
                    make_server_connection(), _reader_with(bad_req)
                )
            assert err.value.status_code == expected_code

        # Malformed upstream responses -> 502.
        for bad_resp in (
            b"HTTP/1.1 \xb2\xb2\xb2 OK\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nBadHeaderNoColon\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
            b"Content-Length: 5\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n",
        ):
            with pytest.raises(WireError) as err:
                await _read_upstream_resp(bad_resp)
            assert err.value.status_code == 502

        with pytest.raises(WireError) as info_te_err:
            validate_response_framing(
                ((b"Transfer-Encoding", b"chunked"),), status_code=103
            )
        assert info_te_err.value.status_code == 502
        with pytest.raises(WireError) as info_cl_err:
            validate_response_framing(((b"Content-Length", b"0"),), status_code=103)
        assert info_cl_err.value.status_code == 502
        validate_response_framing(
            ((b"Upgrade", b"websocket"), (b"Connection", b"Upgrade")),
            status_code=103,
        )

        with pytest.raises(WireError) as ambig_err:
            validate_request_framing(
                ((b"Content-Length", b"2"), (b"Transfer-Encoding", b"chunked"))
            )
        assert ambig_err.value.status_code == 400

        req_prefix = b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
        for bad_chunk in (
            b"0x5\r\nhello\r\n0\r\n\r\n",
            b"1_0\r\n" + b"a" * 16 + b"\r\n0\r\n\r\n",
            b"+5\r\nhello\r\n0\r\n\r\n",
            b" 5\r\nhello\r\n0\r\n\r\n",
            b"5\r\nhelloXX0\r\n\r\n",
            b"5\r\nhello",
        ):
            conn = make_server_connection()
            reader = _reader_with(req_prefix + bad_chunk)
            assert await read_request_event(conn, reader) is not None
            with pytest.raises(WireError) as ch_err:
                await relay_request_body(conn, reader, None, 64)
            assert ch_err.value.status_code == 400

        raw_chunked = (
            req_prefix
            + b"05;ext=1\r\nhello\r\n"
            + b"0\r\n"
            + b"X-Forwarded-For: 10.0.0.1\r\n"
            + b"X-Ok: keep\r\n\r\n"
        )
        total, relayed = await _capture_chunked_relay(raw_chunked)
        assert total == 5
        assert relayed == b"5\r\nhello\r\n0\r\nX-Ok: keep\r\n\r\n"

        conn_tr = make_server_connection()
        tr_reader = _reader_with(
            req_prefix + b"0\r\nAuthorization: Bearer evil\r\n\r\n"
        )
        assert await read_request_event(conn_tr, tr_reader) is not None
        with pytest.raises(WireError) as tr_err:
            await relay_request_body(conn_tr, tr_reader, None, 64)
        assert tr_err.value.status_code == 400

        # Verbatim serializers preserve non-first Host and lowercase transfer-encoding.
        assert serialize_request_head(
            b"POST",
            b"/v1/messages",
            [(b"accept", b"*/*"), (b"host", b"api.anthropic.com"), (b"X-Id", b"1")],
        ) == (
            b"POST /v1/messages HTTP/1.1\r\n"
            b"accept: */*\r\n"
            b"host: api.anthropic.com\r\n"
            b"X-Id: 1\r\n\r\n"
        )
        assert serialize_response_head(
            b"1.1",
            200,
            b"OK",
            [(b"transfer-encoding", b"chunked"), (b"X-Id", b"2")],
        ) == (b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\nX-Id: 2\r\n\r\n")

        class _DetachedWriter:
            transport = None

            def is_closing(self) -> bool:
                raise AssertionError("should not be called when transport is None")

        await send_error(
            cast(asyncio.StreamWriter, _DetachedWriter()),
            500,
            "internal_error",
            "boom",
        )

    asyncio.run(_run())


def test_top_level_import_is_lazy_for_proxy_deps() -> None:
    src_dir = (Path(__file__).resolve().parents[1] / "src").resolve()
    expected_init = (src_dir / "cliproxycli" / "__init__.py").resolve()
    script = (
        f"import pathlib, sys; sys.path.insert(0, {str(src_dir)!r})\n"
        "import cliproxycli\n"
        f"assert pathlib.Path(cliproxycli.__file__).resolve() == "
        f"pathlib.Path({str(expected_init)!r})\n"
        "assert 'h11' not in sys.modules\n"
        "assert 'cryptography' not in sys.modules\n"
        "assert 'starlette' not in sys.modules\n"
        "assert 'uvicorn' not in sys.modules\n"
        "assert 'cliproxycli.proxy' not in sys.modules\n"
        "assert 'cliproxycli.daemon' not in sys.modules\n"
        "assert 'cliproxycli.providers' not in sys.modules\n"
        "from cliproxycli.proxy.server import CredentialProxyServer\n"
        "assert 'h11' in sys.modules and 'cryptography' in sys.modules\n"
        "assert 'starlette' not in sys.modules and 'uvicorn' not in sys.modules\n"
        "from cliproxycli.daemon.server import CLIProxyDaemon\n"
        "assert 'starlette' in sys.modules and 'uvicorn' in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_rules_retry_after_dialer_long_cn_and_concurrent_init(
    tmp_path: Path,
) -> None:
    hdrs = ((b"Host", b"api.anthropic.com"),)
    for bad_target, code in (
        ("https://api.anthropic.com:99999/v1", 400),
        ("https://api.anthropic.com:abc/v1", 400),
        ("https://api.anthropic.com:0/v1", 403),
    ):
        with pytest.raises(PolicyError) as err:
            validate_tunnel_target_and_host("api.anthropic.com", 443, bad_target, hdrs)
        assert err.value.status_code == code

    assert parse_retry_after(((b"Retry-After", b"\xb2"),), now=1000.0) is None
    huge = parse_retry_after(((b"Retry-After", b"9" * 5000),), now=1000.0)
    assert huge is not None and huge > 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        key_dir = tmp_path / "keys"
        keys = list(pool.map(lambda _: load_signing_key(key_dir), range(4)))
        assert len(set(keys)) == 1
        ca_dir = tmp_path / "ca"
        cas = list(pool.map(lambda _: CertificateAuthority.ensure(ca_dir), range(4)))
        assert len({c.cert_path for c in cas}) == 1
        long_host = f"{'a' * 35}.{'b' * 35}.example.com"
        assert len(long_host) > 64
        ctx = cas[0].ssl_context_for_host(long_host)
        assert isinstance(ctx, ssl.SSLContext)


def test_raw_header_byte_limit_includes_start_line_whitespace_and_trailers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        prefix = b"GET /"
        suffix = b" HTTP/1.1\r\nHost: a\r\n\r\n"
        exact_target = b"a" * (MAX_HEADER_BYTES - len(prefix) - len(suffix))
        exact_req = prefix + exact_target + suffix
        assert len(exact_req) == MAX_HEADER_BYTES
        parsed = await read_request_event(
            make_server_connection(), _reader_with(exact_req)
        )
        assert parsed is not None

        for bad_req in (
            prefix + exact_target + b"a" + suffix,
            b"GET / HTTP/1.1\r\nHost: a\r\nX-Pad:" + b" " * 70000 + b"x\r\n\r\n",
        ):
            with pytest.raises(WireError) as err:
                await read_request_event(
                    make_server_connection(), _reader_with(bad_req)
                )
            assert err.value.status_code == 431

        body = b"x" * (MAX_HEADER_BYTES + 1024)
        post_head = (
            f"POST / HTTP/1.1\r\nHost: a\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii")
        body_conn = make_server_connection()
        body_reader = _reader_with(post_head + body)
        with monkeypatch.context() as mp:
            mp.setattr(wire, "MAX_HEADER_BYTES", 128)
            post_ev = await read_request_event(body_conn, body_reader)
        assert post_ev is not None
        assert await relay_request_body(body_conn, body_reader, None, len(body)) == len(
            body
        )

        with monkeypatch.context() as mp:
            mp.setattr(wire, "MAX_HEADER_BYTES", 128)
            for small_bad in (
                b"GET /" + b"a" * 120 + b" HTTP/1.1\r\nHost: a\r\n\r\n",
                b"GET /" + b"a" * 150,
            ):
                with pytest.raises(WireError) as small_err:
                    await read_request_event(
                        make_server_connection(),
                        _reader_with(small_bad),
                    )
                assert small_err.value.status_code == 431

        resp_prefix = b"HTTP/1.1 200 "
        resp_suffix = b"\r\nContent-Length: 0\r\n\r\n"
        exact_reason = b"A" * (MAX_HEADER_BYTES - len(resp_prefix) - len(resp_suffix))
        exact_resp = resp_prefix + exact_reason + resp_suffix
        assert len(exact_resp) == MAX_HEADER_BYTES
        assert (await _read_upstream_resp(exact_resp)).status_code == 200

        for bad_resp in (
            resp_prefix + exact_reason + b"A" + resp_suffix,
            b"HTTP/1.1 200 OK\r\nX-Pad:"
            + b" " * 70000
            + b"\r\nContent-Length: 0\r\n\r\n",
            b"HTTP/1.1 103 " + b"A" * 70000 + b"\r\nLink: </a.css>\r\n\r\n",
        ):
            with pytest.raises(WireError) as up_err:
                await _read_upstream_resp(bad_resp)
            assert up_err.value.status_code == 502

        chunked_req = (
            b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"0\r\nX-Pad:" + b" " * 70000 + b"\r\n\r\n"
        )
        tr_conn = make_server_connection()
        tr_reader = _reader_with(chunked_req)
        assert await read_request_event(tr_conn, tr_reader) is not None
        with pytest.raises(WireError) as tr_err:
            await relay_request_body(tr_conn, tr_reader, None, 64)
        assert tr_err.value.status_code == 431

    asyncio.run(_run())


def test_chunk_header_line_limit_enforced_without_trailing_body() -> None:
    async def _run() -> None:
        for ext_len, should_fail in (
            (MAX_HEADER_BYTES - 4, False),
            (MAX_HEADER_BYTES - 3, True),
        ):
            chunk_line = b"1;" + b"a" * ext_len + b"\r\n"
            req_c = make_server_connection()
            req_r = asyncio.StreamReader()
            req_r.feed_data(
                b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n"
            )
            assert await read_request_event(req_c, req_r) is not None
            req_r.feed_data(chunk_line)
            if should_fail:
                with pytest.raises(WireError) as ch_lim_err:
                    await relay_request_body(req_c, req_r, None, 64)
                assert ch_lim_err.value.status_code == 431
            else:
                req_r.feed_data(b"x\r\n0\r\n\r\n")
                req_r.feed_eof()
                assert await relay_request_body(req_c, req_r, None, 64) == 1

        up_ch_conn = _prepared_up_conn()
        up_ch_r = asyncio.StreamReader()
        up_ch_r.feed_data(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"1;" + b"a" * 70000 + b"\r\n"
        )
        await read_response_event(up_ch_conn, up_ch_r)
        with pytest.raises(WireError) as up_ch_err:
            await relay_response_body(
                up_ch_conn, up_ch_r, None, cast(asyncio.StreamWriter, object())
            )
        assert up_ch_err.value.status_code == 502

    asyncio.run(_run())


def test_chunked_body_streaming_avoids_per_event_trailing_data_copies() -> None:
    class _CountingConn(h11.Connection):
        def __init__(self) -> None:
            super().__init__(h11.SERVER, max_incomplete_event_size=MAX_HEADER_BYTES)
            self.trailing_reads = 0

        @property
        def trailing_data(self) -> tuple[bytes, bool]:
            self.trailing_reads += 1
            return super().trailing_data

    async def _run() -> None:
        conn = _CountingConn()
        body = b"1\r\na\r\n" * 5000 + b"0\r\n\r\n"
        raw = b"POST / HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: chunked\r\n\r\n" + body
        reader = _reader_with(raw)
        assert await read_request_event(conn, reader) is not None
        assert await relay_request_body(conn, reader, None, 10000) == 5000
        assert conn.trailing_reads <= 4

    asyncio.run(_run())


def test_ipv6_requires_public_address() -> None:
    async def _run() -> None:
        public = "64:ff9b::808:808"
        assert await resolve_public_addresses(public, 443) == [
            (socket.AF_INET6, public)
        ]
        for blocked in (
            "224.0.0.1",
            "ff02::1",
            "::ffff:224.0.0.1",
            "64:ff9b::127.0.0.1",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::808:808",
            "64:ff9b::e000:1",
            "64:ff9b::a00:1",
            "fec0::1",
        ):
            with pytest.raises(UpstreamConnectError) as err:
                await resolve_public_addresses(blocked, 443)
            assert err.value.status_code == 403

    asyncio.run(_run())


def test_unfinished_response_line_exceeds_total_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(wire, "MAX_HEADER_BYTES", 64)

    async def _run() -> None:
        reader = asyncio.StreamReader()
        reader.feed_data(b"HTTP/1.1 200 OK\r\nX: yes\r\nY: " + b"x" * 60)
        async with asyncio.timeout(1):
            with pytest.raises(WireError) as err:
                await read_response_event(make_client_connection(), reader)
        assert err.value.status_code == 502
        assert err.value.code == "headers_too_large"

    asyncio.run(_run())


def test_header_control_byte_boundaries() -> None:
    assert not wire._has_invalid_ctl(b"")
    for code in range(256):
        expected = (code < 0x20 and code != 0x09) or code == 0x7F
        assert wire._has_invalid_ctl(bytes([code])) is expected
        assert wire._has_invalid_ctl(b"ok" + bytes([code]) + b"ok") is expected

    async def _run() -> None:
        ok_req = b"GET / HTTP/1.1\r\nHost: a\r\nX-Tab: a\tb\x80\r\n\r\n"
        req = await read_request_event(make_server_connection(), _reader_with(ok_req))
        assert req is not None
        for bad in (b"\x01", b"\x08", b"\x1f", b"\x7f"):
            raw = b"GET / HTTP/1.1\r\nHost: a\r\nX-Bad: a" + bad + b"b\r\n\r\n"
            with pytest.raises(WireError) as err:
                await read_request_event(make_server_connection(), _reader_with(raw))
            assert err.value.status_code == 400
            assert err.value.code == "malformed_header"

    asyncio.run(_run())


def test_poll_h11_event_fast_path_and_validation_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeConn:
        def __init__(self, event: object) -> None:
            self._event = event

        def next_event(self) -> object:
            return self._event

    class _DataSubclass(h11.Data):
        pass

    validated: list[tuple[h11.Event, bool]] = []
    real_validate = wire._validate_event_controls

    def _spy_validate(event: h11.Event, *, is_upstream: bool) -> None:
        validated.append((event, is_upstream))
        real_validate(event, is_upstream=is_upstream)

    monkeypatch.setattr(wire, "_validate_event_controls", _spy_validate)

    for is_upstream in (False, True):
        assert (
            poll_h11_event(
                cast(h11.Connection, _FakeConn(h11.NEED_DATA)),
                is_upstream=is_upstream,
            )
            is None
        )
    assert validated == []

    for is_upstream in (False, True):
        data_ev = h11.Data(data=b"chunk")
        assert (
            poll_h11_event(
                cast(h11.Connection, _FakeConn(data_ev)),
                is_upstream=is_upstream,
            )
            is data_ev
        )
    assert validated == []

    checked_events: list[tuple[h11.Event, bool]] = [
        (h11.Request(method=b"GET", target=b"/", headers=[(b"Host", b"a")]), False),
        (h11.Response(status_code=200, reason=b"OK", headers=[]), True),
        (
            h11.InformationalResponse(status_code=100, reason=b"Continue", headers=[]),
            True,
        ),
        (h11.EndOfMessage(headers=[(b"X-Trailer", b"ok")]), True),
        (h11.EndOfMessage(headers=[(b"X-Trailer", b"ok")]), False),
        (_DataSubclass(data=b"sub"), True),
        (_DataSubclass(data=b"sub"), False),
    ]
    for ev, is_upstream in checked_events:
        assert (
            poll_h11_event(
                cast(h11.Connection, _FakeConn(ev)),
                is_upstream=is_upstream,
            )
            is ev
        )
    assert validated == checked_events

    bad_trailer = h11.EndOfMessage(headers=[(b"X-Bad", b"a\x01b")])
    for is_upstream, expected_status in ((False, 400), (True, 502)):
        with pytest.raises(WireError) as bad_err:
            poll_h11_event(
                cast(h11.Connection, _FakeConn(bad_trailer)),
                is_upstream=is_upstream,
            )
        assert bad_err.value.status_code == expected_status
        assert bad_err.value.code == "malformed_header"

    validated.clear()
    for non_event in (h11.PAUSED, object()):
        for is_upstream, expected_status in ((False, 400), (True, 502)):
            with pytest.raises(WireError) as pause_err:
                poll_h11_event(
                    cast(h11.Connection, _FakeConn(non_event)),
                    is_upstream=is_upstream,
                )
            assert pause_err.value.status_code == expected_status
            assert pause_err.value.code == "protocol_paused"
    assert validated == []
