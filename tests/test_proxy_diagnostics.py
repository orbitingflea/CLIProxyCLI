"""Tests for phase-aware proxy error diagnostics and secret-free failure logging."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import ssl
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    CLIENT_KEY,
    HOST,
    credential,
    get,
    new_lease,
    no_lost_errors,
    open_connect,
    open_tls,
    proxy_config,
    running_proxy,
    send,
    serve_leases,
    tls_upstream,
    wait_zero_active,
)

from cliproxycli.proxy import dialer as proxy_dialer
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import (
    UpstreamConnectError,
    make_safe_tls_dialer,
    resolve_public_addresses,
)
from cliproxycli.proxy.types import format_transport_error


def _reset_writer(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    writer.transport.abort()


async def _resolve_public(
    _host: str, _port: int
) -> list[tuple[socket.AddressFamily, str]]:
    return [(socket.AF_INET, "203.0.113.10")]


def _local_connector(port: int) -> Any:
    async def _connect(*_args: Any, **_kwargs: Any) -> socket.socket:
        sock = socket.create_connection(("127.0.0.1", port))
        sock.setblocking(False)
        return sock

    return _connect


async def _read_json_body(reader: asyncio.StreamReader, head: Any) -> dict[str, Any]:
    body_len = int(dict(head.headers)[b"Content-Length"])
    return json.loads(await reader.readexactly(body_len))


def test_format_transport_error_extracts_ssl_os_and_bounds_output() -> None:
    cert_err = ssl.SSLCertVerificationError(1, "verify failed")
    cert_err.reason = "CERTIFICATE_VERIFY_FAILED"
    cert_err.verify_message = "unable to get local issuer certificate"
    assert (
        format_transport_error(cert_err)
        == "CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate"
    )

    ssl_err = ssl.SSLError(1, "[SSL: HTTP_REQUEST] http request")
    ssl_err.reason = "HTTP_REQUEST"
    assert format_transport_error(ssl_err) == "HTTP_REQUEST"

    assert (
        format_transport_error(socket.gaierror(-2, "Name or service not known"))
        == "Name or service not known"
    )
    assert (
        format_transport_error(ConnectionRefusedError(111, "Connection refused"))
        == "Connection refused"
    )
    assert format_transport_error(ConnectionResetError()) == "ConnectionResetError"
    assert (
        format_transport_error(OSError(0, "bad\r\nline\x00\ttext")) == "bad line text"
    )

    bounded = format_transport_error(OSError(0, "x" * 300))
    assert len(bounded) == 200
    assert bounded.endswith("...")


def test_dialer_distinguishes_dns_and_tcp_errors_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()

        async def _dns_fail(*_args: Any, **_kwargs: Any) -> list[Any]:
            raise socket.gaierror(-2, "Name or service not known")

        with monkeypatch.context() as mp:
            mp.setattr(loop, "getaddrinfo", _dns_fail)
            with pytest.raises(UpstreamConnectError) as err:
                await resolve_public_addresses(HOST, 443)
            assert (err.value.status_code, err.value.code) == (
                502,
                "upstream_dns_error",
            )
            assert "Name or service not known" in err.value.message

        async def _dns_hang(*_args: Any, **_kwargs: Any) -> list[Any]:
            await asyncio.Event().wait()
            return []

        with monkeypatch.context() as mp:
            mp.setattr(loop, "getaddrinfo", _dns_hang)
            with pytest.raises(UpstreamConnectError) as err:
                await make_safe_tls_dialer(timeout_s=0.05)(HOST, 443)
            assert (err.value.status_code, err.value.code) == (504, "upstream_timeout")
            assert err.value.message == f"timed out resolving {HOST}"

        async def _tcp_refused(*_args: Any, **_kwargs: Any) -> socket.socket:
            raise ConnectionRefusedError(111, "Connection refused")

        with monkeypatch.context() as mp:
            mp.setattr(proxy_dialer, "resolve_public_addresses", _resolve_public)
            mp.setattr(proxy_dialer, "start_connection", _tcp_refused)
            with pytest.raises(UpstreamConnectError) as err:
                await make_safe_tls_dialer(timeout_s=1.0)(HOST, 443)
            assert (err.value.status_code, err.value.code) == (
                502,
                "upstream_connect_failed",
            )
            assert (
                err.value.message == f"failed to connect to {HOST}: Connection refused"
            )

    asyncio.run(_run())


def test_dialer_distinguishes_tls_cert_errors_and_forwards_handshake_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def _run() -> None:
        up_ca = CertificateAuthority.ensure(tmp_path / "up-ca")
        other_ca = CertificateAuthority.ensure(tmp_path / "other-ca")

        async def _noop(
            _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.close()

        tls_srv = await asyncio.start_server(
            _noop, "127.0.0.1", 0, ssl=up_ca.ssl_context_for_host(HOST)
        )
        tls_port = tls_srv.sockets[0].getsockname()[1]

        async with tls_srv:
            with monkeypatch.context() as mp:
                mp.setattr(proxy_dialer, "resolve_public_addresses", _resolve_public)
                mp.setattr(proxy_dialer, "start_connection", _local_connector(tls_port))
                wrong_ctx = ssl.create_default_context(cafile=other_ca.cert_path)
                with pytest.raises(UpstreamConnectError) as err:
                    await make_safe_tls_dialer(ssl_context=wrong_ctx, timeout_s=5.0)(
                        HOST, 443
                    )
                assert (err.value.status_code, err.value.code) == (
                    502,
                    "upstream_tls_error",
                )
                assert f"TLS handshake failed for {HOST}:" in err.value.message
                assert "CERTIFICATE_VERIFY_FAILED" in err.value.message

            seen_timeouts: list[float | None] = []
            real_open = asyncio.open_connection

            async def _spy_open(*args: Any, **kwargs: Any) -> Any:
                seen_timeouts.append(kwargs.get("ssl_handshake_timeout"))
                return await real_open(*args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(proxy_dialer, "resolve_public_addresses", _resolve_public)
                mp.setattr(proxy_dialer, "start_connection", _local_connector(tls_port))
                mp.setattr(asyncio, "open_connection", _spy_open)
                good_ctx = ssl.create_default_context(cafile=up_ca.cert_path)
                _, writer = await make_safe_tls_dialer(
                    ssl_context=good_ctx, timeout_s=120.0
                )(HOST, 443)
                writer.close()
                assert seen_timeouts == [120.0]

    asyncio.run(_run())


def test_dialer_distinguishes_tls_handshake_timeout_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        async def _hang_tls(
            _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await asyncio.sleep(5.0)
            finally:
                writer.close()

        async def _reset_tls(
            _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            _reset_writer(writer)

        hang_srv = await asyncio.start_server(_hang_tls, "127.0.0.1", 0)
        reset_srv = await asyncio.start_server(_reset_tls, "127.0.0.1", 0)
        try:
            hang_port = hang_srv.sockets[0].getsockname()[1]
            reset_port = reset_srv.sockets[0].getsockname()[1]
            with monkeypatch.context() as mp:
                mp.setattr(proxy_dialer, "resolve_public_addresses", _resolve_public)
                mp.setattr(
                    proxy_dialer, "start_connection", _local_connector(hang_port)
                )
                with pytest.raises(UpstreamConnectError) as err:
                    await make_safe_tls_dialer(timeout_s=0.08)(HOST, 443)
                assert (err.value.status_code, err.value.code) == (
                    504,
                    "upstream_timeout",
                )
                assert (
                    err.value.message == f"timed out during TLS handshake with {HOST}"
                )

            with monkeypatch.context() as mp:
                mp.setattr(proxy_dialer, "resolve_public_addresses", _resolve_public)
                mp.setattr(
                    proxy_dialer, "start_connection", _local_connector(reset_port)
                )
                with pytest.raises(UpstreamConnectError) as err:
                    await make_safe_tls_dialer(timeout_s=2.0)(HOST, 443)
                assert (err.value.status_code, err.value.code) == (
                    502,
                    "upstream_tls_error",
                )
                assert f"TLS handshake failed for {HOST}:" in err.value.message
        finally:
            hang_srv.close()
            reset_srv.close()

    asyncio.run(_run())


def test_proxy_logs_upstream_dial_and_ssrf_errors_without_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "sk-ant-real-secret-token-99999"

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        lease = new_lease("l1", token=secret_token)

        async def _tls_fail_dial(
            _host: str, _port: int
        ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
            raise UpstreamConnectError(
                502,
                "upstream_tls_error",
                f"TLS handshake failed for {HOST}: CERTIFICATE_VERIFY_FAILED",
            )

        async def _ssrf_dial(
            _host: str, _port: int
        ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
            raise UpstreamConnectError(
                403,
                "non_public_upstream_ip",
                "upstream resolved to a non-public IP address",
            )

        with caplog.at_level(logging.WARNING, logger="cliproxycli.proxy.server"):
            async with running_proxy(
                proxy_config(),
                serve_leases(lease),
                ca,
                upstream_dialer=_tls_fail_dial,
            ) as (proxy, addr):
                r, w = await open_tls(addr, HOST, cred, ca)
                head = await send(r, w, get("/v1/messages"))
                assert head.status_code == 502
                payload = await _read_json_body(r, head)
                assert payload["error"] == "upstream_tls_error"
                assert "CERTIFICATE_VERIFY_FAILED" in payload["message"]
                w.close()
                await wait_zero_active(proxy)

            async with running_proxy(
                proxy_config(),
                serve_leases(lease),
                ca,
                upstream_dialer=_ssrf_dial,
            ) as (proxy, addr):
                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, get("/v1/messages"))).status_code == 403
                w.close()
                await wait_zero_active(proxy)

        messages = [rec.getMessage() for rec in caplog.records]
        assert any(
            "code=upstream_tls_error" in m and "client=box-1" in m for m in messages
        )
        assert any(
            "code=non_public_upstream_ip" in m and "status=403" in m for m in messages
        )
        assert all(secret_token not in m and CLIENT_KEY not in m for m in messages)

    asyncio.run(_run())


def test_proxy_logs_upstream_head_and_midstream_resets_without_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "sk-ant-real-secret-token-88888"

    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        lease = new_lease("l1", token=secret_token)

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is None:
                return
            if head.target == "/reset-head":
                _reset_writer(writer)
                return
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"5\r\nhello\r\n"
            )
            await writer.drain()
            await asyncio.sleep(0.02)
            _reset_writer(writer)

        with caplog.at_level(logging.WARNING, logger="cliproxycli.proxy.server"):
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(), serve_leases(lease), ca, upstream_dialer=dial
                ) as (proxy, addr),
            ):
                r, w = await open_tls(addr, HOST, cred, ca)
                head = await send(r, w, get("/reset-head"))
                assert head.status_code == 502
                payload = await _read_json_body(r, head)
                assert payload["error"] == "bad_gateway"
                assert payload["message"]
                w.close()
                await wait_zero_active(proxy)

                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, get("/reset-midstream"))).status_code == 200
                assert await r.readexactly(10) == b"5\r\nhello\r\n"
                assert await r.read() == b""
                w.close()
                await wait_zero_active(proxy)

        messages = [rec.getMessage() for rec in caplog.records]
        assert any(
            "proxy error" in m and "code=bad_gateway" in m and "account=cl-1" in m
            for m in messages
        )
        assert any(
            "proxy mid-stream error" in m and "code=bad_gateway" in m for m in messages
        )
        assert all(secret_token not in m and CLIENT_KEY not in m for m in messages)

    asyncio.run(_run())


def test_proxy_logs_client_tls_errors_and_timeouts_without_revocation_noise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        resolver = serve_leases(new_lease("l1"))
        cfg = replace(proxy_config(), client_timeout_s=0.08)

        with (
            no_lost_errors(),
            caplog.at_level(logging.WARNING, logger="cliproxycli.proxy.server"),
        ):
            async with running_proxy(cfg, resolver, ca) as (proxy, addr):
                r, w = await open_connect(addr, HOST, cred)
                w.write(b"GET /not-tls HTTP/1.1\r\nHost: api.anthropic.com\r\n\r\n")
                await w.drain()
                assert await asyncio.wait_for(r.read(), timeout=2.0) == b""
                w.close()
                await wait_zero_active(proxy)

                r, w = await open_connect(addr, HOST, cred)
                assert await asyncio.wait_for(r.read(), timeout=2.0) == b""
                w.close()
                await wait_zero_active(proxy)

                messages = [rec.getMessage() for rec in caplog.records]
                assert any(
                    "proxy client TLS error" in m and "HTTP_REQUEST" in m
                    for m in messages
                )
                assert any(
                    "proxy client TLS error" in m and "handshake timed out" in m
                    for m in messages
                )

                caplog.clear()
                r, w = await open_connect(addr, HOST, cred)
                await asyncio.sleep(0.01)
                resolver.leases.clear()
                proxy.registry.wake_lease("box-1", "l1", 1)
                assert await asyncio.wait_for(r.read(), timeout=2.0) == b""
                w.close()
                await wait_zero_active(proxy)
                assert caplog.records == []

    asyncio.run(_run())


def test_proxy_client_4xx_and_disconnects_avoid_warning_and_secret_leaks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        async def _slow_stream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            if await read_request_head(reader) is None:
                return
            writer.write(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n"
            )
            await writer.drain()
            await asyncio.sleep(5.0)

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        cfg = proxy_config(denied_path_prefixes={"claude": ["/blocked"]})
        with caplog.at_level(logging.DEBUG, logger="cliproxycli.proxy.server"):
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _slow_stream}) as dial,
                running_proxy(
                    cfg, serve_leases(new_lease("l1")), ca, upstream_dialer=dial
                ) as (proxy, addr),
            ):
                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, get("/blocked"))).status_code == 403
                w.close()
                await wait_zero_active(proxy)

                r, w = await asyncio.open_connection(*addr)
                w.write(
                    f"CONNECT {HOST}:443 HTTP/1.1\r\n"
                    f"BadLineWithSecret {CLIENT_KEY}\r\n\r\n".encode("ascii")
                )
                await w.drain()
                assert (await read_response_head(r)).status_code == 400
                w.close()
                await wait_zero_active(proxy)

                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, get("/stream"))).status_code == 200
                assert await r.readexactly(10) == b"5\r\nhello\r\n"
                w.close()
                await wait_zero_active(proxy)

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == []
        debug_msgs = [r.getMessage() for r in caplog.records]
        assert any("code=path_denied" in m for m in debug_msgs)
        assert any("code=bad_request" in m for m in debug_msgs)
        assert all(CLIENT_KEY not in m for m in debug_msgs)

    asyncio.run(_run())
