"""Tests for transport error formatting and phase-aware dialer diagnostics."""

from __future__ import annotations

import asyncio
import errno
import socket
import ssl
import struct
from pathlib import Path
from typing import Any

import pytest
from _proxy_helpers import HOST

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
    assert "plain ssl" in format_transport_error(ssl.SSLError("plain ssl"))
    assert "plain verify" in format_transport_error(
        ssl.SSLCertVerificationError("plain verify")
    )

    assert (
        format_transport_error(socket.gaierror(-2, "Name or service not known"))
        == "Name or service not known"
    )
    assert (
        format_transport_error(ConnectionRefusedError(111, "Connection refused"))
        == "Connection refused"
    )
    assert (
        format_transport_error(
            ConnectionRefusedError(
                errno.ECONNREFUSED, "Connect call failed ('203.0.113.10', 443)"
            )
        )
        == "Connection refused: Connect call failed ('203.0.113.10', 443)"
    )
    assert format_transport_error(
        OSError(errno.ENETUNREACH, "Connect call failed ('203.0.113.10', 443)")
    ).startswith("Network is unreachable: ")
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
