"""Tests for secret-free proxy gateway and client TLS failure logging."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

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

from cliproxycli.proxy import server as proxy_server
from cliproxycli.proxy._tunnel import TunnelRuntime
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamConnectError


def _reset_writer(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    writer.transport.abort()


async def _read_json_body(reader: asyncio.StreamReader, head: Any) -> dict[str, Any]:
    body_len = int(dict(head.headers)[b"Content-Length"])
    return json.loads(await reader.readexactly(body_len))


def test_proxy_logs_upstream_dial_and_ssrf_errors_without_secrets(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "real-claude-token-99999"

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


def test_proxy_logs_upstream_head_and_midstream_errors_without_wire_leaks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "real-claude-token-88888"
    wire_secret = "upstream-private-chunk-77777"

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
            if head.target == "/bad-chunk":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{wire_secret}\r\n".encode("ascii")
                )
                await writer.drain()
                writer.close()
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

                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, get("/bad-chunk"))).status_code == 200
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
        assert all(
            secret_token not in m and wire_secret not in m and CLIENT_KEY not in m
            for m in messages
        )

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


def test_proxy_client_rejections_and_disconnects_avoid_warning_and_leaks(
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

                r, w = await asyncio.open_connection(*addr)
                w.write(f"CONNECT {HOST}:443 HTTP/2.0\r\n\r\n".encode("ascii"))
                await w.drain()
                assert (await read_response_head(r)).status_code == 505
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
        assert any("code=unsupported_version" in m for m in debug_msgs)
        assert all(CLIENT_KEY not in m for m in debug_msgs)

    asyncio.run(_run())


def test_post_handshake_timeout_is_not_classified_as_tls_handshake(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = TunnelRuntime(
        HOST,
        443,
        cast(asyncio.StreamReader, None),
        cast(asyncio.StreamWriter, None),
        CLIENT_KEY,
        tls_established=True,
        response_started=True,
    )
    with caplog.at_level(logging.WARNING, logger="cliproxycli.proxy.server"):
        proxy_server._log_transport_error(None, runtime, TimeoutError("ETIMEDOUT"))
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1
    assert "proxy timeout" in messages[0]
    assert "handshake timed out" not in messages[0]
