"""Security, rate-limit, body-cap, revocation, expiry, and SSRF proxy tests."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    WS_UPGRADE,
    accept_websocket,
    assert_closed,
    connect_status,
    credential,
    get,
    new_lease,
    open_tls,
    proxy_config,
    running_proxy,
    send,
    serve_leases,
    tls_upstream,
    wait_zero_active,
)

from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamConnectError, resolve_public_addresses
from cliproxycli.proxy.limits import SlidingWindowRateLimiter


def test_connect_and_tunnel_policy_rejections(tmp_path: Path) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred, cx_cred = credential("l1"), credential("lcx")
        cx_lease = new_lease(
            "lcx",
            provider="codex",
            account_id="cx-1",
            chatgpt_account_id="acct-expected",
        )
        async with running_proxy(
            proxy_config(max_request_body_bytes=16),
            serve_leases(new_lease("l1"), cx_lease),
            ca,
        ) as (proxy, addr):
            with patch.object(ca, "get_ssl_context") as issue_cert:
                for request, expected in (
                    (get(f"http://{HOST}/"), 405),
                    (get(f"{HOST}:443").replace(b"GET", b"CONNECT"), 407),
                ):
                    r, w = await asyncio.open_connection(*addr)
                    head = await send(r, w, request)
                    assert head.status_code == expected
                    w.close()
                assert any(k.lower() == b"proxy-authenticate" for k, _ in head.headers)

                for target, who in (
                    ("api.anthropic.com:8443", cred),
                    ("evil.example.com:443", cred),
                    ("chatgpt.com:443", cred),
                    ("ab.chatgpt.com:443", cx_cred),
                ):
                    assert await connect_status(addr, target, who) == 403
            issue_cert.assert_not_called()

            for host, who, request, expected in (
                (HOST, cred, get("/api/oauth/../oauth/%63reate_api_key"), 403),
                (HOST, cred, get("/api/oauth/%252563reate_api_key"), 403),
                (HOST, cred, get("/api/oauth/create_api_key;v=1"), 403),
                (HOST, cred, get("/foo#/../api/oauth/create_api_key"), 400),
                (HOST, cred, get("https://evil@api.anthropic.com/v1/messages"), 400),
                (HOST, cred, get("/v1/messages", "evil.example.com"), 403),
                (
                    HOST,
                    cred,
                    b"POST /v1/messages HTTP/1.1\r\n"
                    b"Host: api.anthropic.com\r\nContent-Length: 999\r\n\r\n",
                    413,
                ),
                (
                    HOST,
                    cred,
                    b"POST /v1/messages HTTP/1.1\r\n"
                    b"Host: api.anthropic.com\r\n"
                    b"Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n",
                    400,
                ),
                (
                    "chatgpt.com",
                    cx_cred,
                    b"POST /backend-api/codex/responses HTTP/1.1\r\n"
                    b"Host: chatgpt.com\r\n"
                    b"authorization: Bearer dummy\r\n"
                    b"chatgpt-account-id: acct-spoofed\r\n\r\n",
                    403,
                ),
            ):
                r, w = await open_tls(addr, host, who, ca)
                assert (await send(r, w, request)).status_code == expected
                w.close()
            await wait_zero_active(proxy)

    asyncio.run(_run())


def test_chunked_body_cap_rate_limit_and_concurrency_limit(tmp_path: Path) -> None:
    async def _run() -> None:
        up_opened = asyncio.Event()
        up_release = asyncio.Event()

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is None:
                return
            if head.target == "/hold":
                up_opened.set()
                await up_release.wait()
            elif head.target == "/chunked":
                await reader.read(64)
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        now = [100.0]
        cfg = proxy_config(
            max_request_body_bytes=16,
            client={"max_requests_per_minute": 2, "max_concurrent_connections": 1},
        )
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(
                cfg,
                serve_leases(new_lease("l1")),
                ca,
                upstream_dialer=dial,
                rate_limiter=SlidingWindowRateLimiter(clock=lambda: now[0]),
            ) as (proxy, addr),
        ):
            r, w = await open_tls(addr, HOST, cred, ca)
            head = await send(
                r,
                w,
                b"POST /chunked HTTP/1.1\r\n"
                b"Host: api.anthropic.com\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"11\r\n" + b"x" * 17 + b"\r\n0\r\n\r\n",
            )
            assert head.status_code == 413
            w.close()
            await wait_zero_active(proxy)

            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, get("/ok"))).status_code == 200
            assert await r.readexactly(2) == b"ok"
            head = await send(r, w, get("/ok2"))
            assert head.status_code == 429
            assert any(k.lower() == b"retry-after" for k, _ in head.headers)
            w.close()
            await wait_zero_active(proxy)
            now[0] = 200.0

            r, w = await open_tls(addr, HOST, cred, ca)
            w.write(get("/hold"))
            await asyncio.wait_for(up_opened.wait(), timeout=2.0)
            assert await connect_status(addr, f"{HOST}:443", cred) == 429
            up_release.set()
            assert (await read_response_head(r)).status_code == 200
            assert await r.readexactly(2) == b"ok"
            w.close()

    asyncio.run(_run())


def test_end_and_expiry_of_the_lease_close_a_websocket(tmp_path: Path) -> None:
    async def _run() -> None:
        ws_closed = asyncio.Event()

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await read_request_head(reader)
            await accept_websocket(reader, writer)
            ws_closed.set()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        resolver = serve_leases(new_lease("l-rev"))
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(proxy_config(), resolver, ca, upstream_dialer=dial) as (
                proxy,
                addr,
            ),
        ):
            # The end of the lease closes the WebSocket at once.
            r, w = await open_tls(addr, HOST, credential("l-rev"), ca)
            assert (await send(r, w, WS_UPGRADE)).status_code == 101
            del resolver.leases["box-1", "l-rev", 1]
            assert proxy.registry.wake_lease("box-1", "l-rev", 1) == 1
            await assert_closed(r)
            await asyncio.wait_for(ws_closed.wait(), timeout=2.0)
            w.close()

            # A renewal keeps the WebSocket open, then the expiry closes it.
            ws_closed.clear()
            key = ("box-1", "l-exp", 1)
            resolver.leases[key] = new_lease("l-exp", 0.35)
            r, w = await open_tls(addr, HOST, credential("l-exp"), ca)
            assert (await send(r, w, WS_UPGRADE)).status_code == 101
            resolver.leases[key] = new_lease("l-exp", 0.70)
            await asyncio.sleep(0.45)
            assert not ws_closed.is_set()
            await assert_closed(r)
            await asyncio.wait_for(ws_closed.wait(), timeout=2.0)
            w.close()

    asyncio.run(_run())


def test_resolve_public_addresses_blocks_private_and_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()

        async def _fake_private(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))
            ]

        monkeypatch.setattr(loop, "getaddrinfo", _fake_private)
        with pytest.raises(UpstreamConnectError) as err:
            await resolve_public_addresses("api.anthropic.com", 443)
        assert err.value.status_code == 403

        async def _fake_v4_mapped(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("::ffff:127.0.0.1", 443, 0, 0),
                )
            ]

        monkeypatch.setattr(loop, "getaddrinfo", _fake_v4_mapped)
        with pytest.raises(UpstreamConnectError) as err2:
            await resolve_public_addresses("api.anthropic.com", 443)
        assert err2.value.status_code == 403

        async def _fake_public(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

        monkeypatch.setattr(loop, "getaddrinfo", _fake_public)
        addrs = await resolve_public_addresses("api.anthropic.com", 443)
        assert addrs == [(socket.AF_INET, "93.184.216.34")]

    asyncio.run(_run())
