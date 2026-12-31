"""Tunnel, revocation, key-rotation and reload hardening tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    WS_UPGRADE,
    HeldDialer,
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


def test_tunnel_trace_expect_truncated_body_conn_close_and_ws_eof(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ws_up_closed = asyncio.Event()

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            assert head is not None
            if head.target == "/trunc":
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\npart")
            elif head.target == "/expect":
                body = await reader.readexactly(5)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n" + body)
            elif head.target == "/close":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\n"
                    b"Content-Length: 3\r\n\r\nbye"
                )
            elif head.target == "/ws":
                await accept_websocket(reader, writer)
                ws_up_closed.set()
            await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(
                proxy_config(), serve_leases(new_lease("l1")), ca, upstream_dialer=dial
            ) as (proxy, addr),
        ):
            r, w = await open_tls(addr, HOST, cred, ca)
            head = await send(r, w, get("/v1").replace(b"GET", b"TRACE"))
            assert head.status_code == 405
            w.close()

            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, get("/trunc"))).status_code == 200
            assert await asyncio.wait_for(r.read(), timeout=2.0) == b"part"
            w.close()

            r, w = await open_tls(addr, HOST, cred, ca)
            w.write(
                b"POST /expect HTTP/1.1\r\nHost: api.anthropic.com\r\n"
                b"Expect: 100-continue\r\nContent-Length: 5\r\n\r\n"
            )
            h100 = await asyncio.wait_for(read_response_head(r), timeout=2.0)
            assert h100.status_code == 100
            w.write(b"hello")
            h200 = await asyncio.wait_for(read_response_head(r), timeout=2.0)
            assert h200.status_code == 200
            assert await asyncio.wait_for(r.readexactly(5), timeout=2.0) == b"hello"
            w.close()

            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, get("/close"))).status_code == 200
            assert await asyncio.wait_for(r.read(), timeout=2.0) == b"bye"
            w.close()
            await wait_zero_active(proxy)

            r, w = await open_tls(addr, HOST, cred, ca)
            assert (await send(r, w, WS_UPGRADE)).status_code == 101
            assert proxy.registry.total_active() == 1
            w.close()
            await asyncio.wait_for(ws_up_closed.wait(), timeout=2.0)
            await wait_zero_active(proxy)

    asyncio.run(_run())


def test_revocation_during_dial_watchdog_error_rotation_and_stop(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        received: list[str] = []

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is not None:
                received.append(head.target)
                await accept_websocket(reader, writer)

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        resolver = serve_leases(new_lease("l-dial"), new_lease("l-rot"))
        async with tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial:
            held = HeldDialer(dial)
            async with running_proxy(
                proxy_config(), resolver, ca, upstream_dialer=held
            ) as (proxy, addr):
                # A lease that ends during the dial sends nothing upstream.
                held.hold = True
                r, w = await open_tls(addr, HOST, credential("l-dial"), ca)
                w.write(get("/after-revoke"))
                await asyncio.wait_for(held.started.wait(), timeout=2.0)
                del resolver.leases["box-1", "l-dial", 1]
                assert proxy.registry.wake_lease("box-1", "l-dial", 1) == 1
                held.release.set()
                await assert_closed(r)
                w.close()
                await asyncio.sleep(0.05)
                assert received == []
                held.hold = False

                # An error in the lease check closes the tunnel.
                resolver.leases["box-1", "l-wd", 1] = new_lease("l-wd", 0.4)
                r, w = await open_tls(addr, HOST, credential("l-wd"), ca)
                assert (await send(r, w, WS_UPGRADE)).status_code == 101
                resolver.raise_next = True
                await assert_closed(r)
                assert resolver.raise_count >= 1
                w.close()
                resolver.raise_next = False

                # A new client key, set from another thread, ends the old one.
                old = credential("l-rot")
                r, w = await open_tls(addr, HOST, old, ca)
                assert (await send(r, w, WS_UPGRADE)).status_code == 101
                new_key = "client-key-bravo-0123456789"
                await asyncio.to_thread(proxy.apply_config, proxy_config(key=new_key))
                await assert_closed(r)
                w.close()
                assert await connect_status(addr, f"{HOST}:443", old) == 407

                r, w = await open_tls(addr, HOST, credential("l-rot", new_key), ca)
                assert (await send(r, w, WS_UPGRADE)).status_code == 101
                await proxy.stop()
                await assert_closed(r)
                w.close()
                assert proxy.bound_address is None

    asyncio.run(_run())
