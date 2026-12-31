"""TLS handshake revocation, reload, stop, and in-tunnel framing regression tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from _http_helpers import RawRequestHead, read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    WS_ACCEPT,
    WS_UPGRADE,
    HeldDialer,
    assert_closed,
    credential,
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

from cliproxycli.proxy.ca import CertificateAuthority


def test_revocation_reload_and_stop_during_start_tls(tmp_path: Path) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        lease = new_lease("l1")
        resolver = serve_leases(lease)
        async with running_proxy(proxy_config(), resolver, ca) as (proxy, addr):
            # Malformed first request inside established TLS still returns HTTP 400.
            r, w = await open_tls(addr, HOST, cred, ca)
            head = await send(r, w, b"GET / HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n")
            assert head.status_code == 400
            w.close()
            await wait_zero_active(proxy)

            # A revocation during start_tls closes cleanly with no plaintext 500.
            r, w = await open_connect(addr, HOST, cred)
            await asyncio.sleep(0.03)
            resolver.leases.clear()
            assert proxy.registry.wake_lease("box-1", "l1", 1) == 1
            await assert_closed(r)
            w.close()
            await wait_zero_active(proxy)

            # A reload without the client during start_tls closes cleanly.
            resolver.leases["box-1", "l1", 1] = lease
            r, w = await open_connect(addr, HOST, cred)
            await asyncio.sleep(0.03)
            proxy.apply_config(replace(proxy.config, clients=()))
            await assert_closed(r)
            w.close()
            await wait_zero_active(proxy)

            # A stop during start_tls closes cleanly.
            proxy.apply_config(proxy_config())
            r, w = await open_connect(addr, HOST, cred)
            await asyncio.sleep(0.03)
            await proxy.stop()
            await assert_closed(r)
            w.close()
            assert proxy.registry.total_active() == 0

    async def _checked() -> None:
        with no_lost_errors():
            await _run()

    asyncio.run(_checked())


def test_slow_dial_renewal_bad_101_and_coalesced_websocket(tmp_path: Path) -> None:
    async def _run() -> None:
        received: list[RawRequestHead] = []

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is None:
                return
            received.append(head)
            if head.target == "/bad-101":
                writer.write(
                    b"HTTP/1.1 101 Switching Protocols\r\n"
                    b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n"
                )
            elif head.target == "/ws":
                writer.write(WS_ACCEPT + b"HELLO_WS")
                writer.write((await reader.readexactly(4)).upper())
            else:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        now = [1000.0]
        lease = replace(new_lease("l1", token="real-v1"), expires_at=1010.0)
        resolver = serve_leases(lease)
        resolver.clock = lambda: now[0]
        async with tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial:
            held = HeldDialer(dial)
            async with running_proxy(
                proxy_config(),
                resolver,
                ca,
                upstream_dialer=held,
                clock=lambda: now[0],
            ) as (_, addr):
                # A lease that is renewed during a slow dial stays usable.
                held.hold = True
                r, w = await open_tls(addr, HOST, cred, ca)
                w.write(
                    b"GET /ok HTTP/1.1\r\nHost: api.anthropic.com\r\n"
                    b"Authorization: Bearer placeholder\r\n\r\n"
                )
                await asyncio.wait_for(held.started.wait(), timeout=2.0)
                now[0] = 1015.0
                resolver.leases["box-1", "l1", 1] = replace(
                    lease, access_token="real-v2", expires_at=1600.0
                )
                held.release.set()
                assert (await read_response_head(r)).status_code == 200
                assert await r.readexactly(2) == b"ok"
                w.close()
                assert dict(received[0].headers)[b"Authorization"] == b"Bearer real-v2"
                held.hold = False

                # Forbidden framing on a 101 returns 502.
                r, w = await open_tls(addr, HOST, cred, ca)
                head = await send(r, w, WS_UPGRADE.replace(b"/ws", b"/bad-101"))
                assert head.status_code == 502
                w.close()

                # A first frame that comes with the 101 is not lost.
                r, w = await open_tls(addr, HOST, cred, ca)
                assert (await send(r, w, WS_UPGRADE)).status_code == 101
                hello = await asyncio.wait_for(r.readexactly(8), timeout=2.0)
                assert hello == b"HELLO_WS"
                w.write(b"ping")
                assert await asyncio.wait_for(r.readexactly(4), timeout=2.0) == b"PING"
                w.close()

    asyncio.run(_run())
