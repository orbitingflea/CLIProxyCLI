"""Regression tests for proxy tunnel lifetime, account binding, and dial rechecks."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import struct
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from _http_helpers import read_request_head, read_response_head
from _proxy_helpers import (
    HOST,
    WS_ACCEPT,
    WS_UPGRADE,
    Streams,
    accept_websocket,
    assert_closed,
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

from cliproxycli.proxy.ca import CertificateAuthority


def test_pre_tls_lease_expiry_releases_slot_cleanly(tmp_path: Path) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        await ca.get_ssl_context(HOST)
        limit = {"max_concurrent_connections": 1}
        async with running_proxy(
            proxy_config(client=limit, account=limit),
            serve_leases(new_lease("l-exp", 0.2), new_lease("l-next")),
            ca,
        ) as (proxy, addr):
            r, w = await open_connect(addr, HOST, credential("l-exp"))
            await assert_closed(r)
            w.close()
            await wait_zero_active(proxy)

            _, w = await open_connect(addr, HOST, credential("l-next"))
            w.close()
            await wait_zero_active(proxy)

    async def _checked() -> None:
        with no_lost_errors():
            await _run()

    asyncio.run(_checked())


def test_account_switch_between_connect_and_request_rejected(tmp_path: Path) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        lease = new_lease("l-sw")
        resolver = serve_leases(lease)
        async with running_proxy(proxy_config(), resolver, ca) as (proxy, addr):
            r, w = await open_tls(addr, HOST, credential("l-sw"), ca)
            resolver.leases["box-1", "l-sw", 1] = replace(lease, account_id="cl-2")
            async with asyncio.timeout(2.0):
                assert (await send(r, w, get("/after-switch"))).status_code == 403
            w.close()
            await wait_zero_active(proxy)

    asyncio.run(_run())


def test_unexpired_slow_dial_rechecks_denied_path_and_account_switch(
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
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l-dial")
        lease = new_lease("l-dial")
        resolver = serve_leases(lease)
        during_dial: list[Callable[[], None]] = []

        async def _dial(host: str, port: int) -> Streams:
            if during_dial:
                during_dial.pop()()
            return await dial(host, port)

        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(proxy_config(), resolver, ca, upstream_dialer=_dial) as (
                proxy,
                addr,
            ),
        ):
            denied = proxy_config(denied_path_prefixes={"claude": ["/blocked"]})
            during_dial.append(lambda: proxy.apply_config(denied))
            r, w = await open_tls(addr, HOST, cred, ca)
            w.write(get("/blocked"))
            await assert_closed(r)
            w.close()

            r, w = await open_tls(addr, HOST, cred, ca)
            w.write(get("/allowed"))
            head = await asyncio.wait_for(read_response_head(r), timeout=2.0)
            assert head.status_code == 200
            assert await r.readexactly(2) == b"ok"
            w.close()

            switched = {("box-1", "l-dial", 1): replace(lease, account_id="cl-2")}
            during_dial.append(lambda: resolver.leases.update(switched))
            r, w = await open_tls(addr, HOST, cred, ca)
            w.write(get("/switched"))
            await assert_closed(r)
            w.close()
            assert received == ["/allowed"]

    asyncio.run(_run())


def test_watchdog_closes_tunnel_when_renewal_switches_account(tmp_path: Path) -> None:
    async def _run() -> None:
        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await read_request_head(reader)
            await accept_websocket(reader, writer)

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        resolver = serve_leases(new_lease("l1", 0.35))
        async with (
            tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
            running_proxy(proxy_config(), resolver, ca, upstream_dialer=dial) as (
                proxy,
                addr,
            ),
        ):
            r, w = await open_tls(addr, HOST, credential("l1"), ca)
            assert (await send(r, w, WS_UPGRADE)).status_code == 101
            resolver.leases["box-1", "l1", 1] = new_lease(
                "l1", account_id="cl-2", token="real-tok-2"
            )
            await assert_closed(r)
            w.close()
            await wait_zero_active(proxy)

    asyncio.run(_run())


def test_client_disconnect_aborts_silent_upstream_and_releases_slot(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        upstream_received: dict[str, asyncio.Event] = {
            "/head": asyncio.Event(),
            "/rst": asyncio.Event(),
        }
        upstream_closed: dict[str, asyncio.Event] = {
            "/head": asyncio.Event(),
            "/body": asyncio.Event(),
            "/rst": asyncio.Event(),
        }
        release_blackhole = asyncio.Event()

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is None:
                return
            if head.target in upstream_received:
                upstream_received[head.target].set()
            if head.target in ("/body", "/blackhole"):
                writer.write(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    b"5\r\nhello\r\n"
                )
                await writer.drain()
            if head.target == "/blackhole":
                assert isinstance(writer.transport, asyncio.ReadTransport)
                writer.transport.pause_reading()
                await release_blackhole.wait()
                with contextlib.suppress(Exception):
                    writer.transport.abort()
                return
            with contextlib.suppress(OSError):
                await reader.read()
            if head.target in upstream_closed:
                upstream_closed[head.target].set()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        limit = {"max_concurrent_connections": 1}
        with no_lost_errors():
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(
                        client=limit,
                        account=limit,
                        upstream_response_timeout_s=300.0,
                    ),
                    serve_leases(new_lease("l1", 3600.0)),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                try:
                    for path in ("/head", "/body", "/blackhole", "/rst"):
                        r, w = await open_tls(addr, HOST, cred, ca)
                        w.write(get(path))
                        await w.drain()
                        if path in ("/body", "/blackhole"):
                            head = await asyncio.wait_for(
                                read_response_head(r), timeout=2.0
                            )
                            assert head.status_code == 200
                            assert (
                                await asyncio.wait_for(r.readexactly(8), timeout=2.0)
                                == b"5\r\nhello"
                            )
                        else:
                            await asyncio.wait_for(
                                upstream_received[path].wait(), timeout=2.0
                            )
                        if path == "/rst":
                            sock = w.get_extra_info("socket")
                            sock.setsockopt(
                                socket.SOL_SOCKET,
                                socket.SO_LINGER,
                                struct.pack("ii", 1, 0),
                            )
                            w.transport.abort()
                        else:
                            w.close()
                        await wait_zero_active(proxy)
                        if path in upstream_closed:
                            await asyncio.wait_for(
                                upstream_closed[path].wait(), timeout=2.0
                            )
                finally:
                    release_blackhole.set()

    asyncio.run(_run())


def test_keepalive_and_pipelined_requests_survive_client_close_watcher(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            while (head := await read_request_head(reader)) is not None:
                body = head.target.encode("ascii")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: "
                    + str(len(body)).encode("ascii")
                    + b"\r\n\r\n"
                    + body
                )
                await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        with no_lost_errors():
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(),
                    serve_leases(new_lease("l1", 3600.0)),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                r, w = await open_tls(addr, HOST, cred, ca)
                for idx in range(3):
                    path = f"/ka-{idx}"
                    head = await send(r, w, get(path))
                    assert head.status_code == 200
                    assert await r.readexactly(len(path)) == path.encode("ascii")
                w.write(get("/pipe-1") + get("/pipe-2"))
                await w.drain()
                for expected in (b"/pipe-1", b"/pipe-2"):
                    head = await asyncio.wait_for(read_response_head(r), timeout=2.0)
                    assert head.status_code == 200
                    assert await r.readexactly(len(expected)) == expected
                w.close()
                await wait_zero_active(proxy)

    asyncio.run(_run())


def test_upgraded_websocket_drains_buffered_client_bytes_on_close(
    tmp_path: Path,
) -> None:
    payload = b"x" * (2 * 1024 * 1024)
    received = bytearray()

    async def _run() -> None:
        done = asyncio.Event()

        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            assert await read_request_head(reader) is not None
            writer.write(WS_ACCEPT)
            await writer.drain()
            while chunk := await reader.read(32768):
                received.extend(chunk)
                await asyncio.sleep(0.001)
            done.set()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        with no_lost_errors():
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(),
                    serve_leases(new_lease("l1", 3600.0)),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                r, w = await open_tls(addr, HOST, cred, ca)
                head = await send(r, w, WS_UPGRADE)
                assert head.status_code == 101
                w.write(payload)
                await w.drain()
                w.close()
                await asyncio.wait_for(done.wait(), timeout=10.0)
                await wait_zero_active(proxy)
        assert len(received) == len(payload)

    asyncio.run(_run())


def test_disconnect_racing_response_head_logs_no_unhandled_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            if head is None:
                return
            await asyncio.sleep(0.005)
            with contextlib.suppress(OSError):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        with (
            no_lost_errors(),
            caplog.at_level(logging.ERROR, logger="cliproxycli.proxy.server"),
        ):
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(),
                    serve_leases(new_lease("l1", 3600.0)),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                for delay_ms in (0, 2, 4, 5, 6, 8):
                    _r, w = await open_tls(addr, HOST, cred, ca)
                    w.write(get(f"/race-{delay_ms}"))
                    await w.drain()
                    await asyncio.sleep(delay_ms / 1000.0)
                    w.close()
                    await wait_zero_active(proxy)

    asyncio.run(_run())
    assert not caplog.records


def test_disconnect_during_streaming_body_logs_no_unhandled_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        async def _upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            if await read_request_head(reader) is None:
                return
            with contextlib.suppress(OSError):
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                )
                for _ in range(40):
                    writer.write(b"c8\r\n" + b"d" * 200 + b"\r\n")
                    await writer.drain()
                    await asyncio.sleep(0.002)
                writer.write(b"0\r\n\r\n")
                await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        cred = credential("l1")
        with (
            no_lost_errors(),
            caplog.at_level(logging.ERROR, logger="cliproxycli.proxy.server"),
        ):
            async with (
                tls_upstream(tmp_path / "up-state", {HOST: _upstream}) as dial,
                running_proxy(
                    proxy_config(),
                    serve_leases(new_lease("l1", 3600.0)),
                    ca,
                    upstream_dialer=dial,
                ) as (proxy, addr),
            ):
                for idx in range(30):
                    r, w = await open_tls(addr, HOST, cred, ca)
                    await send(r, w, get(f"/stream-{idx}"))
                    await asyncio.sleep(0.002 * (idx % 5 + 1))
                    if idx % 2:
                        w.close()
                    else:
                        w.transport.abort()
                    await wait_zero_active(proxy)

    asyncio.run(_run())
    assert not caplog.records
