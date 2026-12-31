"""Connection cleanup, timeout, and fail-loud reset tests for the hook forwarder."""

from __future__ import annotations

import asyncio
import socket
import threading
from collections.abc import Generator, Iterator
from contextlib import AsyncExitStack, closing, contextmanager

import pytest
from test_hook_forwarder import (
    _END,
    _LOCAL,
    _client,
    _listener,
    _read,
    _running_forwarder,
)

from cliproxycli.hook import forwarder as service
from cliproxycli.hook.launch import resolve_proxy_host_port
from cliproxycli.hook.state import HookConfig

_WAIT_LIMIT_S = 20.0


class _FakeLoopClock:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        done = threading.Event()

        def _hop(remaining: int) -> None:
            if remaining <= 0:
                done.set()
            else:
                self.loop.call_soon(_hop, remaining - 1)

        def _bump() -> None:
            self.t += dt
            self.loop.call_soon(_hop, 3)

        self.loop.call_soon_threadsafe(self.loop.call_soon, _bump)
        assert done.wait(_WAIT_LIMIT_S)


def _watch_backpressure(
    monkeypatch: pytest.MonkeyPatch, loop: asyncio.AbstractEventLoop
) -> threading.Event:
    blocked = threading.Event()
    real_drain = asyncio.StreamWriter.drain

    async def spy_drain(writer: asyncio.StreamWriter) -> None:
        if (
            asyncio.get_running_loop() is loop
            and writer.transport.get_write_buffer_size() > 0
        ):
            loop.call_soon(blocked.set)
        await real_drain(writer)

    monkeypatch.setattr(asyncio.StreamWriter, "drain", spy_drain)
    return blocked


def _watch_finish(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    entered = threading.Event()
    orig_finish = service._Channel.finish

    async def spy_finish(self: service._Channel, task: asyncio.Task[None]) -> None:
        asyncio.get_running_loop().call_soon(entered.set)
        await orig_finish(self, task)

    monkeypatch.setattr(service._Channel, "finish", spy_finish)
    return entered


@contextmanager
def _connect_tunnel(cfg: HookConfig) -> Generator[tuple[socket.socket, socket.socket]]:
    with _listener() as origin, _client(cfg, "codex") as client:
        target = f"{_LOCAL}:{origin.getsockname()[1]}"
        client.sendall(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
        with origin.accept()[0] as remote:
            remote.settimeout(_WAIT_LIMIT_S)
            assert _read(client, _END).split()[1] == b"200"
            yield client, remote


@pytest.fixture(scope="module")
def forwarder() -> Iterator[tuple[HookConfig, _FakeLoopClock]]:
    clock: _FakeLoopClock | None = None
    with pytest.MonkeyPatch.context() as mp:

        def _attach(loop: asyncio.AbstractEventLoop) -> None:
            nonlocal clock
            clock = _FakeLoopClock(loop)
            mp.setattr(loop, "time", clock)

        with _running_forwarder(_attach) as (cfg, _):
            assert clock is not None
            yield cfg, clock


@pytest.mark.parametrize("first", ["client", "origin"])
def test_half_close_expires_only_after_reverse_traffic_stops(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    monkeypatch: pytest.MonkeyPatch,
    first: str,
) -> None:
    cfg, clock = forwarder
    in_finish = _watch_finish(monkeypatch)
    with _connect_tunnel(cfg) as (client, remote):
        receiver, sender = (remote, client) if first == "origin" else (client, remote)
        receiver.shutdown(socket.SHUT_WR)
        assert sender.recv(1) == b""
        assert in_finish.wait(_WAIT_LIMIT_S)
        for _ in range(4):
            clock.advance(service._IDLE_TIMEOUT / 3)
            sender.sendall(b"x")
            assert receiver.recv(1) == b"x"
        clock.advance(service._IDLE_TIMEOUT + 1)
        with pytest.raises(ConnectionError):
            receiver.recv(1)


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(0, id="stalled"),
        pytest.param(1310720, id="reading"),
    ],
)
def test_half_closed_tunnel_with_queued_writes(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    cfg, clock = forwarder
    address = resolve_proxy_host_port(cfg, {}, "codex")
    blocked = _watch_backpressure(monkeypatch, clock.loop)
    in_finish = _watch_finish(monkeypatch)

    async def exercise(host: socket.socket) -> None:
        async with asyncio.timeout(_WAIT_LIMIT_S), AsyncExitStack() as stack:
            sock = stack.enter_context(socket.socket())
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            sock.setblocking(False)
            await asyncio.get_running_loop().sock_connect(sock, address)
            reader, client = await asyncio.open_connection(sock=sock, limit=4096)
            with closing(client):
                target = f"{_LOCAL}:{host.getsockname()[1]}"
                client.write(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
                assert (await reader.readuntil(_END)).split()[1] == b"200"
                remote, origin = await asyncio.open_connection(sock=host.accept()[0])
                client.write_eof()
                assert await remote.read(1) == b""
                assert await asyncio.to_thread(in_finish.wait, _WAIT_LIMIT_S)
                payload = b"x" * (6 * 1024 * 1024)
                try:
                    if size:
                        origin.write(payload)
                        origin.write_eof()
                        assert await asyncio.to_thread(blocked.wait, _WAIT_LIMIT_S)
                        for _ in range(4):
                            await asyncio.to_thread(
                                clock.advance, service._IDLE_TIMEOUT / 3
                            )
                            await reader.readexactly(size)
                        assert await reader.read() == payload[4 * size :]
                    else:

                        async def advance_when_blocked() -> None:
                            assert await asyncio.to_thread(blocked.wait, _WAIT_LIMIT_S)
                            await asyncio.to_thread(
                                clock.advance, service._IDLE_TIMEOUT + 1
                            )

                        advancer = asyncio.create_task(advance_when_blocked())
                        try:
                            with pytest.raises(ConnectionError):
                                while True:
                                    origin.write(payload)
                                    await origin.drain()
                            await advancer
                            with pytest.raises(ConnectionError):
                                await reader.read()
                        finally:
                            advancer.cancel()
                finally:
                    origin.transport.abort()

    with _listener() as host:
        asyncio.run(exercise(host))


@pytest.mark.parametrize(
    "half_close",
    [
        pytest.param(True, id="blocked-half-close"),
        pytest.param(False, id="blocked-open"),
    ],
)
def test_stalled_upload_expires_with_small_rcvbuf(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    monkeypatch: pytest.MonkeyPatch,
    half_close: bool,
) -> None:
    cfg, clock = forwarder
    address = resolve_proxy_host_port(cfg, {}, "codex")
    blocked = _watch_backpressure(monkeypatch, clock.loop)

    async def exercise() -> None:
        async with asyncio.timeout(_WAIT_LIMIT_S), AsyncExitStack() as stack:
            origin = stack.enter_context(socket.socket())
            origin.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
            origin.bind((_LOCAL, 0))
            origin.listen()
            origin.setblocking(False)
            reader, client = await asyncio.open_connection(*address)
            with closing(client):
                target = f"{_LOCAL}:{origin.getsockname()[1]}"
                client.write(f"CONNECT {target} HTTP/1.1".encode() + _END)
                assert (await reader.readuntil(_END)).split()[1] == b"200"
                client.write(b"x" * (6 * 1024 * 1024))
                if half_close:
                    client.write_eof()
                conn, _ = await asyncio.get_running_loop().sock_accept(origin)
                with conn:
                    assert await asyncio.to_thread(blocked.wait, _WAIT_LIMIT_S)
                    await asyncio.to_thread(clock.advance, service._IDLE_TIMEOUT + 1)
                    with pytest.raises(ConnectionError):
                        await reader.read(1)

    asyncio.run(exercise())


@pytest.mark.parametrize("half_close", [False, True])
def test_upstream_reset_fails_loudly(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    half_close: bool,
) -> None:
    cfg, _ = forwarder
    with _listener() as origin, _client(cfg, "codex") as client:
        target = f"{_LOCAL}:{origin.getsockname()[1]}"
        client.sendall(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
        assert _read(client, _END).split()[1] == b"200"
        if half_close:
            client.shutdown(socket.SHUT_WR)
        with origin.accept()[0] as remote:
            remote.sendall(b"partial")
            assert _read(client, b"partial").endswith(b"partial")
            remote.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, service._RST_LINGER)
        with pytest.raises(ConnectionError):
            client.recv(1)


def test_completed_direction_survives_reverse_timeout(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, clock = forwarder
    in_finish = _watch_finish(monkeypatch)
    with _connect_tunnel(cfg) as (client, remote):
        remote.sendall(b"complete-payload")
        remote.shutdown(socket.SHUT_WR)
        assert in_finish.wait(_WAIT_LIMIT_S)
        clock.advance(service._IDLE_TIMEOUT + 1)
        with pytest.raises(ConnectionError):
            remote.recv(1)
        with client.makefile("rb") as stream:
            assert stream.read() == b"complete-payload"


def test_slow_drain_refreshes_half_close_activity(
    forwarder: tuple[HookConfig, _FakeLoopClock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, clock = forwarder
    in_finish = _watch_finish(monkeypatch)
    real_drain = asyncio.StreamWriter.drain
    drained = threading.Event()
    slowed = False

    async def slow_drain(writer: asyncio.StreamWriter) -> None:
        nonlocal slowed
        await real_drain(writer)
        if not slowed and asyncio.get_running_loop() is clock.loop:
            slowed = True
            clock.t += service._IDLE_TIMEOUT * 0.7
            await asyncio.sleep(0)
            clock.loop.call_soon(drained.set)

    with _connect_tunnel(cfg) as (client, remote):
        client.shutdown(socket.SHUT_WR)
        assert remote.recv(1) == b""
        assert in_finish.wait(_WAIT_LIMIT_S)
        monkeypatch.setattr(asyncio.StreamWriter, "drain", slow_drain)
        remote.sendall(b"first")
        assert drained.wait(_WAIT_LIMIT_S)
        clock.advance(service._IDLE_TIMEOUT * 0.5)
        remote.sendall(b"second")
        remote.shutdown(socket.SHUT_WR)
        assert _read(client, b"second") == b"firstsecond"
        assert client.recv(1) == b""


def test_open_tunnel_survives_idle_pause(
    forwarder: tuple[HookConfig, _FakeLoopClock],
) -> None:
    assert service._IDLE_TIMEOUT == 60
    cfg, clock = forwarder
    with _connect_tunnel(cfg) as (client, remote):
        clock.advance(service._IDLE_TIMEOUT * 2)
        client.sendall(b"ping")
        assert remote.recv(4) == b"ping"
        remote.sendall(b"pong")
        assert client.recv(4) == b"pong"
