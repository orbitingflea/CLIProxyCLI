"""Shared loopback forwarder for clients using --proxy-url local:PORT."""

from __future__ import annotations

import argparse
import asyncio
import socket
import struct
import sys
from asyncio import StreamReader, StreamWriter
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager, closing, suppress
from functools import partial
from typing import NamedTuple
from urllib.parse import urlsplit

from cliproxycli._forwarder_shared import (
    DEFAULT_ALLOWED_DOMAINS,
    FORBIDDEN_TELEMETRY_DOMAINS,
    forwarder_port,
    opt_positive_timeout,
    parse_base_url,
    raise_soft_nofile_limit,
)

DEFAULT_FORWARDER_PORT = 8734
DEFAULT_CONNECT_TIMEOUT_S = 30.0
_IDLE_TIMEOUT = 60
_UPSTREAM_RETRY_WINDOW = 5.0
_UPSTREAM_RETRY_DELAY = 0.1
_UPSTREAM_RETRY_MAX_DELAY = 0.5
_RST_LINGER = struct.pack("ii", 1, 0)
_END = b"\r\n\r\n"
_ESTABLISHED = b"HTTP/1.1 200 Connection Established" + _END
_BAD_REQUEST = b"HTTP/1.1 400 Bad Request\r\nConnection: close" + _END
_BAD_GATEWAY = b"HTTP/1.1 502 Bad Gateway\r\nConnection: close" + _END

type _Address = tuple[str, int]


class _Channel:
    def __init__(self, writer: StreamWriter) -> None:
        writer.transport.set_write_buffer_limits(high=0)
        self._writer = writer
        self._activity = 0.0
        self._closed = False

    async def send(self, data: bytes) -> None:
        clock = asyncio.get_running_loop().time
        self._activity = clock()
        self._writer.write(data)
        async with asyncio.timeout(_IDLE_TIMEOUT):
            await self._writer.drain()
        self._activity = clock()

    async def finish(self, task: asyncio.Task[None]) -> None:
        clock = asyncio.get_running_loop().time
        self._activity = clock()
        while not task.done():
            if (remaining := self._activity + _IDLE_TIMEOUT - clock()) <= 0:
                raise TimeoutError
            await asyncio.wait((task,), timeout=remaining)

    def close(self) -> None:
        self._writer.write_eof()
        self._closed = True

    def abort(self) -> None:
        if self._closed:
            return
        if (sock := self._writer.get_extra_info("socket")) is not None:
            with suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _RST_LINGER)
        self._writer.transport.abort()


class _ForwarderCfg(NamedTuple):
    upstream: _Address
    local: frozenset[_Address]
    connect_timeout_s: float


def _connect_target(head: bytes) -> _Address:
    method, target, version = head.partition(b"\r\n")[0].split(b" ")
    if method != b"CONNECT" or version not in (b"HTTP/1.0", b"HTTP/1.1"):
        raise ValueError("only CONNECT is supported")
    if any(c <= 32 or c >= 127 or c in b"/?#@" for c in target):
        raise ValueError("invalid CONNECT target")
    url = urlsplit("//" + target.decode("ascii"))
    if not url.hostname or not url.port:
        raise ValueError("CONNECT target must be host:port")
    return url.hostname, url.port


async def _dial(
    address: _Address, local: frozenset[_Address]
) -> tuple[StreamReader, StreamWriter]:
    remote, server = await asyncio.open_connection(*address, happy_eyeballs_delay=0.25)
    host, port, *_ = server.get_extra_info("peername")
    if (host.removeprefix("::ffff:"), port) in local:
        server.close()
        raise ValueError("refusing to forward to a listener")
    return remote, server


async def _exchange_head(
    cfg: _ForwarderCfg, head: bytes
) -> tuple[StreamReader, StreamWriter, bytes]:
    remote, server = await _dial(cfg.upstream, cfg.local)
    try:
        server.write(head)
        await server.drain()
        if reply := await remote.read(65536):
            return remote, server, reply
        raise ConnectionResetError("upstream closed before its reply")
    except BaseException:
        server.close()
        raise


async def _connect_upstream(
    cfg: _ForwarderCfg, head: bytes
) -> tuple[StreamReader, StreamWriter, bytes]:
    clock = asyncio.get_running_loop().time
    deadline = clock() + _UPSTREAM_RETRY_WINDOW
    delay = _UPSTREAM_RETRY_DELAY
    while True:
        try:
            return await _exchange_head(cfg, head)
        except OSError:
            if (remaining := deadline - clock()) <= 0:
                raise
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 2, _UPSTREAM_RETRY_MAX_DELAY)


async def _open(
    domains: frozenset[str], cfg: _ForwarderCfg, reader: StreamReader
) -> tuple[StreamReader, StreamWriter, bytes]:
    async with asyncio.timeout(cfg.connect_timeout_s):
        head = await reader.readuntil(_END)
        address = _connect_target(head)
        if address[0].rstrip(".") in domains:
            return await _connect_upstream(cfg, head)
        return *await _dial(address, cfg.local), _ESTABLISHED


async def _relay(src: StreamReader, dst: _Channel) -> None:
    while data := await src.read(65536):
        await dst.send(data)
    dst.close()


async def _handle(
    domains: frozenset[str],
    cfg: _ForwarderCfg,
    reader: StreamReader,
    client: StreamWriter,
) -> None:
    with closing(client), suppress(OSError):
        try:
            remote, server, reply = await _open(domains, cfg, reader)
        except (ValueError, asyncio.LimitOverrunError, asyncio.IncompleteReadError):
            client.write(_BAD_REQUEST)
            return
        except OSError:
            client.write(_BAD_GATEWAY)
            return
        with closing(server):
            up, down = _Channel(server), _Channel(client)
            try:
                await down.send(reply)
                async with asyncio.TaskGroup() as tasks:
                    upload = tasks.create_task(_relay(reader, up))
                    download = tasks.create_task(_relay(remote, down))
                    await asyncio.wait(
                        (upload, download), return_when=asyncio.FIRST_COMPLETED
                    )
                    if upload.done():
                        await down.finish(download)
                    else:
                        await up.finish(upload)
            except* OSError:
                up.abort()
                down.abort()


@asynccontextmanager
async def listeners(
    upstream: _Address,
    port: int,
    *,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
) -> AsyncGenerator[None]:
    """Bind all provider ports before launching any clients."""
    addresses = {
        provider: ("127.0.0.1", forwarder_port(port, provider))
        for provider in DEFAULT_ALLOWED_DOMAINS
    }
    local = frozenset(addresses.values())
    if (
        upstream[0].rstrip(".") in {"localhost", "127.0.0.1", "0.0.0.0"}
        and ("127.0.0.1", upstream[1]) in local
    ):
        raise ValueError("upstream proxy address collides with a listener")

    cfg = _ForwarderCfg(upstream, local, connect_timeout_s)
    active: dict[asyncio.Task[None], StreamWriter] = {}
    stopping = False

    def accept(
        domains: frozenset[str], reader: StreamReader, client: StreamWriter
    ) -> None:
        if stopping:
            client.close()
            return
        task = asyncio.create_task(_handle(domains, cfg, reader, client))
        active[task] = client
        task.add_done_callback(active.pop)

    async with AsyncExitStack() as stack:
        try:
            for provider, address in addresses.items():
                domains = FORBIDDEN_TELEMETRY_DOMAINS.union(
                    DEFAULT_ALLOWED_DOMAINS[provider]
                )
                handler = partial(accept, domains)
                listener = await asyncio.start_server(handler, *address)
                await stack.enter_async_context(listener)
            yield
        finally:
            stopping = True
            for task, client in active.items():
                client.transport.abort()
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)


async def serve(
    upstream: _Address,
    port: int,
    *,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
) -> None:
    async with listeners(upstream, port, connect_timeout_s=connect_timeout_s):
        await asyncio.Future()


def _warn_nofile_limit(err: OSError | ValueError) -> None:
    with suppress(OSError):
        print(
            f"cliproxycli-forwarder: warning: failed to raise soft NOFILE limit: {err}",
            file=sys.stderr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="cliproxyclid proxy URL")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_FORWARDER_PORT,
        help="first local port (default %(default)s)",
    )
    parser.add_argument(
        "--connect-timeout-s",
        type=float,
        default=DEFAULT_CONNECT_TIMEOUT_S,
        help="client-to-proxy connect timeout in seconds (default %(default)s)",
    )
    args = parser.parse_args()
    if opt_positive_timeout(args.connect_timeout_s) is None:
        parser.error("--connect-timeout-s must be > 0 and <= 86400")
    try:
        host, port, prefix = parse_base_url(args.upstream)
        if prefix:
            parser.error("--upstream must not include a path")
        raise_soft_nofile_limit(on_error=_warn_nofile_limit)
        asyncio.run(
            serve((host, port), args.port, connect_timeout_s=args.connect_timeout_s)
        )
    except (OSError, ValueError) as err:
        parser.error(str(err))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
