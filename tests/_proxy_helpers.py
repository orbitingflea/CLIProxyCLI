"""A proxy with its upstream and its client, for proxy tests."""

from __future__ import annotations

import asyncio
import gc
import ssl
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from _http_helpers import (
    RawResponseHead,
    StubLeaseResolver,
    proxy_auth_header,
    read_response_head,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.model import Provider
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer
from cliproxycli.proxy.server import CredentialProxyServer, ProxyServerOptions
from cliproxycli.proxy.types import ProxyLeaseContext
from cliproxycli.tokens import ProxyCredential, sign_proxy_credential

SIGNING_KEY = b"0123456789abcdef0123456789abcdef"
CLIENT_KEY = "client-key-alpha-0123456789"
HOST = "api.anthropic.com"
WS_UPGRADE = (
    b"GET /ws HTTP/1.1\r\nHost: api.anthropic.com\r\n"
    b"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
)
WS_ACCEPT = (
    b"HTTP/1.1 101 Switching Protocols\r\n"
    b"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
)

type Address = tuple[str, int]
type Streams = tuple[asyncio.StreamReader, asyncio.StreamWriter]
type Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


def proxy_config(
    *,
    key: str = CLIENT_KEY,
    client: dict[str, Any] | None = None,
    account: dict[str, Any] | None = None,
    **proxy: Any,
) -> Config:
    """Return a config with the client `box-1`, four accounts and `proxy` settings."""
    accounts = {"cl-1": "claude", "cl-2": "claude", "cx-1": "codex", "ag-1": "agy"}
    return parse_config(
        {
            "proxy": dict(proxy),
            "clients": [{"name": "box-1", "key": key, **(client or {})}],
            "accounts": [
                {"id": name, "provider": provider, **(account or {})}
                for name, provider in accounts.items()
            ],
        }
    )


def new_lease(
    lease_id: str,
    ttl_s: float = 600.0,
    *,
    provider: Provider = "claude",
    account_id: str = "cl-1",
    token: str = "real-tok",
    **identity: str,
) -> ProxyLeaseContext:
    """Return a lease of the client `box-1` that ends in `ttl_s` seconds."""
    end = time.time() + ttl_s
    return ProxyLeaseContext(
        "box-1", lease_id, 1, provider, account_id, token, end, **identity
    )


def serve_leases(*leases: ProxyLeaseContext) -> StubLeaseResolver:
    """Return a resolver that serves `leases`."""
    return StubLeaseResolver(
        {(ls.client_name, ls.lease_id, ls.lease_epoch): ls for ls in leases}
    )


def credential(lease_id: str, client_key: str = CLIENT_KEY) -> ProxyCredential:
    """Return the proxy credential of `lease_id` for the client `box-1`."""
    return sign_proxy_credential(
        SIGNING_KEY, "box-1", lease_id, 1, client_key=client_key
    )


def client_tls(ca: CertificateAuthority) -> ssl.SSLContext:
    """Return a client TLS context that trusts `ca`."""
    ctx = ssl.create_default_context(cafile=ca.cert_path)
    ctx.set_alpn_protocols(["http/1.1"])
    return ctx


async def send(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, data: bytes
) -> RawResponseHead:
    """Send `data` and return the head of the reply."""
    writer.write(data)
    await writer.drain()
    return await read_response_head(reader)


async def assert_closed(reader: asyncio.StreamReader) -> None:
    """Check that the peer closes the stream soon and sends nothing before that."""
    assert await asyncio.wait_for(reader.read(), timeout=2.0) == b""


def get(target: str, host: str = HOST) -> bytes:
    """Return a GET request."""
    return f"GET {target} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode("ascii")


async def connect_status(addr: Address, target: str, cred: ProxyCredential) -> int:
    """Ask the proxy for a tunnel to `target` and return the status of its reply."""
    reader, writer = await asyncio.open_connection(*addr)
    try:
        return (await send(reader, writer, connect_request(target, cred))).status_code
    finally:
        writer.close()


def connect_request(target: str, cred: ProxyCredential) -> bytes:
    """Return the CONNECT request for `target`, a host with its port."""
    return (
        f"CONNECT {target} HTTP/1.1\r\n"
        f"Host: {target}\r\n"
        f"Proxy-Authorization: {proxy_auth_header(cred)}\r\n"
        "Proxy-Connection: keep-alive\r\n\r\n"
    ).encode("ascii")


async def open_connect(addr: Address, host: str, cred: ProxyCredential) -> Streams:
    """Open a tunnel to `host` and stop before the TLS handshake."""
    reader, writer = await asyncio.open_connection(*addr)
    head = await send(reader, writer, connect_request(f"{host}:443", cred))
    assert head.status_code == 200, head
    return reader, writer


async def open_tls(
    addr: Address, host: str, cred: ProxyCredential, ca: CertificateAuthority
) -> Streams:
    """Open a tunnel to `host` and start TLS in it."""
    reader, writer = await open_connect(addr, host, cred)
    await writer.start_tls(client_tls(ca), server_hostname=host)
    return reader, writer


async def accept_websocket(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Accept an upgrade, then read until the client leaves."""
    writer.write(WS_ACCEPT)
    await writer.drain()
    while await reader.read(1024):
        pass


async def never_dial(host: str, _port: int) -> Streams:
    """Stand in for the upstream dialer where the proxy must answer by itself."""
    raise AssertionError(f"unexpected dial to {host}")


def dialer_to(ca: CertificateAuthority, ports: dict[str, int]) -> UpstreamDialer:
    """Return a dialer that reaches each host on its local port."""

    async def dial(host: str, _port: int) -> Streams:
        return await asyncio.open_connection(
            "127.0.0.1", ports[host], ssl=client_tls(ca), server_hostname=host
        )

    return dial


class HeldDialer:
    """Dial at once, or, while `hold` is set, wait for `release`."""

    def __init__(self, dial: UpstreamDialer) -> None:
        self._dial = dial
        self.hold = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, host: str, port: int) -> Streams:
        if self.hold:
            self.started.set()
            await self.release.wait()
        return await self._dial(host, port)


@asynccontextmanager
async def tls_upstream(
    state_dir: Path, handlers: dict[str, Handler]
) -> AsyncGenerator[UpstreamDialer]:
    """Serve each host with its handler. Yield a dialer that reaches them."""
    ca = CertificateAuthority.ensure(state_dir)
    ports: dict[str, int] = {}

    def closing(handler: Handler) -> Handler:
        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await handler(reader, writer)
            finally:
                writer.close()

        return handle

    servers: list[asyncio.Server] = []
    try:
        for host, handler in handlers.items():
            tls = await ca.get_ssl_context(host)
            server = await asyncio.start_server(
                closing(handler), "127.0.0.1", 0, ssl=tls
            )
            servers.append(server)
            ports[host] = server.sockets[0].getsockname()[1]
        yield dialer_to(ca, ports)
    finally:
        for server in servers:
            server.close()
            await server.wait_closed()


@asynccontextmanager
async def running_proxy(
    cfg: Config,
    resolver: Any,
    ca: CertificateAuthority,
    *,
    upstream_dialer: UpstreamDialer | None = never_dial,
    **options: Any,
) -> AsyncGenerator[tuple[CredentialProxyServer, Address]]:
    """Run a proxy on a free port."""
    opts = ProxyServerOptions(bind_port=0, upstream_dialer=upstream_dialer, **options)
    proxy = CredentialProxyServer(cfg, SIGNING_KEY, resolver, ca, options=opts)
    try:
        yield proxy, await proxy.start()
    finally:
        await proxy.stop()


async def wait_zero_active(proxy: CredentialProxyServer) -> None:
    """Wait until the proxy has no open tunnel."""
    for _ in range(40):
        if proxy.registry.total_active() == 0:
            return
        await asyncio.sleep(0.02)
    assert proxy.registry.total_active() == 0


@contextmanager
def no_lost_errors() -> Generator[None]:
    """Fail if a task or a finalizer in the running loop loses an error."""
    loop = asyncio.get_running_loop()
    lost: list[Any] = []
    handler, hook = loop.get_exception_handler(), sys.unraisablehook
    loop.set_exception_handler(lambda _loop, info: lost.append(info))
    sys.unraisablehook = lambda args: lost.append(args.exc_value)
    try:
        yield
        gc.collect()
    finally:
        loop.set_exception_handler(handler)
        sys.unraisablehook = hook
    assert lost == []
