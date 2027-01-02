"""Safe upstream TLS dialer with DNS-rebinding SSRF protection."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
from collections.abc import Callable
from typing import Protocol

from aiohappyeyeballs import start_connection

from cliproxycli.config import DEFAULT_UPSTREAM_CONNECT_TIMEOUT_S
from cliproxycli.proxy.types import ProxyError, format_transport_error


class UpstreamConnectError(ProxyError):
    """Raised when connecting to or handshaking with an upstream host fails."""


class UpstreamDialer(Protocol):
    """Async callable opening a TLS connection to `(host, port)`."""

    async def __call__(
        self, host: str, port: int, /
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]: ...


_HAPPY_EYEBALLS_DELAY_S = 0.25
_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.IPv6Network("64:ff9b:1::/48")


def _parse_public_ip(raw_ip: str, *, family: socket.AddressFamily) -> str | None:
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return None
    expected_version = 4 if family == socket.AF_INET else 6
    if addr.version != expected_version:
        return None
    check: ipaddress.IPv4Address | ipaddress.IPv6Address = addr
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.scope_id is not None:
            return None
        if addr.ipv4_mapped is not None:
            check = addr.ipv4_mapped
        elif addr in _NAT64_WELL_KNOWN:
            check = ipaddress.IPv4Address(addr.packed[-4:])
        elif addr in _NAT64_LOCAL or addr.is_site_local:
            return None
    if not (check.is_global and not (check.is_multicast or check.is_reserved)):
        return None
    return addr.compressed


async def resolve_public_addresses(
    host: str, port: int
) -> list[tuple[socket.AddressFamily, str]]:
    """Resolve `host` and reject any non-global IP (anti-DNS-rebinding SSRF)."""
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as err:
        raise UpstreamConnectError(
            502,
            "upstream_dns_error",
            f"DNS lookup failed for {host}: {format_transport_error(err)}",
        ) from err
    resolved: list[tuple[socket.AddressFamily, str]] = []
    seen: set[str] = set()
    for family, _socktype, _proto, _canon, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6) or (
            family == socket.AF_INET6 and len(sockaddr) >= 4 and sockaddr[3] != 0
        ):
            raise UpstreamConnectError(
                403,
                "non_public_upstream_ip",
                "upstream resolved to a non-public IP address",
            )
        canonical = _parse_public_ip(str(sockaddr[0]), family=family)
        if canonical is None:
            raise UpstreamConnectError(
                403,
                "non_public_upstream_ip",
                "upstream resolved to a non-public IP address",
            )
        if canonical not in seen:
            seen.add(canonical)
            resolved.append((family, canonical))
    if not resolved:
        raise UpstreamConnectError(
            502, "upstream_dns_error", f"DNS lookup returned no addresses for {host}"
        )
    return resolved


def create_default_upstream_ssl_context() -> ssl.SSLContext:
    """Create a standard clean TLS client context for official upstreams."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.set_alpn_protocols(["http/1.1"])
    return ctx


def _dial_timeout_message(stage: str, host: str) -> str:
    if stage == "dns":
        return f"timed out resolving {host}"
    if stage == "tls":
        return f"timed out during TLS handshake with {host}"
    return f"timed out connecting to {host}"


def make_safe_tls_dialer(
    *,
    ssl_context: ssl.SSLContext | None = None,
    timeout_s: float | Callable[[], float] = DEFAULT_UPSTREAM_CONNECT_TIMEOUT_S,
) -> UpstreamDialer:
    """Build the default SSRF-safe upstream TLS dialer."""
    ctx = ssl_context or create_default_upstream_ssl_context()

    async def _dial(
        host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        limit_s = timeout_s() if callable(timeout_s) else timeout_s
        stage = "dns"
        try:
            async with asyncio.timeout(limit_s):
                infos = [
                    (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip_str, port))
                    for family, ip_str in await resolve_public_addresses(host, port)
                ]
                stage = "tcp"
                sock = await start_connection(
                    infos, happy_eyeballs_delay=_HAPPY_EYEBALLS_DELAY_S
                )
                stage = "tls"
                return await asyncio.open_connection(
                    sock=sock,
                    ssl=ctx,
                    server_hostname=host,
                    ssl_handshake_timeout=limit_s,
                )
        except TimeoutError as err:
            raise UpstreamConnectError(
                504, "upstream_timeout", _dial_timeout_message(stage, host)
            ) from err
        except OSError as err:
            detail = format_transport_error(err)
            if isinstance(err, ssl.SSLError) or stage == "tls":
                raise UpstreamConnectError(
                    502,
                    "upstream_tls_error",
                    f"TLS handshake failed for {host}: {detail}",
                ) from err
            raise UpstreamConnectError(
                502,
                "upstream_connect_failed",
                f"failed to connect to {host}: {detail}",
            ) from err

    return _dial
