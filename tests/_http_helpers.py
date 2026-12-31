"""Minimal raw-socket HTTP/1.1 head readers for proxy integration tests."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cliproxycli.proxy.types import ProxyLeaseContext
from cliproxycli.tokens import ProxyCredential


@dataclass(frozen=True, slots=True)
class RawRequestHead:
    """Parsed HTTP/1.1 request start line and raw header pairs for test fixtures."""

    method: str
    target: str
    headers: tuple[tuple[bytes, bytes], ...]


@dataclass(frozen=True, slots=True)
class RawResponseHead:
    """Parsed HTTP/1.1 response status line and raw header pairs for test fixtures."""

    status_code: int
    headers: tuple[tuple[bytes, bytes], ...]


async def _read_lines(reader: asyncio.StreamReader) -> list[bytes] | None:
    lines: list[bytes] = []
    while True:
        line = await reader.readline()
        if not line:
            return lines if lines else None
        raw = line.rstrip(b"\r\n")
        if not raw:
            return lines
        lines.append(raw)


def _split_headers(lines: list[bytes]) -> tuple[tuple[bytes, bytes], ...]:
    pairs: list[tuple[bytes, bytes]] = []
    for line in lines:
        name, value = line.split(b":", 1)
        pairs.append((name, value.strip(b" \t")))
    return tuple(pairs)


async def read_request_head(reader: asyncio.StreamReader) -> RawRequestHead | None:
    """Read one HTTP/1.1 request head leaving any body bytes unread on `reader`."""
    lines = await _read_lines(reader)
    if not lines:
        return None
    method, target, _version = lines[0].decode("ascii").split(" ", 2)
    return RawRequestHead(method, target, _split_headers(lines[1:]))


async def read_response_head(reader: asyncio.StreamReader) -> RawResponseHead:
    """Read one HTTP/1.1 response head leaving any body bytes unread on `reader`."""
    lines = await _read_lines(reader)
    assert lines, "unexpected EOF waiting for HTTP response"
    status_code = int(lines[0].split(b" ", 2)[1])
    return RawResponseHead(status_code, _split_headers(lines[1:]))


def proxy_auth_header(cred: ProxyCredential) -> str:
    """Return the `Proxy-Authorization` value that a client sends for `cred`."""
    pair = f"{cred.username}:{cred.password}".encode("ascii")
    return "Basic " + base64.b64encode(pair).decode("ascii")


def http_json(
    base_url: str,
    method: str,
    path: str,
    key: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Send one JSON HTTP request with bearer auth and return `(status, json)`."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{base_url}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@dataclass
class StubLeaseResolver:
    """Stand in for the pool: serve each lease until its `expires_at`."""

    leases: dict[tuple[str, str, int], ProxyLeaseContext] = field(default_factory=dict)
    clock: Callable[[], float] = time.time
    raise_next: bool = False
    raise_count: int = 0

    def resolve_proxy_lease(
        self, client_name: str, lease_id: str, lease_epoch: int
    ) -> ProxyLeaseContext | None:
        if self.raise_next:
            self.raise_count += 1
            raise RuntimeError("resolver boom")
        lease = self.leases.get((client_name, lease_id, lease_epoch))
        return lease if lease is not None and self.clock() < lease.expires_at else None
