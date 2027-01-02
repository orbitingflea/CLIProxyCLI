"""Async HTTP/1.1 body and raw WebSocket byte relay primitives."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any

import h11

from cliproxycli.proxy.http_wire import (
    STREAM_CHUNK_SIZE,
    PayloadTooLargeError,
    UpstreamResponseHead,
    WireError,
    filter_request_trailers,
    next_h11_event,
    poll_h11_event,
    serialize_response_head,
    validate_header_limits,
)
from cliproxycli.proxy.types import format_transport_error


async def send_client_response_head(
    client_conn: h11.Connection,
    client_w: asyncio.StreamWriter,
    req: h11.Request,
    resp: UpstreamResponseHead,
) -> None:
    """Advance `client_conn` and write verbatim upstream response headers."""
    resp_ev = resp.event
    raw_headers = resp.raw_headers
    if resp.stacked_te and req.http_version != b"1.1":
        raise WireError(
            502, "bad_gateway", "stacked Transfer-Encoding unsupported for HTTP/1.0"
        )
    if resp.raw_eof_body:
        use_verbatim, h11_head = True, b""
    else:
        try:
            h11_head = client_conn.send(
                type(resp_ev)(
                    status_code=resp_ev.status_code,
                    reason=resp_ev.reason,
                    headers=resp_ev.headers,
                )
            )
        except h11.LocalProtocolError as err:
            raise WireError(
                502, "bad_gateway", "invalid upstream HTTP response"
            ) from err
        has_framing = resp.bodyless or any(
            k.lower() in (b"content-length", b"transfer-encoding")
            for k, _ in raw_headers
        )
        use_verbatim = isinstance(resp_ev, h11.InformationalResponse) or (
            req.http_version == b"1.1" and has_framing
        )
    wire_head = (
        serialize_response_head(
            resp_ev.http_version, resp_ev.status_code, resp_ev.reason, raw_headers
        )
        if use_verbatim
        else h11_head
    )
    client_w.write(wire_head)
    await client_w.drain()


@dataclass(frozen=True, slots=True)
class RequestSink:
    """The upstream side of one request body."""

    conn: h11.Connection
    writer: asyncio.StreamWriter
    write_timeout_s: float | None = None

    async def send(self, event: h11.Data | h11.EndOfMessage) -> None:
        """Send `event`, or drop it when the upstream has closed the stream."""
        data = self.conn.send(event)
        if not data or self.writer.is_closing():
            return
        self.writer.write(data)
        try:
            async with asyncio.timeout(self.write_timeout_s):
                with contextlib.suppress(OSError):
                    await self.writer.drain()
        except TimeoutError as err:
            raise WireError(
                504, "upstream_timeout", "timed out sending the request upstream"
            ) from err


async def relay_request_body(
    client_conn: h11.Connection,
    client_r: asyncio.StreamReader,
    sink: RequestSink | None,
    max_bytes: int,
    *,
    collect: bytearray | None = None,
) -> int:
    """Stream a request body to `sink` (or drain/collect it if `sink` is None)."""
    total = 0
    while True:
        event = await next_h11_event(client_conn, client_r, is_upstream=False)
        if isinstance(event, h11.Data):
            total += len(event.data)
            if total > max_bytes:
                raise PayloadTooLargeError(max_bytes)
            if collect is not None:
                collect.extend(event.data)
            if sink is not None:
                await sink.send(h11.Data(data=event.data))
        elif isinstance(event, h11.EndOfMessage):
            trailers = filter_request_trailers(event.headers.raw_items())
            if sink is not None:
                await sink.send(h11.EndOfMessage(headers=trailers))
            return total
        else:
            raise WireError(400, "bad_request", "unexpected HTTP request event")


async def while_uploading[T](
    reading: Coroutine[Any, Any, T],
    upload: asyncio.Task[int],
    timeout_s: float | None = None,
) -> T:
    """Await `reading`, for `timeout_s` once `upload` ends, unless `upload` fails."""
    task = asyncio.create_task(reading)
    try:
        await asyncio.wait((task, upload), return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            upload.result()
        return await asyncio.wait_for(task, timeout_s)
    finally:
        task.cancel()


async def _relay_chunk_batch(
    first: h11.Data,
    up_conn: h11.Connection,
    client_conn: h11.Connection,
    client_w: asyncio.StreamWriter,
) -> h11.Event | None:
    """Write buffered chunks and return the first event outside the batch."""
    batch = bytearray(first.data)
    try:
        while len(batch) < STREAM_CHUNK_SIZE:
            event = poll_h11_event(up_conn, is_upstream=True)
            if (
                not isinstance(event, h11.Data)
                or len(batch) + len(event.data) > STREAM_CHUNK_SIZE
            ):
                return event
            batch.extend(event.data)
        return None
    finally:
        # Deliver valid data even if parsing the next chunk or trailer failed.
        client_w.write(client_conn.send(h11.Data(data=bytes(batch))))
        await client_w.drain()


async def relay_response_body(
    up_conn: h11.Connection,
    up_r: asyncio.StreamReader,
    client_conn: h11.Connection | None,
    client_w: asyncio.StreamWriter,
) -> None:
    """Stream the response, draining buffered chunks before every socket read."""
    pending = None
    while True:
        if pending is not None:
            event, pending = pending, None
        else:
            try:
                event = await next_h11_event(up_conn, up_r, is_upstream=True)
            except OSError as err:
                raise WireError(
                    502,
                    "bad_gateway",
                    f"upstream stream failed: {format_transport_error(err)}",
                ) from err
        if isinstance(event, h11.Data):
            if (
                event.chunk_end
                and client_conn is not None
                and client_conn.their_http_version == b"1.1"
            ):
                pending = await _relay_chunk_batch(
                    event, up_conn, client_conn, client_w
                )
                continue
            if event.data:
                out = (
                    event.data
                    if client_conn is None
                    else client_conn.send(h11.Data(data=event.data))
                )
                client_w.write(out)
                await client_w.drain()
        elif isinstance(event, h11.EndOfMessage):
            trailers = event.headers.raw_items()
            validate_header_limits(trailers, too_large_status=502)
            if client_conn is not None:
                client_trailers = (
                    trailers if client_conn.their_http_version == b"1.1" else []
                )
                if out := client_conn.send(h11.EndOfMessage(headers=client_trailers)):
                    client_w.write(out)
                    await client_w.drain()
            return
        else:
            raise WireError(502, "bad_gateway", "unexpected upstream HTTP event")


async def relay_bidirectional_raw(
    client: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    upstream: tuple[asyncio.StreamReader, asyncio.StreamWriter],
    *,
    initial: tuple[bytes, bytes] = (b"", b""),
) -> None:
    """Pipe raw bytes bidirectionally (WebSocket frames) until close or cancel."""
    client_r, client_w = client
    upstream_r, upstream_w = upstream

    async def _pump(
        src: asyncio.StreamReader, dst: asyncio.StreamWriter, head: bytes
    ) -> bool:
        try:
            if head:
                dst.write(head)
                await dst.drain()
            while data := await src.read(STREAM_CHUNK_SIZE):
                dst.write(data)
                await dst.drain()
            if dst.can_write_eof():
                dst.write_eof()
            else:
                dst.close()
        except (OSError, RuntimeError):
            return False
        return True

    t1 = asyncio.create_task(_pump(client_r, upstream_w, initial[0]))
    t2 = asyncio.create_task(_pump(upstream_r, client_w, initial[1]))
    try:
        done, pending = await asyncio.wait(
            (t1, t2), return_when=asyncio.FIRST_COMPLETED
        )
        if pending and all(task.result() for task in done):
            remaining = next(iter(pending))
            remaining_dst = client_w if remaining is t2 else upstream_w
            if not remaining_dst.is_closing():
                await remaining
    finally:
        for task in (t1, t2):
            if not task.done():
                task.cancel()
        await asyncio.gather(t1, t2, return_exceptions=True)
        for writer in (client_w, upstream_w):
            with contextlib.suppress(OSError, RuntimeError):
                writer.close()
