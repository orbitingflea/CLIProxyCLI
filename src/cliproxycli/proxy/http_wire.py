"""HTTP/1.1 h11 framing, validation, and verbatim head serialization primitives."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from io import BytesIO

import h11

from cliproxycli.proxy.rules import STRIPPED_PROXY_HEADERS
from cliproxycli.proxy.types import ProxyError

MAX_HEADER_BYTES = 65536
MAX_HEADER_COUNT = 256
STREAM_CHUNK_SIZE = 65536

_HEAD_END = re.compile(rb"\n\r?\n")
_INVALID_CTL_RE = re.compile(rb"[\x00-\x08\x0a-\x1f\x7f]")
_TOKEN_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_FORBIDDEN_REQUEST_TRAILERS: frozenset[bytes] = frozenset(
    {
        b"authorization",
        b"chatgpt-account-id",
        b"content-length",
        b"expect",
        b"host",
        b"transfer-encoding",
    }
)


class WireError(ProxyError):
    """HTTP wire framing or protocol error."""


class PayloadTooLargeError(WireError):
    """Raised when a request body exceeds `max_request_body_bytes`."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(
            413, "payload_too_large", f"request body exceeds {max_bytes:d} bytes"
        )


@dataclass(frozen=True, slots=True)
class UpstreamResponseHead:
    """Parsed upstream HTTP response event with verbatim wire headers."""

    event: h11.Response | h11.InformationalResponse
    raw_headers: tuple[tuple[bytes, bytes], ...]
    bodyless: bool
    raw_eof_body: bool = False
    stacked_te: bool = False


def _has_invalid_ctl(raw: bytes) -> bool:
    return _INVALID_CTL_RE.search(raw) is not None


def _validate_header_values(
    headers: Sequence[tuple[bytes, bytes]], *, is_upstream: bool
) -> None:
    status = 502 if is_upstream else 400
    for _, value in headers:
        if _has_invalid_ctl(value):
            raise WireError(
                status, "malformed_header", "control character in HTTP header value"
            )


def _validate_event_controls(event: h11.Event, *, is_upstream: bool) -> None:
    if isinstance(
        event,
        (h11.Request, h11.Response, h11.InformationalResponse, h11.EndOfMessage),
    ):
        _validate_header_values(event.headers.raw_items(), is_upstream=is_upstream)
    if isinstance(
        event, (h11.Response, h11.InformationalResponse)
    ) and _has_invalid_ctl(event.reason):
        raise WireError(502, "bad_gateway", "control character in upstream status line")


def make_server_connection() -> h11.Connection:
    """Create a client-facing `h11` server connection with header-size cap."""
    return h11.Connection(h11.SERVER, max_incomplete_event_size=MAX_HEADER_BYTES)


class UpstreamConnection(h11.Connection):
    """Keep bytes after interim responses unparsed until the next head is ready."""

    pending: bytes = b""


def make_client_connection() -> UpstreamConnection:
    """Create an upstream-facing `h11` client connection with header-size cap."""
    return UpstreamConnection(h11.CLIENT, max_incomplete_event_size=MAX_HEADER_BYTES)


def _headers_too_large(status: int) -> WireError:
    return WireError(status, "headers_too_large", "HTTP header block too large")


def _map_h11_error(err: h11.RemoteProtocolError, *, is_upstream: bool) -> WireError:
    if is_upstream:
        return WireError(502, "bad_gateway", "invalid upstream HTTP response")
    status = err.error_status_hint
    if status == 431:
        return _headers_too_large(431)
    if status == 501:
        return WireError(501, "unsupported_transfer_encoding", str(err))
    return WireError(status, "bad_request", str(err))


def validate_header_limits(
    headers: Sequence[tuple[bytes, bytes]],
    *,
    too_large_status: int = 431,
) -> None:
    """Enforce header count and byte-size caps on parsed `h11` header lists."""
    if len(headers) > MAX_HEADER_COUNT:
        raise WireError(too_large_status, "too_many_headers", "too many HTTP headers")
    if sum(len(k) + len(v) + 4 for k, v in headers) > MAX_HEADER_BYTES:
        raise _headers_too_large(too_large_status)


def poll_h11_event(conn: h11.Connection, *, is_upstream: bool) -> h11.Event | None:
    """Parse one buffered event, returning None when another read is needed."""
    try:
        event = conn.next_event()
    except h11.RemoteProtocolError as err:
        raise _map_h11_error(err, is_upstream=is_upstream) from err
    if event is h11.NEED_DATA:
        return None
    if type(event) is h11.Data:
        return event
    if not isinstance(event, h11.Event):
        raise WireError(
            502 if is_upstream else 400, "protocol_paused", "HTTP connection paused"
        )
    _validate_event_controls(event, is_upstream=is_upstream)
    return event


async def next_h11_event(
    conn: h11.Connection,
    reader: asyncio.StreamReader,
    *,
    is_upstream: bool = False,
) -> h11.Event:
    """Pull the next `h11` event from `reader`, mapping protocol errors."""
    too_large_status = 502 if is_upstream else 431
    buffered = 0
    measure = True
    while (event := poll_h11_event(conn, is_upstream=is_upstream)) is None:
        if measure:
            buffered = len(conn.trailing_data[0])
        remaining = MAX_HEADER_BYTES - buffered
        if remaining <= 0:
            raise _headers_too_large(too_large_status)
        chunk = await reader.read(min(STREAM_CHUNK_SIZE, remaining))
        conn.receive_data(chunk)
        buffered += len(chunk)
        measure = b"\r" in chunk or b"\n" in chunk
    return event


async def _read_raw_head_lines(
    conn: UpstreamConnection, reader: asyncio.StreamReader
) -> list[bytes]:
    raw = bytearray(conn.pending)
    start = 0
    while not (match := _HEAD_END.search(raw, start, MAX_HEADER_BYTES)):
        remaining = MAX_HEADER_BYTES - len(raw)
        if remaining <= 0:
            raise _headers_too_large(502)
        start = max(0, len(raw) - 2)
        chunk = await reader.read(min(STREAM_CHUNK_SIZE, remaining))
        if not chunk:
            raise WireError(502, "bad_gateway", "upstream closed before response")
        raw.extend(chunk)
    conn.pending = bytes(raw[match.end() :])
    return list(BytesIO(raw[: match.end()]))


def _parse_transfer_codings(te_values: Sequence[bytes]) -> list[bytes]:
    codings: list[bytes] = []
    for raw in te_values:
        for part in raw.split(b","):
            token = part.strip(b" \t").lower()
            if not token:
                continue
            if _TOKEN_RE.fullmatch(token) is None:
                raise WireError(
                    502, "bad_gateway", "invalid upstream Transfer-Encoding"
                )
            codings.append(token)
    if not codings or codings.count(b"chunked") > 1:
        raise WireError(502, "bad_gateway", "invalid upstream Transfer-Encoding")
    return codings


def _rewrite_stacked_te_head(
    lines: list[bytes],
) -> tuple[bytes, tuple[tuple[bytes, bytes], ...], bool, bool] | None:
    te_values: list[bytes] = []
    raw_headers: list[tuple[bytes, bytes]] = []
    kept_lines: list[bytes] = [lines[0]]
    for line in lines[1:-1]:
        if line[:1] in (b" ", b"\t"):
            raise WireError(
                502, "bad_gateway", "obsolete line folding in upstream response"
            )
        body = line[:-2] if line.endswith(b"\r\n") else line[:-1]
        name, sep, value = body.partition(b":")
        if sep and name.lower() == b"transfer-encoding":
            cleaned = value.strip(b" \t")
            te_values.append(cleaned)
            raw_headers.append((name, cleaned))
        else:
            if sep:
                raw_headers.append((name, value.strip(b" \t")))
            kept_lines.append(line)
    if not te_values or (len(te_values) == 1 and te_values[0] == b"chunked"):
        return None
    codings = _parse_transfer_codings(te_values)
    ends_chunked = codings[-1] == b"chunked"
    if ends_chunked:
        kept_lines.append(b"Transfer-Encoding: chunked\r\n")
    kept_lines.append(lines[-1])
    return (
        b"".join(kept_lines),
        tuple(raw_headers),
        ends_chunked,
        codings != [b"chunked"],
    )


async def read_response_event(
    conn: UpstreamConnection,
    reader: asyncio.StreamReader,
    *,
    request_method: bytes = b"GET",
) -> UpstreamResponseHead:
    """Read one upstream HTTP response head, supporting stacked `Transfer-Encoding`."""
    lines = await _read_raw_head_lines(conn, reader)
    rewritten = _rewrite_stacked_te_head(lines)
    wire_bytes = b"".join(lines) if rewritten is None else rewritten[0]
    conn.receive_data(wire_bytes)
    try:
        event = conn.next_event()
    except h11.RemoteProtocolError as err:
        raise _map_h11_error(err, is_upstream=True) from err
    if not isinstance(event, (h11.Response, h11.InformationalResponse)):
        raise WireError(502, "bad_gateway", "upstream closed before response")
    _validate_event_controls(event, is_upstream=True)
    raw_headers = (
        tuple(event.headers.raw_items()) if rewritten is None else rewritten[1]
    )
    validate_header_limits(raw_headers, too_large_status=502)
    is_info = isinstance(event, h11.InformationalResponse)
    validate_response_framing(raw_headers, status_code=event.status_code)
    if (not is_info or event.status_code == 101) and conn.pending:
        conn.receive_data(conn.pending)
        conn.pending = b""
    bodyless = request_method == b"HEAD" or is_info or event.status_code in (204, 304)
    raw_eof_body = rewritten is not None and not rewritten[2] and not bodyless
    stacked_te = rewritten is not None and rewritten[3]
    return UpstreamResponseHead(
        event=event,
        raw_headers=raw_headers,
        bodyless=bodyless,
        raw_eof_body=raw_eof_body,
        stacked_te=stacked_te,
    )


async def read_request_event(
    conn: h11.Connection, reader: asyncio.StreamReader
) -> h11.Request | None:
    """Read one HTTP/1.x request event, or return `None` on clean EOF."""
    event = await next_h11_event(conn, reader, is_upstream=False)
    if isinstance(event, h11.ConnectionClosed):
        return None
    if not isinstance(event, h11.Request):
        raise WireError(400, "bad_request", "expected HTTP request")
    if event.http_version not in (b"1.1", b"1.0"):
        ver = event.http_version.decode("ascii", errors="replace")
        raise WireError(505, "unsupported_version", f"unsupported version HTTP/{ver}")
    validate_header_limits(event.headers.raw_items(), too_large_status=431)
    return event


def validate_request_framing(headers: Sequence[tuple[bytes, bytes]]) -> int | None:
    """Reject ambiguous request framing and return `Content-Length` if set."""
    cl_vals = [v for k, v in headers if k.lower() == b"content-length"]
    if cl_vals and any(k.lower() == b"transfer-encoding" for k, _ in headers):
        raise WireError(
            400, "ambiguous_framing", "both Content-Length and Transfer-Encoding set"
        )
    return int(cl_vals[0]) if cl_vals else None


def validate_response_framing(
    headers: Sequence[tuple[bytes, bytes]], *, status_code: int
) -> None:
    """Reject forbidden or ambiguous upstream response framing headers."""
    names = {k.lower() for k, _ in headers}
    if status_code < 200 and (
        b"transfer-encoding" in names or b"content-length" in names
    ):
        raise WireError(
            502,
            "invalid_informational_framing",
            "upstream sent framing header on 1xx response",
        )
    if status_code == 204 and b"transfer-encoding" in names:
        raise WireError(502, "bad_gateway", "upstream sent Transfer-Encoding on 204")
    if b"content-length" in names and b"transfer-encoding" in names:
        raise WireError(
            502,
            "ambiguous_framing",
            "upstream sent both Content-Length and Transfer-Encoding",
        )


def filter_request_trailers(
    headers: Sequence[tuple[bytes, bytes]],
) -> list[tuple[bytes, bytes]]:
    """Strip proxy headers and reject forbidden request chunk trailers."""
    validate_header_limits(headers, too_large_status=431)
    kept: list[tuple[bytes, bytes]] = []
    for name, value in headers:
        lower = name.lower()
        if lower in STRIPPED_PROXY_HEADERS:
            continue
        if lower in _FORBIDDEN_REQUEST_TRAILERS:
            raise WireError(
                400, "forbidden_trailer", "forbidden HTTP chunk trailer header"
            )
        kept.append((name, value))
    return kept


def is_websocket_upgrade(
    req_headers: Sequence[tuple[bytes, bytes]],
    resp_headers: Sequence[tuple[bytes, bytes]],
) -> bool:
    """Return whether a 101 request/response pair completed a WebSocket upgrade."""
    return any(
        k.lower() == b"upgrade" and b"websocket" in v.lower() for k, v in req_headers
    ) and any(
        k.lower() == b"upgrade" and b"websocket" in v.lower() for k, v in resp_headers
    )


def serialize_request_head(
    method: bytes, target: bytes, headers: Sequence[tuple[bytes, bytes]]
) -> bytes:
    """Serialize an HTTP/1.1 request head preserving exact header casing and order."""
    hdrs = b"".join(k + b": " + v + b"\r\n" for k, v in headers)
    return method + b" " + target + b" HTTP/1.1\r\n" + hdrs + b"\r\n"


def serialize_response_head(
    http_version: bytes,
    status_code: int,
    reason: bytes,
    headers: Sequence[tuple[bytes, bytes]],
) -> bytes:
    """Serialize an HTTP/1.x response head preserving exact header casing and order."""
    code = str(status_code).encode("ascii")
    tail = b" " + reason if reason else b""
    hdrs = b"".join(k + b": " + v + b"\r\n" for k, v in headers)
    return b"HTTP/" + http_version + b" " + code + tail + b"\r\n" + hdrs + b"\r\n"


def build_error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    extra_headers: Sequence[tuple[bytes, bytes]] = (),
) -> bytes:
    """Build a minimal plain-JSON HTTP/1.1 proxy error response."""
    phrase = HTTPStatus(status_code).phrase
    body = json.dumps(
        {"error": code, "message": message}, separators=(",", ":")
    ).encode("utf-8")
    hdrs: list[tuple[bytes, bytes]] = [
        (b"Content-Type", b"application/json"),
        (b"Content-Length", str(len(body)).encode("ascii")),
        (b"Connection", b"close"),
        *extra_headers,
    ]
    head = serialize_response_head(b"1.1", status_code, phrase.encode("ascii"), hdrs)
    return head + body
