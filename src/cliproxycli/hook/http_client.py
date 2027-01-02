"""Stdlib `http.client` JSON and streaming chunked SSE client for hooks."""

from __future__ import annotations

import contextlib
import errno
import http.client
import json
import os
import select
import socket
import time
from collections.abc import Iterator
from typing import Any

from cliproxycli._forwarder_shared import parse_base_url

_DEFAULT_TIMEOUT_S = 30.0
_READ_CHUNK = 16 * 1024


class HttpError(OSError):
    """Transport or protocol error talking to `cliproxyclid`."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _auth_header(key: str) -> str:
    if not key.isascii() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in key):
        raise HttpError("client key contains invalid HTTP header characters")
    return f"Bearer {key}"


class HttpClient:
    """Minimal HTTP/1.1 JSON and SSE client bound to one daemon URL."""

    def __init__(
        self,
        base_url: str,
        *,
        key: str = "",
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self.host, self.port, self.prefix = parse_base_url(base_url)
        self._key = key
        self.timeout_s = timeout_s

    def request_bytes(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        accept: str = "*/*",
        content_type: str | None = None,
    ) -> tuple[int, bytes]:
        """Send one HTTP request and return `(status_code, response_bytes)`."""
        headers = {"Accept": accept, "Connection": "close"}
        if self._key:
            headers["Authorization"] = _auth_header(self._key)
        if content_type is not None:
            headers["Content-Type"] = content_type
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout_s
            )
            conn.request(method, f"{self.prefix}{path}", body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read()
        except http.client.HTTPException as err:
            raise HttpError(f"HTTP protocol error ({type(err).__name__})") from err
        except OSError as err:
            raise HttpError(str(err)) from err
        finally:
            if conn is not None:
                conn.close()

    def request_json(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Send one JSON request and return `(status_code, decoded_object)`."""
        raw_body = (
            json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
            if body is not None
            else None
        )
        status, data = self.request_bytes(
            method,
            path,
            body=raw_body,
            accept="application/json",
            content_type="application/json" if raw_body is not None else None,
        )
        if not data:
            return status, {}
        try:
            decoded = json.loads(data.decode("utf-8"))
        except ValueError as err:
            raise HttpError(
                f"server returned non-JSON body (HTTP {status:d})", status=status
            ) from err
        if not isinstance(decoded, dict):
            raise HttpError(
                f"server returned non-object JSON body (HTTP {status:d})", status=status
            )
        return status, decoded

    def open_sse(self, path: str, *, read_timeout: float = 30.0) -> SseStream:
        """Prepare a blocking SSE stream on `path` for the caller to connect."""
        return SseStream(
            (self.host, self.port),
            f"{self.prefix}{path}",
            key=self._key,
            connect_timeout=self.timeout_s,
            read_timeout=read_timeout,
        )


class SseStream:
    """Blocking chunked-safe SSE reader over `http.client` with instant close."""

    def __init__(
        self,
        addr: tuple[str, int],
        path: str,
        *,
        key: str,
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
    ) -> None:
        self._full_path = path
        self._key = key
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._conn = http.client.HTTPConnection(
            addr[0], addr[1], timeout=connect_timeout
        )
        self._sock: socket.socket | None = None
        self._resp: http.client.HTTPResponse | None = None
        self._buf = bytearray()
        self._closed = False
        self._busy = False

    def _dial_one(self, info: tuple[Any, ...]) -> socket.socket:
        af, socktype, proto, _, sa = info
        deadline = time.monotonic() + self._connect_timeout
        sock = socket.socket(af, socktype, proto)
        self._sock = sock
        try:
            if self._closed:
                raise HttpError("SSE stream closed")
            sock.setblocking(False)
            err = sock.connect_ex(sa)
            if err in (errno.EINPROGRESS, errno.EWOULDBLOCK):
                poller = select.poll()
                poller.register(sock, select.POLLOUT)
                while not self._closed:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("SSE connect timed out")
                    if poller.poll(min(100, max(1, int(rem * 1000)))):
                        err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                        break
            if self._closed:
                raise HttpError("SSE stream closed")
            if err:
                raise OSError(err, os.strerror(err))
            sock.settimeout(self._connect_timeout)
            return sock
        except BaseException:
            with contextlib.suppress(OSError):
                sock.close()
            if self._sock is sock:
                self._sock = None
            raise

    def _connect_socket(self) -> socket.socket:
        last_err: OSError | None = None
        infos = socket.getaddrinfo(
            self._conn.host, self._conn.port, 0, socket.SOCK_STREAM
        )
        for info in infos:
            try:
                return self._dial_one(info)
            except HttpError:
                raise
            except OSError as exc:
                last_err = exc
        raise last_err or OSError("SSE address resolution failed")

    def connect(self) -> None:
        """Connect to the SSE endpoint and validate the HTTP 200 response."""
        self._busy = True
        try:
            if self._closed:
                raise HttpError("SSE stream closed")
            headers = {
                "Accept": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "close",
            }
            if self._key:
                headers["Authorization"] = _auth_header(self._key)
            sock = self._connect_socket()
            self._conn.sock = sock
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conn.request("GET", self._full_path, headers=headers)
            self._resp = self._conn.getresponse()
            if self._resp.status != 200:
                raise HttpError(
                    f"SSE stream returned HTTP {self._resp.status:d}",
                    status=self._resp.status,
                )
            sock.settimeout(self._read_timeout)
        except BaseException as err:
            self._closed = True
            if isinstance(err, http.client.HTTPException):
                raise HttpError(f"HTTP protocol error ({type(err).__name__})") from err
            if isinstance(err, OSError) and not isinstance(err, HttpError):
                raise HttpError(str(err)) from err
            raise
        finally:
            self._busy = False
            if self._closed:
                self._finish_close()

    def events(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield `(event_name, json_data)` frames until EOF or close."""
        ev_name = "message"
        data_lines: list[str] = []
        for raw_line in self._iter_lines():
            line = raw_line.rstrip("\r")
            if not line:
                name, ev_name = ev_name, "message"
                if not data_lines:
                    continue
                joined = "\n".join(data_lines)
                data_lines.clear()
                with contextlib.suppress(ValueError):
                    if isinstance(obj := json.loads(joined), dict):
                        yield name, obj
                continue
            if line.startswith(":"):
                continue
            field, _, val = line.partition(":")
            val = val.removeprefix(" ")
            if field == "event":
                ev_name = val
            elif field == "data":
                data_lines.append(val)

    def _finish_close(self) -> None:
        objs = (self._resp, self._conn, self._sock)
        self._resp = self._sock = None
        for obj in objs:
            if obj is not None:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    obj.close()

    def close(self) -> None:
        """Shutdown and close the underlying connection to unblock any reader."""
        self._closed = True
        sock = self._sock
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        if not self._busy:
            self._finish_close()

    def _iter_lines(self) -> Iterator[str]:
        resp = self._resp
        if resp is None:
            return
        self._busy = True
        try:
            while not self._closed:
                nl = self._buf.find(b"\n")
                if nl >= 0:
                    line = bytes(self._buf[:nl]).decode("utf-8", "replace")
                    del self._buf[: nl + 1]
                    yield line
                    continue
                try:
                    chunk = resp.read1(_READ_CHUNK)
                except TimeoutError as err:
                    if self._closed:
                        return
                    raise HttpError("SSE read timed out") from err
                except (http.client.HTTPException, OSError, ValueError):
                    return
                if not chunk:
                    return
                self._buf.extend(chunk)
        finally:
            self._busy = False
            if self._closed:
                self._finish_close()
