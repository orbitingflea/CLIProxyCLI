"""Offline HTTP-CONNECT + TLS MITM capture proxy, dialer, and loopback bridge."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler
from typing import Any, cast
from urllib.parse import urlsplit

from cliproxycli.proxy.dialer import UpstreamConnectError, UpstreamDialer
from e2e.wire_fuzz_pki import FuzzCA, decompress_body
from e2e.wire_fuzz_replies import FaultConfig, extra_reply_headers, reply_for

_UNIX_PATH_MAX = 107


def _bind_unix_socket(path: str, backlog: int) -> socket.socket:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if len(os.fsencode(path)) <= _UNIX_PATH_MAX:
            sock.bind(path)
        else:
            parent, name = os.path.split(os.path.abspath(path))
            dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                sock.bind(f"/proc/self/fd/{dir_fd}/{name}")
            finally:
                os.close(dir_fd)
        sock.listen(backlog)
        sock.settimeout(0.2)
    except BaseException:
        sock.close()
        raise
    return sock


class MitmCaptureProxy:
    """HTTP-CONNECT + dynamic-TLS offline proxy capturing every request."""

    def __init__(
        self,
        sock_path: str,
        ca: FuzzCA,
        now_int: int,
        *,
        daemon_sock_path: str | None = None,
        enable_tcp_upstream: bool = False,
    ) -> None:
        self.sock_path = sock_path
        self.daemon_sock_path = daemon_sock_path
        self.ca = ca
        self.now_int = now_int
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.faults = FaultConfig()
        self.records: list[dict[str, Any]] = []
        self.connects: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self._socks: list[tuple[str | None, socket.socket, str]] = [
            (sock_path, _bind_unix_socket(sock_path, 128), "session")
        ]
        if daemon_sock_path:
            self._socks.append(
                (daemon_sock_path, _bind_unix_socket(daemon_sock_path, 128), "daemon")
            )
        self.upstream_tcp_port: int | None = None
        if enable_tcp_upstream:
            tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            tcp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tcp_sock.bind(("127.0.0.1", 0))
            tcp_sock.listen(128)
            tcp_sock.settimeout(0.2)
            self.upstream_tcp_port = int(tcp_sock.getsockname()[1])
            self._socks.append((None, tcp_sock, "session"))
        self._threads = [
            threading.Thread(target=self._accept_loop, args=(sock, source), daemon=True)
            for _, sock, source in self._socks
        ]

    def start(self) -> None:
        """Start accept threads for every bound listener socket."""
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Close all listener sockets, join accept threads, and unlink Unix sockets."""
        self._stop.set()
        for path, sock, _ in self._socks:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
            if path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(path)
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=2.0)

    def reset(self, faults: FaultConfig | None = None) -> None:
        """Clear captured records, connects, errors, and apply `faults`."""
        with self._lock:
            self.records.clear()
            self.connects.clear()
            self.errors.clear()
            self.faults = faults or FaultConfig()

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of captured connects, requests, and errors."""
        with self._lock:
            return {
                "connects": list(self.connects),
                "requests": list(self.records),
                "errors": list(self.errors),
            }

    def _accept_loop(self, sock: socket.socket, source: str) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_conn, args=(conn, source), daemon=True
            ).start()

    def _read_connect_head(self, conn: socket.socket) -> bytes:
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return b""
            buf += chunk
        return buf

    def _wrap_tls(
        self, conn: socket.socket, target_host: str, source: str
    ) -> ssl.SSLSocket | None:
        try:
            return self.ca.context_for_host(target_host).wrap_socket(
                conn, server_side=True
            )
        except (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError):
            return None
        except Exception as err:
            with self._lock:
                self.errors.append(
                    {
                        "kind": "tls_wrap_error",
                        "source": source,
                        "target_host": target_host,
                        "error": repr(err),
                    }
                )
            return None

    def _handle_conn(self, conn: socket.socket, source: str) -> None:
        try:
            conn.settimeout(20.0)
            buf = self._read_connect_head(conn)
            if not buf:
                return
            first = buf.split(b"\r\n", 1)[0].decode("ascii", "replace")
            parts = first.split(" ")
            if len(parts) < 2 or parts[0] != "CONNECT":
                with self._lock:
                    self.errors.append(
                        {
                            "kind": "non_connect_http",
                            "source": source,
                            "first_line": first,
                        }
                    )
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 2\r\n\r\n{}"
                )
                return
            target_host = parts[1].partition(":")[0]
            with self._lock:
                blocked = (
                    source == "session"
                    and target_host.lower() in self.faults.block_connect_hosts
                )
                self.connects.append(
                    {
                        "source": source,
                        "target_host": target_host,
                        "blocked": blocked,
                    }
                )
            if blocked:
                conn.sendall(
                    b"HTTP/1.1 403 Forbidden\r\n"
                    b"Content-Length: 0\r\n"
                    b"Connection: close\r\n\r\n"
                )
                return
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            tls_conn = self._wrap_tls(conn, target_host, source)
            if tls_conn is not None:
                self._serve_tls(tls_conn, target_host, source)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError as err:
            with self._lock:
                self.errors.append({"kind": "conn_oserror", "error": repr(err)})
        finally:
            with contextlib.suppress(OSError):
                conn.close()

    def _record_request(
        self,
        meta: dict[str, Any],
        raw: bytes,
        headers_lower: dict[str, str],
    ) -> tuple[int, str, bytes]:
        ce = headers_lower.get("content-encoding", "")
        decoded, dec_err = decompress_body(raw, ce)
        body_text: str | None
        body_b64: str | None = None
        body_json: Any = None
        try:
            body_text = decoded.decode("utf-8")
            if body_text.strip():
                with contextlib.suppress(ValueError):
                    body_json = json.loads(body_text)
        except UnicodeDecodeError:
            body_text = None
            body_b64 = base64.b64encode(decoded).decode("ascii")
        status, ctype, data = reply_for(
            (meta["host"], meta["path"]),
            headers_lower,
            decoded,
            self.now_int,
            faults=self.faults,
        )
        with self._lock:
            self.records.append(
                {
                    **meta,
                    "headers": headers_lower,
                    "content_encoding": ce,
                    "decompress_error": dec_err,
                    "body_raw_len": len(raw),
                    "body_decoded_len": len(decoded),
                    "body_text": body_text,
                    "body_b64": body_b64,
                    "body_json": body_json,
                    "response_status": status,
                }
            )
        return status, ctype, data

    def _serve_tls(
        self, tls_conn: ssl.SSLSocket, target_host: str, source: str
    ) -> None:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            def _dispatch(self) -> None:
                raw = self._read_body()
                sp = urlsplit(self.path)
                host = (self.headers.get("host") or target_host).split(":", 1)[0]
                headers_list = [[k, v] for k, v in self.headers.items()]
                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                meta = {
                    "source": source,
                    "host": host,
                    "method": self.command,
                    "path": sp.path,
                    "query": sp.query,
                    "headers_list": headers_list,
                }
                status, ctype, data = proxy._record_request(meta, raw, headers_lower)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                for hk, hv in extra_reply_headers(
                    sp.path, status, proxy.now_int
                ).items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(data)

            def _read_body(self) -> bytes:
                te = (self.headers.get("transfer-encoding") or "").lower()
                if "chunked" in te:
                    chunks: list[bytes] = []
                    while True:
                        line = self.rfile.readline().strip()
                        size = int(line.split(b";", 1)[0], 16) if line else 0
                        if size == 0:
                            self.rfile.readline()
                            return b"".join(chunks)
                        chunks.append(self.rfile.read(size))
                        self.rfile.read(2)
                n = int(self.headers.get("content-length") or 0)
                return self.rfile.read(n) if n else b""

        for verb in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"):
            setattr(_Handler, f"do_{verb}", _Handler._dispatch)
        _Handler(tls_conn, ("127.0.0.1", 0), cast(Any, None))


def make_mitm_upstream_dialer(
    upstream_tcp_port: int, ca_crt_path: str
) -> UpstreamDialer:
    """Build an offline `UpstreamDialer` routing `CredentialProxyServer` to MITM."""
    ssl_ctx = ssl.create_default_context(cafile=ca_crt_path)
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ssl_ctx.set_alpn_protocols(["http/1.1"])

    async def _dial(
        host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        try:
            async with asyncio.timeout(15.0):
                reader, writer = await asyncio.open_connection(
                    "127.0.0.1", upstream_tcp_port
                )
                with contextlib.ExitStack() as cleanup:
                    cleanup.callback(writer.close)
                    target = f"{host}:{port}"
                    writer.write(
                        f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode(
                            "ascii"
                        )
                    )
                    await writer.drain()
                    head = await reader.readuntil(b"\r\n\r\n")
                    if not head.startswith(b"HTTP/1.1 200"):
                        raise UpstreamConnectError(
                            502,
                            "upstream_connect_failed",
                            f"MITM rejected CONNECT for {host}",
                        )
                    await writer.start_tls(ssl_ctx, server_hostname=host)
                    cleanup.pop_all()
                    return reader, writer
        except TimeoutError as err:
            raise UpstreamConnectError(
                504, "upstream_timeout", f"MITM connection timed out for {host}"
            ) from err
        except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as err:
            raise UpstreamConnectError(
                502, "upstream_connect_failed", f"MITM connection failed for {host}"
            ) from err

    return _dial


class CapturingDaemonBridge:
    """Unix-to-TCP byte relay to loopback `cliproxyclid`."""

    def __init__(self, sock_path: str, target_port: int) -> None:
        self.sock_path = sock_path
        self._target = ("127.0.0.1", target_port)
        self._sock = _bind_unix_socket(sock_path, 64)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        """Start accepting Unix socket connections to forward to loopback TCP."""
        self._thread.start()

    def stop(self) -> None:
        """Stop forwarding, join the accept thread, and unlink the bridge socket."""
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with contextlib.suppress(OSError):
            os.unlink(self.sock_path)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            client.settimeout(None)
            threading.Thread(target=self._pipe, args=(client,), daemon=True).start()

    def _pipe(self, client: socket.socket) -> None:
        try:
            upstream = socket.create_connection(self._target, timeout=10.0)
        except OSError:
            client.close()
            return

        def _relay(src: socket.socket, dst: socket.socket) -> None:
            with contextlib.suppress(OSError):
                while data := src.recv(16384):
                    dst.sendall(data)
            with contextlib.suppress(OSError):
                dst.shutdown(socket.SHUT_WR)

        t1 = threading.Thread(target=_relay, args=(client, upstream), daemon=True)
        t2 = threading.Thread(target=_relay, args=(upstream, client), daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        client.close()
        upstream.close()
