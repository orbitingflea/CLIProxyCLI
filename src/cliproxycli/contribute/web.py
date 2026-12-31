"""Unix-socket-only write-only HTTP server with SO_PEERCRED verification."""

from __future__ import annotations

import fcntl
import json
import re
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
from typing import IO, TYPE_CHECKING, Any, cast

from cliproxycli.contribute.agy import AgyLogin
from cliproxycli.contribute.claude import ClaudeLogin
from cliproxycli.contribute.codex import CodexLogin
from cliproxycli.contribute.codex_browser import CodexBrowserLogin
from cliproxycli.contribute.common import CodeLogin, LoginProcess, private_dir
from cliproxycli.contribute.intake import CodexBrowserBusyError, Intake
from cliproxycli.contribute.settings import Settings
from cliproxycli.model import Provider

if TYPE_CHECKING:
    _Req = socket.socket | tuple[bytes, socket.socket]

STATIC = Path(__file__).with_name("static")
BASE = "/add-account/"

_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
)
_EMAIL_RE = re.compile(r"[^\s@,]{1,254}@[^\s@,]{1,254}")
_FORM_ROUTES: dict[str, tuple[Provider, str]] = {
    BASE + "claude": ("claude", "form.html"),
    BASE + "codex": ("codex", "codex.html"),
    BASE + "agy": ("agy", "agy.html"),
}
_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    BASE + "form.js": ("form.js", "text/javascript"),
    BASE + "codex.js": ("codex.js", "text/javascript"),
    BASE + "form.css": ("form.css", "text/css"),
}
_START_ROUTES: dict[str, type[LoginProcess]] = {
    BASE + "start": ClaudeLogin,
    BASE + "codex/start": CodexLogin,
    BASE + "codex/browser/start": CodexBrowserLogin,
    BASE + "agy/start": AgyLogin,
}
_SUBMIT_ROUTES: dict[str, tuple[type[CodeLogin], str]] = {
    BASE + "submit": (ClaudeLogin, "code"),
    BASE + "codex/browser/submit": (CodexBrowserLogin, "callback"),
    BASE + "agy/submit": (AgyLogin, "code"),
}
_POLL_ROUTE = BASE + "codex/poll"
_WORKER_SLOTS = 16


def _claim_state(state: Path) -> IO[bytes]:
    private_dir(state)
    lock = (state / "serve.lock").open("wb")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("another service is using this state directory") from None
    return lock


class Server(ThreadingMixIn, UnixStreamServer):
    """Unix-socket HTTP server bound to one trusted `SO_PEERCRED` peer UID."""

    request_queue_size = max(UnixStreamServer.request_queue_size, _WORKER_SLOTS)

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.slots = threading.BoundedSemaphore(_WORKER_SLOTS)
        self._state_lock = _claim_state(settings.state)
        super().__init__(settings.socket, Handler, bind_and_activate=False)
        try:
            self.intake = Intake(settings)
            path = Path(settings.socket)
            if path.is_socket():
                path.unlink()
            self.server_bind()
            self.server_activate()
            path.chmod(0o660)
        except BaseException:
            self.server_close()
            raise

    def verify_request(self, request: _Req, client_address: Any) -> bool:
        """Accept only connections whose kernel peer UID matches `peer_uid`."""
        del client_address
        sock = cast(socket.socket, request)
        _, uid, _ = struct.unpack(
            "iII", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        sock.settimeout(10)
        return cast(bool, uid == self.settings.peer_uid)

    def process_request(self, request: _Req, client_address: Any) -> None:
        """Throttle concurrent request threads with a bounded semaphore."""
        self.slots.acquire()
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request: _Req, client_address: Any) -> None:
        """Handle one request and release its concurrency slot."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: _Req, client_address: Any) -> None:
        """Suppress server tracebacks so no request bytes reach logs."""
        del request, client_address

    def server_close(self) -> None:
        """Signal shutdown, join active request threads, and close intake."""
        intake = getattr(self, "intake", None)
        if intake is not None:
            intake.closed.set()
        super().server_close()
        if intake is not None:
            intake.close()
        self._state_lock.close()


class Handler(BaseHTTPRequestHandler):
    """Write-only HTTP request handler with strict gate and origin checks."""

    @property
    def _srv(self) -> Server:
        return cast(Server, self.server)

    def log_message(self, *args: Any, **kwargs: Any) -> None:
        """Suppress HTTP access logs so no headers or bodies leak."""
        del args, kwargs

    def reply(
        self, status: int, body: bytes, content_type: str = "text/plain; charset=utf-8"
    ) -> None:
        """Write an HTTP response with fixed security headers."""
        self.send_response_only(status)
        for key, value in (
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
            ("Content-Security-Policy", _CSP),
            ("Referrer-Policy", "no-referrer"),
            ("X-Content-Type-Options", "nosniff"),
            ("Connection", "close"),
        ):
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        """Reply with a fixed rejection body instead of stdlib HTML errors."""
        del message, explain
        self.reply(code, b"Request rejected.\n")

    def gate(self) -> tuple[str, str]:
        """Validate single `Host` and `X-Auth-Email` gate headers."""
        host = self.headers.get("Host", "")
        email = self.headers.get("X-Auth-Email", "")
        if (
            len(self.headers.get_all("Host", [])) != 1
            or host not in self._srv.settings.hosts
            or len(self.headers.get_all("X-Auth-Email", [])) != 1
            or not _EMAIL_RE.fullmatch(email)
        ):
            raise ValueError("gate required")
        return email, host

    def _serve_form(self, email: str, host: str, provider: Provider, page: str) -> None:
        try:
            nonce = self._srv.intake.issue(email, host, provider=provider)
        except RuntimeError:
            self.reply(429, b"Try again later.\n")
            return
        body = (STATIC / page).read_bytes().replace(b"{{nonce}}", nonce.encode())
        self.reply(200, body, "text/html; charset=utf-8")

    def do_GET(self) -> None:
        """Serve account forms and static assets to authenticated gate requests."""
        try:
            email, host = self.gate()
        except ValueError:
            self.reply(403, b"Request rejected.\n")
            return
        form_target = _FORM_ROUTES.get(self.path)
        if form_target is not None:
            self._serve_form(email, host, form_target[0], form_target[1])
            return
        asset = _STATIC_ASSETS.get(self.path)
        if asset is not None:
            self.reply(200, (STATIC / asset[0]).read_bytes(), asset[1])
            return
        self.reply(404, b"Not found.\n")

    def _parse_body(self, host: str, keys: set[str], raw: bytes) -> dict[str, str]:
        if (
            self.headers.get_all("Origin", []) != ["https://" + host]
            or self.headers.get("Sec-Fetch-Site") != "same-origin"
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            raise ValueError("origin or format")
        body = json.loads(raw)
        if (
            not isinstance(body, dict)
            or set(body) != keys
            or not all(isinstance(v, str) for v in body.values())
        ):
            raise ValueError("body")
        return cast(dict[str, str], body)

    def _dispatch_post(
        self, email: str, host: str, body: dict[str, str]
    ) -> dict[str, str]:
        intake = self._srv.intake
        nonce = body["nonce"]
        if self.path in _START_ROUTES:
            login = intake.start(nonce, email, host, _START_ROUTES[self.path])
            if isinstance(login, CodexLogin):
                return {"url": login.url, "code": login.code}
            return {"url": login.url}
        if self.path in _SUBMIT_ROUTES:
            driver, field = _SUBMIT_ROUTES[self.path]
            return intake.submit(nonce, email, host, driver, body[field])
        return intake.poll_codex(nonce, email, host)

    def do_POST(self) -> None:
        """Handle write-only login start, poll, and submit JSON POST requests."""
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 8192:
                raise ValueError("size")
            raw = self.rfile.read(size)
            email, host = self.gate()
            keys = {"nonce"}
            if self.path in _SUBMIT_ROUTES:
                keys.add(_SUBMIT_ROUTES[self.path][1])
            elif self.path not in _START_ROUTES and self.path != _POLL_ROUTE:
                self.reply(404, b"Not found.\n")
                return
            body = self._parse_body(host, keys, raw)
            payload = self._dispatch_post(email, host, body)
            self.reply(200, json.dumps(payload).encode("utf-8"), "application/json")
        except CodexBrowserBusyError:
            self.reply(409, b"Another browser login is in progress.\n")
        except (ValueError, TypeError):
            self.reply(403, b"Request rejected.\n")
        except (OSError, RuntimeError):
            self.reply(503, b"Try again later.\n")
