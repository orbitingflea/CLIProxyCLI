"""Codex browser-callback OAuth login driver and local loopback replay."""

from __future__ import annotations

import contextlib
import http.client
import re
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from cliproxycli.contribute.common import CodeLogin, callback_code, oauth_state
from cliproxycli.contribute.settings import Settings
from cliproxycli.telemetry import CODEX_TELEMETRY_ARGS

AUTH_URL = re.compile(rb"https://auth\.openai\.com/oauth/authorize\?[^\s<>\"\\]+")
CALLBACK_PATH = "/auth/callback"
SUCCESS_PATH = "/success"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _loopback_port(url: str, expected_path: str) -> int | None:
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.path != expected_path
        or parts.hostname not in LOOPBACK_HOSTS
        or parts.fragment
        or parts.query
    ):
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    if (
        port is None
        or not 1024 <= port <= 65535
        or parts.netloc != f"{parts.hostname}:{port}"
    ):
        return None
    return port


def _parse_authorize_url(url: str) -> tuple[str, int] | None:
    parts = urlsplit(url)
    query = parse_qs(parts.query, keep_blank_values=True)
    redirect = query.get("redirect_uri", [])
    state = oauth_state(query)
    if parts.fragment or state is None or len(redirect) != 1:
        return None
    port = _loopback_port(redirect[0], CALLBACK_PATH)
    return None if port is None else (state, port)


def _local_success_target(location: str, port: int) -> str | None:
    parts = urlsplit(location)
    if parts.fragment or parts.path != SUCCESS_PATH:
        return None
    allowed_netlocs = ("", f"127.0.0.1:{port}", f"localhost:{port}")
    if parts.netloc not in allowed_netlocs:
        return None
    if parts.netloc and parts.scheme != "http":
        return None
    if not parts.netloc and parts.scheme:
        return None
    return f"{SUCCESS_PATH}?{parts.query}" if parts.query else SUCCESS_PATH


def _local_get(port: int, target: str, timeout: float) -> tuple[int, str | None]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", target, headers={"Connection": "close"})
        resp = conn.getresponse()
        location = resp.getheader("Location")
        resp.read(65536)
        return resp.status, location
    finally:
        conn.close()


class CodexBrowserLogin(CodeLogin):
    """One disposable Codex home and `codex login` browser-callback subprocess."""

    provider = "codex"
    failure = "Callback URL expired or wrong. Start again."
    link = AUTH_URL
    stdin = subprocess.DEVNULL
    callback_port = 0

    def _command(
        self, settings: Settings, home: Path
    ) -> tuple[list[str], dict[str, str]]:
        if not settings.codex_login_argv:
            raise RuntimeError("codex login unavailable")
        argv = [*settings.codex_login_argv, "login", *CODEX_TELEMETRY_ARGS]
        return argv, settings.codex_environment(home)

    def _use_link(self, link: bytes) -> bool:
        url = link.decode("ascii", errors="ignore")
        parsed = _parse_authorize_url(url)
        if parsed is None:
            return False
        self.url = url
        self.state, self.callback_port = parsed
        return True

    def _callback_code(self, value: str) -> str | None:
        if len(value) > 4600 or re.search(r"\s", value):
            return None
        parts = urlsplit(value)
        if (
            parts.scheme != "http"
            or parts.netloc
            not in (f"{host}:{self.callback_port}" for host in LOOPBACK_HOSTS)
            or parts.path != CALLBACK_PATH
            or parts.fragment
        ):
            return None
        code = callback_code(parts.query, self.state)
        return code if code and re.fullmatch(r"[!-~]{1,2048}", code) else None

    def accepts(self, value: str) -> bool:
        """Return whether `value` is a valid loopback callback URL for this session."""
        return self._callback_code(value) is not None

    def _send(self, value: str) -> None:
        """Replay the callback URL to the local `codex login` server."""
        if self.exited():
            raise RuntimeError("login failed")
        query = urlencode({"code": self._callback_code(value), "state": self.state})
        try:
            status, location = _local_get(
                self.callback_port, f"{CALLBACK_PATH}?{query}", timeout=60
            )
        except http.client.HTTPException:
            raise RuntimeError("login failed") from None
        if status >= 400:
            raise RuntimeError("login failed")
        if status in REDIRECT_STATUSES and location:
            success = _local_success_target(location, self.callback_port)
            if success is not None:
                with contextlib.suppress(OSError, http.client.HTTPException):
                    _local_get(self.callback_port, success, timeout=15)
        if not self.exited(30):
            raise RuntimeError("login failed")
