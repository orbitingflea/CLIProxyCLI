"""Shared helpers for CLIProxyCLI account contribution tests."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import sqlite3
import tempfile
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, cast

from cliproxycli.contribute.settings import TEST_SCRATCH, Settings
from cliproxycli.contribute.web import Server
from cliproxycli.providers.agy import TOKEN_FILE

MGMT_KEY = "contribute-test-management-key-123456"
POST_HEADERS = {
    "Origin": "https://test.invalid",
    "Sec-Fetch-Site": "same-origin",
}


def scratch_dir(suffix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a test scratch directory under `/tmp/cliproxycli-contribute-test-*`."""
    return tempfile.TemporaryDirectory(prefix=TEST_SCRATCH + suffix, dir="/tmp")


class UnixClient(http.client.HTTPConnection):
    """Connect an HTTP/1.1 client over an AF_UNIX stream socket."""

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect(self.host)


def unix_request(
    sock_path: str,
    method: str,
    path: str,
    data: dict[str, Any] | None = None,
    **extra: str,
) -> tuple[int, bytes, dict[str, str]]:
    """Send one HTTP request over `sock_path` with default gate headers."""
    client = UnixClient(sock_path)
    headers = {
        "Host": "test.invalid",
        "X-Auth-Email": "gate@example.invalid",
        **extra,
    }
    payload: str | None = None
    if data is not None:
        payload = json.dumps(data)
        headers["Content-Type"] = "application/json"
    client.request(method, path, payload, headers)
    resp = client.getresponse()
    result = resp.status, resp.read(), dict(resp.getheaders())
    client.close()
    return result


def post_json(
    sock_path: str, path: str, data: dict[str, str], **extra: str
) -> tuple[int, Any]:
    """Send an authenticated same-origin JSON POST under `/add-account/`."""
    status, body, _ = unix_request(
        sock_path,
        "POST",
        "/add-account/" + path,
        data,
        **{**POST_HEADERS, **extra},
    )
    return status, json.loads(body) if status == 200 else body


def extract_nonce(page: bytes) -> str:
    """Extract the `data-nonce` attribute from a rendered contribute HTML form."""
    match = re.search(rb'data-nonce="([A-Za-z0-9_-]+)"', page)
    assert match is not None
    return match[1].decode("ascii")


def poll_codex_http(sock_path: str, nonce: str, **extra: str) -> dict[str, str]:
    """Poll `/add-account/codex/poll` until a terminal result arrives."""
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        status, data = post_json(sock_path, "codex/poll", {"nonce": nonce}, **extra)
        assert status == 200, data
        if data.get("status") != "pending":
            return cast(dict[str, str], data)
        time.sleep(0.05)
    raise AssertionError("codex poll timed out")


@contextmanager
def running_server(settings: Settings) -> Generator[Server]:
    """Serve the contribute pages of `settings` from a thread."""
    with Server(settings) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5.0)


def connect_without_insert(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    """Act as `sqlite3.connect`, but let every INSERT fail."""
    db = sqlite3.Connection(*args, **kwargs)
    db.set_authorizer(
        lambda action, *_: (
            sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_INSERT
            else sqlite3.SQLITE_OK
        )
    )
    return db


def write_pool_config(
    path: Path,
    state_dir: Path,
    *,
    top_extra: str = "",
    extra: str = "",
    mgmt_key: str = MGMT_KEY,
) -> Path:
    """Write a minimal valid CLIProxyCLI `config.toml` with `[management]`."""
    mgmt_block = ""
    if mgmt_key:
        mgmt_block = (
            "\n[management]\n"
            'listen = "127.0.0.1"\n'
            "port = 18733\n"
            f'key = "{mgmt_key}"\n'
        )
    path.write_text(
        f"state_dir = {json.dumps(str(state_dir))}\n{top_extra}{mgmt_block}{extra}",
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


def make_test_settings(root: Path, **overrides: Any) -> Settings:
    """Build valid test-mode `Settings` for the pool config in `root`."""
    config = root / "config.toml"
    if not config.exists():
        write_pool_config(config, root / "pool")
    settings = Settings(
        mode="test",
        state=root / "intake",
        config=config,
        hosts=("test.invalid",),
        socket=str(root / "http.sock"),
        peer_uid=os.getuid(),
        management_url="http://127.0.0.1:18733",
        management_key=MGMT_KEY,
        login_argv=("/bin/true",),
    )
    return replace(settings, **overrides)


def write_claude_login(home: Path, **opts: Any) -> None:
    """Populate a fake Claude private home with credentials and oauthAccount."""
    uuid = opts.get("uuid", "account-1")
    email = opts.get("email", "fake@example.invalid")
    token = opts.get("token", "FAKE-login")
    expires_at = opts.get("expires_at", 2_000_000_000_000)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    (home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": token + "-access",
                    "refreshToken": token + "-refresh",
                    "expiresAt": expires_at,
                    "rateLimitTier": "default_claude_max_5x",
                    "subscriptionType": "max",
                }
            }
        ),
        encoding="utf-8",
    )
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": uuid,
                    "emailAddress": email,
                }
            }
        ),
        encoding="utf-8",
    )


def codex_jwt(claims: dict[str, Any]) -> str:
    """Build an unsigned synthetic JWT carrying `claims`."""
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode("ascii")
    payload = (
        base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8"))
        .rstrip(b"=")
        .decode("ascii")
    )
    return f"{header}.{payload}.sig"


def codex_auth_doc(
    account_id: str = "acct-codex-1",
    email: str = "codex@example.invalid",
    token: str = "FAKE-codex",
    refresh: str | None = None,
    user_id: str = "user-codex-1",
) -> dict[str, Any]:
    """Build a synthetic Codex `auth.json` dictionary."""
    return {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": {
            "id_token": codex_jwt(
                {
                    "email": email,
                    "https://api.openai.com/auth": {"chatgpt_user_id": user_id},
                }
            ),
            "access_token": codex_jwt({"exp": 2_000_000_000, "jti": token}),
            "refresh_token": refresh if refresh is not None else token + "-refresh",
            "account_id": account_id,
        },
    }


def write_codex_auth(home: Path, **fields: Any) -> None:
    """Write `codex_auth_doc(**fields)` into `home` as its `auth.json`."""
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    (home / "auth.json").write_text(
        json.dumps(codex_auth_doc(**fields)), encoding="utf-8"
    )


def agy_token_doc(
    email: str = "agy@example.invalid",
    token: str = "FAKE-agy",
) -> dict[str, Any]:
    """Build a synthetic Antigravity token JSON dictionary."""
    return {
        "auth_method": "oauth",
        "id_token_email": email,
        "token": {
            "access_token": "ya29." + token,
            "refresh_token": "1//" + token,
            "expiry": "2035-01-01T00:00:00Z",
        },
    }


def write_agy_token(home: Path, **fields: str) -> None:
    """Write `agy_token_doc(**fields)` into `home` as its OAuth token file."""
    target = home / TOKEN_FILE
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    target.write_text(json.dumps(agy_token_doc(**fields)), encoding="utf-8")


class StubManagementServer:
    """Minimal loopback HTTP server mimicking `cliproxyclid`'s management API."""

    def __init__(self, *, status: int = 200, redirect_to: str | None = None) -> None:
        self.status = status
        self.redirect_to = redirect_to
        self.calls: list[tuple[str, str | None]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                auth = self.headers.get("Authorization")
                outer.calls.append((self.path, auth))
                if outer.redirect_to is not None:
                    self.send_response(302)
                    self.send_header("Location", outer.redirect_to)
                    self.end_headers()
                    return
                if auth != f"Bearer {MGMT_KEY}":
                    self.send_response(401)
                    self.end_headers()
                    return
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

        self._httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._thread.join(timeout=5.0)
        self._httpd.server_close()
