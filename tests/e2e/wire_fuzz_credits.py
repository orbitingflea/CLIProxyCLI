"""Offline Claude reset-credit wire parity check for `wire_fuzz_daemon`."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cliproxycli.providers.claude_bun import BunSender
from cliproxycli.providers.claude_credits import (
    CREDITS_PATH,
    ClaudeCredits,
    ClaudeResetCreditsService,
)
from cliproxycli.reset_claims import ResetClaims
from e2e.wire_fuzz_diff import Finding
from e2e.wire_fuzz_pki import FuzzCA

_UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
_GET_REPLY = json.dumps(
    {
        "five_hour": {"utilization": 10.0},
        "cedar_ember": {
            "eligible": True,
            "next_grant_id": "grant_fuzz_1",
            "grants": [
                {
                    "id": "grant_fuzz_1",
                    "resets_left": 1,
                    "ends_at": "2099-01-01T00:00:00Z",
                    "paused": False,
                    "usable_now": True,
                    "type": "weekly",
                }
            ],
        },
    }
).encode("utf-8")


class _ParityTlsServer:
    def __init__(self, ca: FuzzCA) -> None:
        self.requests: list[tuple[str, list[tuple[str, str]], bytes]] = []
        captured = self.requests

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            def _handle(self, reply: bytes) -> None:
                size = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(size) if size else b""
                captured.append((self.requestline, list(self.headers.items()), body))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def do_GET(self) -> None:
                self._handle(_GET_REPLY)

            def do_POST(self) -> None:
                self._handle(b'{"result":"reset"}')

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._srv.socket = ca.context_for_host("localhost").wrap_socket(
            self._srv.socket, server_side=True
        )
        self.base_url = f"https://localhost:{self._srv.server_address[1]}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _diff_captured_requests(
    ref_headers: dict[str, str],
    requests: list[tuple[str, list[tuple[str, str]], bytes]],
    org: str,
) -> list[Finding]:
    findings: list[Finding] = []
    if len(requests) != 2:
        return [
            Finding(
                "claude_credits_req_count",
                "daemon_claude_credits",
                f"expected 2 requests, got {len(requests)}",
            )
        ]
    (get_line, get_hdrs, _), (post_line, _, post_body) = requests
    if get_line != f"GET {CREDITS_PATH} HTTP/1.1":
        findings.append(
            Finding("claude_credits_get_line", "daemon_claude_credits:get", get_line)
        )
    got_map = {k.lower(): v for k, v in get_hdrs}
    for key in ("accept", "content-type", "anthropic-beta", "accept-encoding"):
        if key in ref_headers and got_map.get(key) != ref_headers[key]:
            findings.append(
                Finding(
                    "claude_credits_header_diff",
                    f"daemon_claude_credits:{key}",
                    f"got={got_map.get(key)!r} ref={ref_headers[key]!r}",
                )
            )
    if (
        "authorization" in ref_headers
        and got_map.get("authorization") != ref_headers["authorization"]
    ):
        findings.append(
            Finding(
                "claude_credits_auth_diff",
                "daemon_claude_credits:authorization",
                "authorization token mismatch",
            )
        )
    ref_ua = ref_headers.get("user-agent", "")
    want_ua = ref_ua.replace("(external, sdk-cli)", "(external, cli)")
    if ref_ua and got_map.get("user-agent") != want_ua:
        findings.append(
            Finding(
                "claude_credits_ua_diff",
                "daemon_claude_credits:user-agent",
                f"got={got_map.get('user-agent')!r} want={want_ua!r}",
            )
        )
    want_post = f"POST /api/organizations/{org}/reset_rate_limits HTTP/1.1"
    if post_line != want_post:
        findings.append(
            Finding(
                "claude_credits_post_line",
                "daemon_claude_credits:post",
                f"got={post_line!r} want={want_post!r}",
            )
        )
    claim_doc = json.loads(post_body.decode("utf-8"))
    if (
        claim_doc.get("program") != "cedar_ember"
        or claim_doc.get("grant_id") != "grant_fuzz_1"
        or _UUID4_RE.fullmatch(str(claim_doc.get("request_id", ""))) is None
    ):
        findings.append(
            Finding(
                "claude_credits_claim_body",
                "daemon_claude_credits:post",
                f"unexpected claim body={claim_doc!r}",
            )
        )
    return findings


def check_claude_reset_credits_parity(
    claude_usage_wire: dict[str, Any],
    ca: FuzzCA,
    *,
    bin_dir: str | None = None,
    token: str,
    org: str,
) -> tuple[list[Finding], str | None]:
    """Compare local `bun` reset-credit GET/POST wire format against real `claude`."""
    search_path = (
        f"{bin_dir}:{os.environ.get('PATH', '')}" if bin_dir else os.environ.get("PATH")
    )
    bun = shutil.which("bun", path=search_path)
    claude = shutil.which("claude", path=search_path)
    usage_reqs = [
        r
        for r in claude_usage_wire.get("requests", [])
        if r.get("path") == "/api/oauth/usage"
    ]
    if not bun:
        return [], "bun not found on PATH"
    if not claude or not usage_reqs:
        return [], None
    ref_headers = {
        k.lower(): v for k, v in (usage_reqs[0].get("headers") or {}).items()
    }
    srv = _ParityTlsServer(ca)
    sender = BunSender(bun, claude, ca_cert_path=str(ca.ca_crt_path))
    state = tempfile.TemporaryDirectory()
    try:
        claims = ResetClaims(state.name)
        svc = ClaudeResetCreditsService(
            sender, time.time, claims, api_base=srv.base_url
        )
        now = time.time()
        login = ClaudeCredits("cl-1").bind(token, now + 3600.0, org, "user")
        res = svc.claim(login, None)
        if not res.ok or res.outcome != "reset":
            return [
                Finding(
                    "claude_credits_claim_failed",
                    "daemon_claude_credits:claim",
                    f"unexpected consume result={res!r}",
                )
            ], None
        return _diff_captured_requests(ref_headers, srv.requests, org), None
    finally:
        sender.close()
        srv.stop()
        state.cleanup()
