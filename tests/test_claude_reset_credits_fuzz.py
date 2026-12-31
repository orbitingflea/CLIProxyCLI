"""Offline mock-upstream parity, version-diff, and stateful fuzz tests for Claude."""

from __future__ import annotations

import gzip
import json
import logging
import os
import random
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import LocalTlsServer, http_reply, iso

from cliproxycli.providers import claude_bun
from cliproxycli.providers.claude_bun import (
    BunSender,
    claude_credit_headers,
)
from cliproxycli.providers.claude_credits import (
    CREDITS_PATH,
    ClaudeCreditLogin,
    ClaudeCredits,
    ClaudeResetCreditsService,
)
from cliproxycli.reset_claims import ResetClaims
from cliproxycli.reset_credits import ConsumeResult

TOKEN = "fake-claude-oat-offline-fuzz-token"
ORG = "org-fuzz-0001"
UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
BUN_BIN = shutil.which("bun") or ""


def _fake_claude_bin(
    scratch: Path, embedded_bun: str | None, version: str = "2.1.346"
) -> str:
    path = scratch / "bin" / "claude"
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = f"# Bun v{embedded_bun} (deadbeef0) Linux x64\n" if embedded_bun else ""
    path.write_text(
        f'#!/bin/sh\necho "{version} (Claude Code)"\n{marker}',
        encoding="utf-8",
    )
    os.chmod(path, 0o755)
    return str(path)


def test_claude_credit_headers_follow_axios_order() -> None:
    ua = "claude-cli/2.1.346 (external, cli)"
    assert claude_credit_headers(TOKEN, ua, None) == [
        ["Accept", "application/json, text/plain, */*"],
        ["Content-Type", "application/json"],
        ["User-Agent", ua],
        ["Authorization", f"Bearer {TOKEN}"],
        ["anthropic-beta", "oauth-2025-04-20"],
        ["Accept-Encoding", "gzip, compress, deflate, br"],
    ]
    post_h = claude_credit_headers(TOKEN, ua, '{"a":"é"}')
    assert post_h[5] == ["Content-Length", "10"] and len(post_h) == 7


@pytest.mark.skipif(not BUN_BIN, reason="bun not installed on PATH")
def test_real_bun_patch_mismatch_allowed_logged_and_wire_parity(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bun_ver = subprocess.check_output([BUN_BIN, "--version"], text=True).strip()
    major, minor, patch = (int(x) for x in bun_ver.split("."))
    # Embedded Bun one patch ahead (mirrors local bun 1.4.5 vs Claude 1.4.6)
    claude_bun_ver = f"{major}.{minor}.{patch + 1}"
    claude_path = _fake_claude_bin(tmp_path, claude_bun_ver, version="2.1.346")
    srv = LocalTlsServer(tmp_path)
    sender = BunSender(BUN_BIN, claude_path, ca_cert_path=srv.ca)
    try:
        cedar = {
            "eligible": True,
            "next_grant_id": "grant_1",
            "grants": [
                {
                    "id": "grant_1",
                    "resets_left": 2,
                    "ends_at": "2099-01-01T00:00:00Z",
                    "paused": False,
                    "usable_now": True,
                    "type": "weekly",
                }
            ],
        }
        payload = json.dumps({"five_hour": None, "cedar_ember": cedar}).encode("utf-8")
        srv.answer = http_reply(200, gzip.compress(payload), encoding="gzip")

        with caplog.at_level(
            logging.WARNING, logger="cliproxycli.providers.claude_bun"
        ):
            claims = ResetClaims(str(tmp_path))
            svc = ClaudeResetCreditsService(
                sender, time.time, claims, api_base=srv.base_url
            )
            account = ClaudeCredits("acct-1")
            login = account.bind(TOKEN, time.time() + 3600, ORG, "user")
            assert svc.read_credits(login, time.time() - 10)
            summary = login.account.cached(time.time())
        assert summary is not None
        assert summary.available_count == 2
        assert summary.next_credit_id == "grant_1"
        assert any(
            bun_ver in rec.message and claude_bun_ver in rec.message
            for rec in caplog.records
        )
        assert all(TOKEN not in rec.message for rec in caplog.records)

        # Claim on same account resumes TLS session & sends exact axios headers
        res = svc.claim(login, "grant_1")
        assert res.ok and res.outcome == "reset"
        assert len(srv.requests) == 3 and srv.requests[0][0] == srv.requests[1][0]
        _, (get_head, get_body, _), (post_head, post_body, _) = srv.requests
        assert get_head[0] == f"GET {CREDITS_PATH} HTTP/1.1"
        assert get_body == b""
        assert (
            post_head[0] == f"POST /api/organizations/{ORG}/reset_rate_limits HTTP/1.1"
        )
        claim_doc = json.loads(post_body.decode("utf-8"))
        assert claim_doc["program"] == "cedar_ember"
        assert claim_doc["grant_id"] == "grant_1"
        assert UUID4_RE.fullmatch(claim_doc["request_id"]) is not None
        want_common = [
            "Accept: application/json, text/plain, */*",
            "Content-Type: application/json",
            "User-Agent: claude-cli/2.1.346 (external, cli)",
            f"Authorization: Bearer {TOKEN}",
            "anthropic-beta: oauth-2025-04-20",
            "Accept-Encoding: gzip, compress, deflate, br",
            f"Host: localhost:{srv.port}",
            "Connection: keep-alive",
        ]
        assert sorted(get_head[1:]) == sorted(want_common)
        assert sorted(post_head[1:]) == sorted(
            [*want_common, f"Content-Length: {len(post_body)}"]
        )
        if (major, minor) >= (1, 4):
            assert srv.connections == [False, True, True]
    finally:
        sender.close()
        srv.stop()


@pytest.mark.skipif(not BUN_BIN, reason="bun not installed on PATH")
def test_real_bun_missing_embedded_marker_and_timeout_no_token_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude_path = _fake_claude_bin(tmp_path, None, version="2.1.346")
    srv = LocalTlsServer(tmp_path)
    sender = BunSender(BUN_BIN, claude_path, ca_cert_path=srv.ca)
    try:
        status, text = sender("a1", f"{srv.base_url}{CREDITS_PATH}", TOKEN, None)
        assert status == 200 and "five_hour" in text

        monkeypatch.setattr(claude_bun, "READ_S", 0.3)
        srv.answer = None
        with pytest.raises(OSError, match="timeout") as exc:
            sender("a1", f"{srv.base_url}{CREDITS_PATH}", TOKEN, None)
        assert TOKEN not in str(exc.value)
    finally:
        sender.close()
        srv.stop()


class _MockAnthropicUpstream:
    """Deterministic stateful mock upstream covering all reset-credit edge cases."""

    def __init__(self, rng: random.Random, now_ref: list[float]) -> None:
        self.rng = rng
        self.now_ref = now_ref
        self.grants: dict[str, dict[str, Any]] = {}
        self.cooldown_until: float = 0.0
        self.redeemed_req_ids: set[str] = set()
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.reset_grants()

    def reset_grants(self) -> None:
        now = self.now_ref[0]
        self.grants = {
            "g_wk": {
                "id": "g_wk",
                "resets_left": 3,
                "ends_at": iso(now + 3600.0),
                "paused": False,
                "usable_now": True,
                "type": "weekly",
            },
            "g_sess": {
                "id": "g_sess",
                "resets_left": 2,
                "ends_at": iso(now + 1800.0),
                "paused": False,
                "usable_now": True,
                "clears": ["five_hour"],
            },
            "g_paused": {
                "id": "g_paused",
                "resets_left": 1,
                "ends_at": iso(now + 3600.0),
                "paused": True,
                "usable_now": True,
                "type": "full",
            },
            "g_expired": {
                "id": "g_expired",
                "resets_left": 1,
                "ends_at": iso(now - 60.0),
                "paused": False,
                "usable_now": True,
                "type": "session",
            },
        }

    def __call__(
        self, account: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        del account
        assert token == TOKEN
        assert begin_by > self.now_ref[0] - 10.0
        if body is None:
            self.calls.append(("GET", url, None))
            return self._handle_read()
        doc = json.loads(body)
        assert doc["program"] == "cedar_ember"
        assert UUID4_RE.fullmatch(doc["request_id"]) is not None
        self.calls.append(("POST", url, doc))
        return self._handle_claim(doc["grant_id"], doc["request_id"])

    def _handle_read(self) -> tuple[int, str]:
        roll = self.rng.random()
        if roll < 0.12:
            raise OSError("simulated read timeout")
        if roll < 0.22:
            return 503, "{}"
        now = self.now_ref[0]
        live_ids = [gid for gid, g in self.grants.items() if _grant_is_live(g, now)]
        cedar = {
            "eligible": True,
            "grants": list(self.grants.values()),
            "next_grant_id": live_ids[0] if live_ids else None,
        }
        return 200, json.dumps({"five_hour": {"utilization": 90}, "cedar_ember": cedar})

    def _handle_claim(self, grant_id: str, request_id: str) -> tuple[int, str]:
        now = self.now_ref[0]
        scenario = self.rng.choices(
            [
                "normal",
                "cooldown",
                "unavailable",
                "timeout_committed",
                "timeout_uncommitted",
                "not_limited",
                "rate_limited",
                "auth_error",
                "server_500",
            ],
            weights=[30, 12, 12, 10, 10, 8, 6, 6, 6],
            k=1,
        )[0]
        fixed: dict[str, tuple[int, str]] = {
            "rate_limited": (429, '{"error":"rate_limit"}'),
            "auth_error": (401, '{"error":"unauthorized"}'),
            "server_500": (500, "internal"),
            "unavailable": (200, json.dumps({"result": "unavailable"})),
            "not_limited": (200, json.dumps({"result": "not_limited"})),
        }
        if scenario == "timeout_uncommitted":
            raise OSError("simulated claim timeout")
        if scenario in fixed:
            return fixed[scenario]
        if scenario == "cooldown" or now < self.cooldown_until:
            self.cooldown_until = max(self.cooldown_until, now + 120.0)
            return 200, json.dumps({"result": "cooldown"})
        grant = self.grants[grant_id]
        assert _grant_is_live(grant, now)
        grant["resets_left"] -= 1
        self.redeemed_req_ids.add(request_id)
        if scenario == "timeout_committed":
            raise OSError("dropped reply after commit")
        return 200, json.dumps({"result": "reset"})


def _grant_is_live(grant: dict[str, Any], now: float) -> bool:
    return (
        not grant["paused"]
        and grant["usable_now"]
        and grant["resets_left"] > 0
        and datetime.fromisoformat(grant["ends_at"]).timestamp() > now
    )


def _check_claim(
    upstream: _MockAnthropicUpstream,
    res: ConsumeResult,
    posts: list[dict[str, Any]],
    held: ConsumeResult | None,
) -> ConsumeResult | None:
    """Check what one click sent and said; return the result that blocks the next."""
    if held is not None:
        assert not posts
        if res.error != "upstream_error":
            assert (res.error, res.request_id) == (held.error, held.request_id)
        return held
    assert len(posts) <= 1
    if not posts:
        assert res.error == "upstream_error" or res.outcome == "no_credit"
        return None
    if res.error == "unconfirmed":
        return res
    used = posts[0]["request_id"] in upstream.redeemed_req_ids
    assert (res.request_id == posts[0]["request_id"]) == used
    return res if used else None


def _check_read(
    upstream: _MockAnthropicUpstream,
    svc: ClaudeResetCreditsService,
    login: ClaudeCreditLogin,
) -> None:
    """Read the balance and check that it shows each live grant and no other."""
    now, before = upstream.now_ref[0], len(upstream.calls)
    fresh = svc.read_credits(login, now - 30.0)
    summary = login.account.cached(now)
    options = summary.options if summary else ()
    shown = {opt.credit_id: opt.available_count for opt in options}
    assert not shown.keys() & {"g_paused", "g_expired"}
    if fresh and len(upstream.calls) > before:
        assert shown == {
            grant_id: grant["resets_left"]
            for grant_id, grant in upstream.grants.items()
            if _grant_is_live(grant, now)
        }


@pytest.mark.parametrize("seed", [55, 101, 202, 303])
def test_claude_reset_credits_stateful_mock_fuzz(
    seed: int, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rng = random.Random(seed)
    now = [1_750_000_000.0]
    upstream = _MockAnthropicUpstream(rng, now)
    claims = ResetClaims(str(tmp_path))
    svc = ClaudeResetCreditsService(upstream, lambda: now[0], claims)
    account = ClaudeCredits("a1")
    held: ConsumeResult | None = None
    seen_outcomes: set[str] = set()

    with caplog.at_level(logging.DEBUG, logger="cliproxycli.providers.claude_credits"):
        for _ in range(400):
            action = rng.choices(
                [
                    "read",
                    "claim",
                    "advance",
                    "expired_token",
                    "bad_org",
                    "refill",
                    "release",
                ],
                weights=[30, 40, 18, 4, 4, 8, 20],
                k=1,
            )[0]
            if action == "advance":
                now[0] += rng.choice([5.0, 60.0, 200.0, 700.0, 2000.0])
            elif action == "refill":
                upstream.reset_grants()
            elif action == "release":
                if held is not None and held.request_id is not None:
                    claims.heard(held.request_id)
                elif held is not None:
                    (tmp_path / "reset-claims").unlink()
                held = None
            elif action in ("expired_token", "bad_org"):
                before = len(upstream.calls)
                if action == "expired_token":
                    login = account.bind(TOKEN, now[0] - 1.0, ORG, "user")
                    assert not svc.read_credits(login, now[0])
                    res = svc.claim(login, "g_wk")
                    assert not res.ok and res.error == "needs_login"
                else:
                    with pytest.raises(ValueError):
                        account.bind(TOKEN, now[0] + 3600.0, "bad/org", "user")
                assert len(upstream.calls) == before
            elif action == "read":
                login = account.bind(TOKEN, now[0] + 3600.0, ORG, "user")
                _check_read(upstream, svc, login)
            else:
                gid = rng.choice(["g_wk", "g_sess", "g_expired"])
                before_n = len(upstream.calls)
                login = account.bind(TOKEN, now[0] + 3600.0, ORG, "user")
                res = svc.claim(login, gid)
                calls = [body for _, _, body in upstream.calls[before_n:]]
                assert calls[:1] == [None]
                seen_outcomes.add(res.outcome or res.error or "err")
                posts = [body for body in calls if body is not None]
                held = _check_claim(upstream, res, posts, held)

    assert {"reset", "cooldown", "unconfirmed", "already_redeemed"} <= seen_outcomes
    assert all(TOKEN not in rec.message for rec in caplog.records)
