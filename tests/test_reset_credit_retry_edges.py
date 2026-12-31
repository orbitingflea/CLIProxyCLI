"""Reset clicks that overlap, repeat, or follow a refusal or a lost reply."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    assert_still_limited,
    claude_balance,
    claude_daemon,
    codex_credit,
    codex_daemon,
    codex_state,
    mark_limited,
    post_consume,
)

from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.claude_credits import (
    ClaudeCreditLogin,
    ClaudeCredits,
    ClaudeResetCreditsService,
)
from cliproxycli.reset_claims import ResetClaims
from cliproxycli.reset_credits import ConsumeResult


@pytest.mark.parametrize(
    "error",
    [
        {"code": 429, "message": "rate limit"},
        {"httpStatusCode": 429},
        {"code": -32000, "message": "429 Too Many Requests"},
        {"code": -32000, "message": "HTTP 429"},
        {"code": -32000, "message": "unexpected status 429"},
        {"code": -32000, "message": "rate_limit_exceeded"},
        {"code": -32000, "message": "Rate limit exceeded"},
        {"code": -32000, "message": "Rate limit exceeded."},
        {"code": -32000, "message": "Rate limit exceeded. Try again later."},
        {"code": -32000, "message": "Rate limit exceeded, please try again later."},
        {"code": -32000, "message": "rate_limited"},
        {"code": -32000, "message": "Rate limit reached"},
        {"code": -32603, "message": "failed to consume rate limit reset: rate_limited"},
        {"code": -32000, "codexErrorInfo": "rateLimitExceeded"},
        {"data": {"codexErrorInfo": "usageLimitExceeded"}},
        {"codexErrorInfo": {"rateLimitExceeded": {}}},
        {"data": {"codexErrorInfo": {"usageLimitExceeded": {}}}},
        {"data": {"codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 429}}}},
    ],
)
def test_codex_fresh_429_then_already_redeemed_keeps_rate_limit_and_cooldown(
    tmp_path: Path, error: dict[str, Any]
) -> None:
    now = [NOW]
    offered = [codex_credit("cx_cred_1", NOW + 1e6)]
    with codex_daemon(tmp_path, now, offered, error, "alreadyRedeemed") as (
        engine,
        daemon,
    ):
        engine.tick()
        mark_limited(engine, "cx-1", "codex")

        refused = post_consume(daemon, "cx-1", "cx_cred_1")
        assert refused == (429, {"error": "rate_limited", "retryable": True})

        now[0] += 5.0
        code, res = post_consume(daemon, "cx-1", "cx_cred_1")
        assert (code, res["outcome"]) == (200, "already_redeemed")

        calls = codex_state(tmp_path)["consume_calls"]
        assert len(calls) == 2
        assert calls[0]["idempotencyKey"] != calls[1]["idempotencyKey"]
        assert_still_limited(daemon, "cx-1")


@pytest.mark.parametrize(
    ("grants", "named"),
    [(["stale"], None), (["stale", "live"], "stale"), (["live", "stale"], "stale")],
)
@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        ("already_used", "already_redeemed"),
        ("ineligible", "no_credit"),
        ("reset", "reset"),
    ],
)
def test_used_or_unusable_grant_preserves_other_grants_on_failed_read(
    tmp_path: Path, grants: list[str], named: str | None, result: str, outcome: str
) -> None:
    claims: list[str] = []

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return (503, "") if claims else (200, claude_balance(grants))
        claims.append(json.loads(body)["grant_id"])
        return 200, json.dumps({"result": result})

    with claude_daemon(tmp_path, [NOW], sender) as (engine, daemon):
        engine.tick()
        code, res = post_consume(daemon, "cl-1", named)
        assert (code, res["outcome"]) == (200, outcome)
        balance = account_usage(daemon, "cl-1")["reset_credits"]
        assert balance == res["reset_credits"]
        if grants == ["stale"]:
            assert balance is None
        else:
            assert balance["available_count"] == 1
            assert balance["next_credit_id"] == "live"
            assert [o["credit_id"] for o in balance["options"]] == ["live"]
        failed = post_consume(daemon, "cl-1")
        assert failed == (502, {"error": "upstream_error", "retryable": True})
        assert claims == ["stale"]


def test_claude_overlapping_clicks_do_not_spend_second_credit(tmp_path: Path) -> None:
    now = [NOW]
    live = ["grant_1", "grant_2"]
    posts: list[str] = []
    entered, release = threading.Event(), threading.Event()

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(live)
        posts.append(json.loads(body)["grant_id"])
        live.remove(posts[-1])
        entered.set()
        assert release.wait(5)
        raise OSError("lost reply")

    unconfirmed = (502, {"error": "unconfirmed"})
    with (
        claude_daemon(tmp_path, now, sender) as (engine, daemon),
        ThreadPoolExecutor(1) as pool,
    ):
        engine.tick()
        mark_limited(engine, "cl-1", "claude")
        try:
            first = pool.submit(post_consume, daemon, "cl-1")
            assert entered.wait(5)
            overlap = post_consume(daemon, "cl-1")
        finally:
            release.set()
        assert overlap == (409, {"error": "busy", "retryable": True})
        assert first.result(5) == unconfirmed

        now[0] += 5.0
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        balance = account_usage(daemon, "cl-1")["reset_credits"]
        assert balance["next_credit_id"] == "grant_2"
        assert_still_limited(daemon, "cl-1")
        assert post_consume(daemon, "cl-1") == unconfirmed
        assert posts == ["grant_1"]


def test_claude_open_request_blocks_also_when_its_grant_is_gone(
    tmp_path: Path,
) -> None:
    now = [NOW]
    claims = []
    live = ["new", "old"]

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(live)
        claims.append(json.loads(body))
        raise OSError("lost reply")

    svc = ClaudeResetCreditsService(sender, lambda: now[0], ResetClaims(str(tmp_path)))
    account = ClaudeCredits("a")

    def claim(grant: str | None) -> ConsumeResult:
        login = account.bind("token", now[0] + 3600, "org", "user")
        assert svc.read_credits(login, now[0])
        return svc.claim(login, grant)

    assert claim("old").error == "unconfirmed"
    live.remove("old")
    for grant in ("old", "new", None):
        now[0] += 7 * 86400.0
        assert claim(grant).error == "unconfirmed"
    assert len(claims) == 1


def test_implicit_retry_overlap_starts_before_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    posts = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["second"] if posts else ["first"])
        posts.append(json.loads(body))
        raise OSError("lost reply")

    started, release = threading.Event(), threading.Event()
    credentials = ClaudeAdapter.read_credit_credentials

    def delayed_read(adapter: ClaudeAdapter) -> ClaudeCreditLogin:
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return credentials(adapter)

    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        assert post_consume(daemon, "cl-1")[0] == 502
        monkeypatch.setattr(ClaudeAdapter, "read_credit_credentials", delayed_read)
        codes = []
        first = threading.Thread(
            target=lambda: codes.append(post_consume(daemon, "cl-1")[0])
        )
        first.start()
        assert started.wait(5)
        codes.append(post_consume(daemon, "cl-1")[0])
        release.set()
        first.join(5)
        assert len(posts) == 1
        assert sorted(codes) == [409, 502]


@pytest.mark.parametrize("first", ["read", "claim"])
def test_service_rejects_claim_while_worker_is_busy(tmp_path: Path, first: str) -> None:
    entered, release = threading.Event(), threading.Event()
    posts = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        if body is None:
            return 200, claude_balance(["weekly"])
        posts.append(json.loads(body)["request_id"])
        return 200, '{"result":"reset"}'

    svc = ClaudeResetCreditsService(send, lambda: NOW, ResetClaims(str(tmp_path)))
    account = ClaudeCredits("cl-1")
    login = account.bind("token", NOW + 3600, "org", "user")
    with ThreadPoolExecutor(1) as pool:
        pending = (
            pool.submit(svc.read_credits, login, NOW)
            if first == "read"
            else pool.submit(svc.claim, login, "weekly")
        )
        try:
            assert entered.wait(5)
            overlap = svc.claim(login, "weekly")
            if first == "read":
                account.clear()
        finally:
            release.set()
        result = pending.result()
        if first == "read":
            assert result is False and not posts
        else:
            assert isinstance(result, ConsumeResult) and result.ok
            assert len(posts) == 1
        assert overlap.error == "busy" and overlap.retryable
