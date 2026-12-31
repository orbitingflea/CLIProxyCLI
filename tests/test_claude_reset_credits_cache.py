"""Cached Claude reset balances after failed reads, expiry and login changes."""

from __future__ import annotations

import json
from pathlib import Path

from _reset_credit_helpers import (
    NOW,
    account_usage,
    assert_claude_grant,
    claude_balance,
    claude_config,
    claude_daemon,
    claude_home,
    post_consume,
    seed_claude_home,
    write_claude_creds,
)

from cliproxycli.config import parse_config


def test_claude_balance_and_pending_claim_follow_account_home_on_reload(
    tmp_path: Path,
) -> None:
    claims: list[tuple[str, str, str]] = []
    balances = {"fake-cl-at": "grant_old", "fake-replacement": "grant_new"}

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance([balances[token]])
        claim = json.loads(body)
        claims.append((token, claim["grant_id"], claim["request_id"]))
        if token == "fake-cl-at":
            balances[token] = "grant_next"
            raise OSError("lost reply")
        balances[token] = "grant_after_reset"
        return 200, '{"result":"reset"}'

    cfg = claude_config(tmp_path)
    with claude_daemon(tmp_path, [NOW], sender) as (engine, daemon):
        engine.tick()
        assert_claude_grant(daemon, "grant_old")
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        engine.refresh_account("cl-1")
        engine.reload(parse_config({**cfg, "poll_interval_s": 120.0}))
        assert_claude_grant(daemon, "grant_next")
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        assert len(claims) == 1
        old_token, old_grant, old_request = claims[0]
        assert (old_token, old_grant) == ("fake-cl-at", "grant_old")
        assert old_request

        engine.refresh_account("cl-1")
        replacement = tmp_path / "replacement"
        seed_claude_home(replacement, access_token="fake-replacement")
        account = {**cfg["accounts"][0], "home": str(replacement)}
        engine.reload(parse_config({**cfg, "accounts": [account]}))
        assert account_usage(daemon, "cl-1")["reset_credits"] is None
        engine.tick()
        assert_claude_grant(daemon, "grant_new")
        assert engine.consume_reset_credit("cl-1").outcome == "reset"
        assert_claude_grant(daemon, "grant_after_reset")
        assert len(claims) == 2
        new_token, new_grant, new_request = claims[1]
        assert (new_token, new_grant) == ("fake-replacement", "grant_new")
        assert new_request and new_request != old_request


def test_transient_upstream_oserror_and_retry_window_preserve_cached_credits(
    tmp_path: Path,
) -> None:
    now = [NOW]
    mode = "ok"
    calls: list[str | None] = []

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        calls.append(body)
        if mode == "oserror":
            raise OSError("network timeout")
        return (200, claude_balance(["g"])) if mode == "ok" else (500, "temporary")

    with claude_daemon(tmp_path, now, sender) as (engine, daemon):
        engine.tick()
        assert_claude_grant(daemon, "g")

        # 1. Transient HTTP 500 on forced refresh keeps cached credits
        mode = "http_500"
        now[0] += 10.0
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        assert_claude_grant(daemon, "g")

        # 2. Unforced refresh during retry window also preserves cached credits
        now[0] += 60.0
        before_retry_window = len(calls)
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=False)
        assert len(calls) == before_retry_window
        assert_claude_grant(daemon, "g")

        # 3. Transient OSError after retry window preserves cached credits
        mode = "oserror"
        now[0] += 1900.0
        engine.tick()
        assert_claude_grant(daemon, "g")

        # 4. A consume while the upstream does not answer keeps the balance.
        code, res = post_consume(daemon, "cl-1")
        assert (code, res["error"]) == (502, "upstream_error")
        assert_claude_grant(daemon, "g")


def test_expired_or_missing_token_preserves_cached_credits_until_authoritative_read(
    tmp_path: Path,
) -> None:
    replies = {"ok": claude_balance(["g"]), "ineligible": '{"five_hour": {}}'}
    mode = "ok"

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        return 200, replies[mode]

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], sender) as (engine, daemon):

        def refresh(*, force: bool = True) -> None:
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=force)

        engine.tick()
        assert_claude_grant(daemon, "g")

        mode = "ineligible"
        write_claude_creds(home, expires_at_s=NOW - 10.0)
        refresh(force=False)
        assert_claude_grant(daemon, "g")
        (home / ".credentials.json").unlink()
        refresh()
        assert_claude_grant(daemon, "g")

        write_claude_creds(home)
        refresh()
        assert account_usage(daemon, "cl-1")["reset_credits"] is None

        mode = "ok"
        refresh()
        assert_claude_grant(daemon, "g")
        disabled = {**claude_config(tmp_path), "claude_reset_credits": {}}
        engine.reload(parse_config(disabled))
        assert account_usage(daemon, "cl-1")["reset_credits"] is None


def test_preserved_cached_credits_still_prune_after_grant_expiry(
    tmp_path: Path,
) -> None:
    now = [NOW]
    failing = False
    failed_reads = 0

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        nonlocal failed_reads
        if failing:
            failed_reads += 1
            return 503, "unavailable"
        return 200, claude_balance(["g"], ends_at="2025-06-15T16:23:20Z")

    with claude_daemon(tmp_path, now, sender) as (engine, daemon):
        engine.tick()
        assert_claude_grant(daemon, "g")
        balance = account_usage(daemon, "cl-1")["reset_credits"]
        assert balance["next_expires_at"] == NOW + 4600.0

        failing = True
        now[0] = NOW + 4610.0
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        assert failed_reads == 1
        balance = account_usage(daemon, "cl-1")["reset_credits"]
        assert (balance["available_count"], balance["next_credit_id"]) == (0, None)
        code, res = post_consume(daemon, "cl-1")
        assert (code, res["error"]) == (502, "upstream_error")
