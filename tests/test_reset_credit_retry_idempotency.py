"""Claude reset clicks after unclear, refused and failed replies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    assert_still_limited,
    claude_balance,
    claude_daemon,
    mark_limited,
    post_consume,
)


@pytest.mark.parametrize("reply", [(200, '{"result":"unavailable"}'), (500, "")])
def test_claude_click_after_unclear_reply_sends_nothing_when_no_grant_is_left(
    tmp_path: Path, reply: tuple[int, str]
) -> None:
    now = [NOW]
    live = ["only"]
    posts: list[str] = []

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(live)
        posts.append(body)
        live.clear()
        return reply

    with claude_daemon(tmp_path, now, sender) as (engine, daemon):
        engine.tick()
        assert post_consume(daemon, "cl-1") == (502, {"error": "unconfirmed"})

        now[0] += 5.0
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        balance = account_usage(daemon, "cl-1")["reset_credits"]
        assert (balance["available_count"], balance["next_credit_id"]) == (0, None)

        now[0] += 5.0
        assert post_consume(daemon, "cl-1") == (502, {"error": "unconfirmed"})
        assert len(posts) == 1


def test_claude_non_retry_already_redeemed_keeps_active_rate_limit(
    tmp_path: Path,
) -> None:
    live = ["stale"]

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(live)
        live.clear()
        return 200, '{"result":"already_used"}'

    with claude_daemon(tmp_path, [NOW], sender) as (engine, daemon):
        engine.tick()
        mark_limited(engine, "cl-1", "claude")
        code, res = post_consume(daemon, "cl-1")
        assert (code, res["outcome"]) == (200, "already_redeemed")
        assert res["refreshed"] is False
        assert_still_limited(daemon, "cl-1")


def test_claude_sends_again_only_after_a_clear_failure(tmp_path: Path) -> None:
    now = [NOW]
    live = ["grant_1", "grant_2"]
    posts: list[dict[str, Any]] = []

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(live)
        posts.append(json.loads(body))
        if len(posts) == 1:
            return 429, '{"error":"rate_limit"}'
        live.remove(posts[-1]["grant_id"])
        raise OSError("lost reply")

    with claude_daemon(tmp_path, now, sender) as (engine, daemon):
        engine.tick()
        refused = post_consume(daemon, "cl-1", "grant_2")
        assert refused == (429, {"error": "rate_limited", "retryable": True})
        for credit in ("grant_2", "grant_2", None):
            now[0] += 5.0
            assert post_consume(daemon, "cl-1", credit) == (
                502,
                {"error": "unconfirmed"},
            )
        assert [post["grant_id"] for post in posts] == ["grant_2"] * 2
        assert len({post["request_id"] for post in posts}) == 2
