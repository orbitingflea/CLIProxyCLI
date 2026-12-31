"""Codex reset-credit balances after expiry and after replies without a reset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    assert_still_limited,
    codex_credit,
    codex_daemon,
    codex_state,
    mark_limited,
    post_consume,
)

FIRST = codex_credit("cx_cred_1", NOW + 1e6)
SECOND = codex_credit("cx_cred_2", NOW + 2e6)


def test_codex_usage_prunes_all_expired_credits_between_polls(tmp_path: Path) -> None:
    now = [NOW]
    offered = [
        codex_credit(credit_id, NOW + offset)
        for credit_id, offset in (("last", 90), ("first", 30), ("middle", 60))
    ]
    with codex_daemon(tmp_path, now, offered) as (engine, daemon):
        engine.tick()
        for offset, count, credit_id, expiry in (
            (0, 3, "first", NOW + 30),
            (60, 1, "last", NOW + 90),
            (90, 0, None, None),
        ):
            now[0] = NOW + offset
            assert account_usage(daemon, "cx-1")["reset_credits"] == {
                "available_count": count,
                "next_credit_id": credit_id,
                "next_expires_at": expiry,
                "options": [],
            }


@pytest.mark.parametrize(
    ("mode", "outcome", "offered"),
    [
        ("noCredit", "no_credit", []),
        ("alreadyRedeemed", "already_redeemed", [SECOND]),
    ],
)
def test_codex_consume_refreshes_stale_credits_and_preserves_limits(
    tmp_path: Path, mode: str, outcome: str, offered: list[dict[str, Any]]
) -> None:
    after = {"credits": offered}
    with codex_daemon(tmp_path, [NOW], [SECOND, FIRST], mode, after_consume=after) as (
        engine,
        daemon,
    ):
        engine.tick()
        before = account_usage(daemon, "cx-1")["reset_credits"]
        assert before["available_count"] == 2
        assert before["next_credit_id"] == "cx_cred_1"

        mark_limited(engine, "cx-1", "codex")
        code, res = post_consume(daemon, "cx-1", "cx_cred_1")
        assert (code, res["outcome"], res["refreshed"]) == (200, outcome, True)
        balance = res["reset_credits"]
        assert balance["available_count"] == len(offered)
        assert balance["next_credit_id"] == (offered[0]["id"] if offered else None)
        assert account_usage(daemon, "cx-1")["reset_credits"] == balance
        assert_still_limited(daemon, "cx-1")


@pytest.mark.parametrize(
    ("mode", "outcome"),
    [("noCredit", "no_credit"), ("alreadyRedeemed", "already_redeemed")],
)
def test_codex_consume_clears_stale_credits_when_refresh_fails(
    tmp_path: Path, mode: str, outcome: str
) -> None:
    after = {"read_fail": True}
    with codex_daemon(tmp_path, [NOW], [FIRST], mode, after_consume=after) as (
        engine,
        daemon,
    ):
        engine.tick()
        code, res = post_consume(daemon, "cx-1", "cx_cred_1")
        assert (code, res["outcome"], res["refreshed"]) == (200, outcome, False)
        assert res["reset_credits"] is None
        assert account_usage(daemon, "cx-1")["reset_credits"] is None


def test_codex_nothing_to_reset_reads_the_balance_only_before_it_sends(
    tmp_path: Path,
) -> None:
    with codex_daemon(tmp_path, [NOW], [FIRST], "nothingToReset") as (engine, daemon):
        engine.tick()
        assert codex_state(tmp_path)["reads"] == 1
        code, res = post_consume(daemon, "cx-1", "cx_cred_1")
        assert (code, res["outcome"]) == (200, "nothing_to_reset")
        assert res["refreshed"] is False
        assert res["reset_credits"]["available_count"] == 1
        assert res["reset_credits"]["next_credit_id"] == "cx_cred_1"
        assert codex_state(tmp_path)["reads"] == 2
