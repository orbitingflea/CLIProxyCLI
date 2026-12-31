"""Regression tests for multi-grant Claude reset-credit parsing and expiry pruning."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from _reset_credit_helpers import NOW, iso

from cliproxycli.providers.claude_credits import (
    ClaudeCredits,
    ClaudeResetCreditsService,
)
from cliproxycli.reset_claims import ResetClaims
from cliproxycli.reset_credits import (
    ResetCreditsSummary,
    parse_claude_reset_credits,
    prune_expired_reset_credits,
)


def _grant(
    gid: str,
    *,
    resets_left: int = 1,
    ends_at: float | None,
) -> dict[str, object]:
    return {
        "id": gid,
        "type": "weekly",
        "resets_left": resets_left,
        "ends_at": None if ends_at is None else iso(ends_at),
        "paused": False,
        "usable_now": True,
    }


def _option_tuples(
    summary: ResetCreditsSummary,
) -> list[tuple[str, int, float | None]]:
    return [(o.credit_id, o.available_count, o.expires_at) for o in summary.options]


@pytest.mark.parametrize("preferred", [None, "expired", "empty", "unknown"])
def test_claude_uses_earliest_live_grant_without_usable_default(
    preferred: str | None,
) -> None:
    payload: dict[str, object] = {
        "eligible": True,
        "grants": [
            _grant("forever", ends_at=None),
            _grant("expired", ends_at=NOW),
            _grant("empty", resets_left=0, ends_at=NOW + 10),
            _grant("next", resets_left=2, ends_at=NOW + 20),
        ],
    }
    if preferred is not None:
        payload["next_grant_id"] = preferred
    summary = parse_claude_reset_credits(payload, NOW)
    assert summary is not None
    assert summary.available_count == 3
    assert summary.next_credit_id == "next"
    assert summary.next_expires_at == NOW + 20
    assert _option_tuples(summary) == [("next", 2, NOW + 20), ("forever", 1, None)]


@pytest.mark.parametrize(
    ("grants", "left"),
    [
        ([("early", 1, NOW + 600), ("late", 2, NOW + 7200)], ("late", 2, NOW + 7200)),
        ([("late", 1, NOW + 7200), ("early", 2, NOW + 600)], ("late", 1, NOW + 7200)),
        ([("early", 1, NOW + 600), ("forever", 2, None)], ("forever", 2, None)),
    ],
)
def test_same_kind_claude_grants_keep_their_ids_when_one_expires(
    grants: list[tuple[str, int, float | None]], left: tuple[str, int, float | None]
) -> None:
    preferred, _, preferred_end = grants[0]
    summary = parse_claude_reset_credits(
        {
            "eligible": True,
            "next_grant_id": preferred,
            "grants": [
                _grant(grant_id, resets_left=count, ends_at=end)
                for grant_id, count, end in grants
            ],
        },
        NOW,
    )
    assert summary is not None
    assert summary.available_count == 3
    assert summary.next_credit_id == preferred
    assert summary.next_expires_at == preferred_end
    by_expiry = sorted(grants, key=lambda grant: grant[2] or math.inf)
    assert _option_tuples(summary) == by_expiry

    pruned = prune_expired_reset_credits(summary, NOW + 601)
    assert pruned is not None
    assert _option_tuples(pruned) == [left]
    assert (pruned.next_credit_id, pruned.available_count) == left[:2]
    assert pruned.next_expires_at == left[2]
    rest = [left] if left[2] is None else []
    emptied = prune_expired_reset_credits(summary, NOW + 7201)
    assert emptied is not None and _option_tuples(emptied) == rest


def test_same_kind_claude_grants_with_none_expiry_and_service_refresh(
    tmp_path: Path,
) -> None:
    t_early = NOW + 600.0
    now = [NOW]
    reads = [0]

    def fake_send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        del acct, url, token, body, begin_by
        reads[0] += 1
        grants = (
            [
                _grant("g_no_exp", resets_left=1, ends_at=None),
                _grant("g_early", resets_left=2, ends_at=t_early),
            ]
            if reads[0] == 1
            else [_grant("g_no_exp", resets_left=1, ends_at=None)]
        )
        return 200, json.dumps(
            {
                "five_hour": {"utilization": 80.0},
                "cedar_ember": {
                    "eligible": True,
                    "next_grant_id": "g_no_exp",
                    "grants": grants,
                },
            }
        )

    svc = ClaudeResetCreditsService(
        fake_send, lambda: now[0], ResetClaims(str(tmp_path))
    )
    account = ClaudeCredits("cl-1")
    login = account.bind("tok", NOW + 7200, "org-1", "user-1")
    assert svc.read_credits(login, NOW)
    s1 = login.account.cached(now[0])
    assert s1 is not None
    assert s1.available_count == 3
    assert _option_tuples(s1) == [
        ("g_early", 2, t_early),
        ("g_no_exp", 1, None),
    ]

    # Advance past g_early's expiry (still well within 6h read_interval_s).
    now[0] = t_early + 5.0
    cached = login.account.cached(now[0])
    assert cached is not None
    assert cached.available_count == 1
    assert cached.next_credit_id == "g_no_exp"
    assert cached.next_expires_at is None
    assert _option_tuples(cached) == [("g_no_exp", 1, None)]

    # Service detects the expired second grant and refreshes early.
    assert svc.read_credits(login, now[0])
    s2 = login.account.cached(now[0])
    assert reads[0] == 2
    assert s2 is not None
    assert s2.available_count == 1
    assert _option_tuples(s2) == [("g_no_exp", 1, None)]


@pytest.mark.parametrize(
    "change",
    [
        {"ends_at": iso(NOW)},
        {"paused": True},
        {"resets_left": 0},
        {"usable_now": False},
        {"id": "other"},
    ],
)
@pytest.mark.parametrize("others", [0, 1])
def test_named_grant_that_the_balance_does_not_offer_is_not_sent(
    tmp_path: Path, change: dict[str, object], others: int
) -> None:
    live = [_grant("live", ends_at=None)] * others
    offered = [{**_grant("named", ends_at=NOW + 10), **change}, *live]
    if "id" in change:
        offered = live
    posts: list[str] = []

    def sender(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            balance = {"eligible": True, "grants": offered}
            return 200, json.dumps({"five_hour": {}, "cedar_ember": balance})
        posts.append(json.loads(body)["grant_id"])
        return 200, '{"result":"reset"}'

    service = ClaudeResetCreditsService(sender, lambda: NOW, ResetClaims(str(tmp_path)))
    account = ClaudeCredits("a")
    login = account.bind("token", NOW + 3600, "org", "user")
    result = service.claim(login, "named")
    assert (result.ok, result.outcome, posts) == (True, "no_credit", [])
    left = account.cached(NOW)
    assert left is not None and left.available_count == others
    offered = [_grant("live", ends_at=None)]
    assert service.claim(login, "live").outcome == "reset"
    assert posts == ["live"]
