from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from cliproxycli import model as m
from cliproxycli import policy
from cliproxycli.daemon.events import build_selection_attempt

NOW = 1_750_000_000.0


def test_account_capacity_precedes_quota_in_log_but_not_in_retry() -> None:
    req = m.AcquireRequest("claude", "short", "runner")
    specs = [m.AccountSpec(a, "claude", max_concurrent_leases=1) for a in "ab"]
    snaps = {
        a: m.UsageSnapshot(
            a, "claude", "healthy", NOW, m.QuotaWindows(m.WindowUsage(1.0, NOW + delay))
        )
        for a, delay in (("a", 45), ("b", 60))
    }
    pool = m.PoolSnapshot(NOW, specs, snaps, active_leases_by_account={"a": 1})
    result = policy.select_account(req, pool)
    assert result.no_account_reason == "all_exhausted"
    assert result.retry_after_s == 45
    entries = build_selection_attempt(req, pool, result)["candidates"]
    assert [c["status"] for c in entries] == ["concurrency_limited", "exhausted"]


@pytest.mark.parametrize(
    "provider,model",
    [
        ("claude", "sonnet"),
        ("agy", None),
        ("agy", "other"),
        ("codex", None),
        ("codex", "other"),
    ],
)
@pytest.mark.parametrize("weekly", [False, True])
@pytest.mark.parametrize("delay", [90, None])
def test_retry_waits_for_every_exhausted_window(
    provider: m.Provider,
    model: str | None,
    weekly: bool,
    delay: int | None,
) -> None:
    def quota(usage: float, reset: float | None) -> m.QuotaWindows:
        w = m.WindowUsage(usage, reset)
        return m.QuotaWindows(seven_day=w) if weekly else m.QuotaWindows(five_hour=w)

    early = quota(1.0, NOW + 10)
    later = quota(0.90, NOW + delay if delay else None)
    families = {"sonnet": later}
    if provider != "claude":
        families["other-family"] = early
    snap = m.UsageSnapshot(
        "a",
        provider,
        "healthy",
        NOW,
        early if provider == "claude" else m.QuotaWindows(),
        families,
    )
    spec = m.AccountSpec(
        "a",
        provider,
        floor_5h=m.RemainingFloor.from_cutoff(0.92),
        floor_7d=m.RemainingFloor.from_cutoff(0.92),
        leave_when_used_up=True,
    )
    pool = m.PoolSnapshot(NOW, [spec], {"a": snap})
    req = m.AcquireRequest(provider, "call", "runner", model=model)
    result = policy.select_account(req, pool)
    assert result.no_account_reason == "all_exhausted"
    assert result.retry_after_s == delay


def test_disabled_weekly_quota_is_absent_from_claude_event() -> None:
    req = m.AcquireRequest("claude", "call", "runner", model="sonnet")
    spec = m.AccountSpec("a", "claude", has_seven_day=False)
    full = m.QuotaWindows(seven_day=m.WindowUsage(1.0, NOW + 90))
    snap = m.UsageSnapshot("a", "claude", "healthy", NOW, full, {"sonnet": full})
    pool = m.PoolSnapshot(NOW, [spec], {"a": snap})
    result = policy.select_account(req, pool)
    entry = build_selection_attempt(req, pool, result)["candidates"][0]
    assert entry["status"] == "eligible"
    assert not any(k.startswith(("h7", "tau7")) for k in entry)


def test_client_limit_does_not_hide_individual_account_statuses() -> None:
    req = m.AcquireRequest(
        "claude", "short", "runner", exclude_account_ids=frozenset({"b"})
    )
    specs = [
        m.AccountSpec("a", "claude", disabled=True),
        m.AccountSpec("b", "claude"),
        m.AccountSpec("c", "claude", allowed_clients=frozenset({"other"})),
        m.AccountSpec("d", "claude"),
    ]
    client = m.ClientSpec("runner", max_concurrent_leases=1)
    pool = m.PoolSnapshot(
        NOW,
        specs,
        {},
        active_leases_by_client={"runner": 1},
        clients={"runner": client},
    )
    result = policy.select_account(req, pool)
    assert result.no_account_reason == "concurrency_limited"
    entries = build_selection_attempt(req, pool, result, issue_failed_ids={"b"})[
        "candidates"
    ]
    assert [c["status"] for c in entries] == [
        "disabled",
        "issue_failed",
        "out_of_scope",
        "unread",
    ]


@pytest.mark.parametrize("weight", [1e200, 1.7e308])
def test_call_weight_cancels_extreme_urgency(weight: float) -> None:
    specs = [
        m.AccountSpec(a, "claude", weight_5h=w, weight_7d=weight)
        for a, w in (("a", 1.0), ("b", weight))
    ]
    quota = m.QuotaWindows(seven_day=m.WindowUsage(0.2, NOW + 36000))
    snaps = {a: m.UsageSnapshot(a, "claude", "healthy", NOW, quota) for a in "ab"}
    pool = m.PoolSnapshot(NOW, specs, snaps)
    req = m.AcquireRequest("claude", "call", "runner")
    params = m.PolicyParams(alpha_call=0.5)
    rng = random.Random(443)
    draws = Counter(
        policy.select_account(req, pool, params=params, rng=rng).account_id
        for _ in range(1000)
    )
    assert 450 < draws["a"] < 550


def test_weekly_only_extreme_weights_keep_ratios_and_log_finite_numbers() -> None:
    specs = [
        m.AccountSpec(a, "agy", has_five_hour=False, weight_7d=w)
        for a, w in (("a", 1.7e308), ("b", 8.5e307))
    ]
    pool = m.PoolSnapshot(NOW, specs, {})
    req = m.AcquireRequest("agy", "call", "runner")
    rng = random.Random(443)
    draws = Counter(
        policy.select_account(req, pool, rng=rng).account_id for _ in range(2000)
    )
    assert 1250 < draws["a"] < 1410
    json.dumps(
        build_selection_attempt(req, pool, policy.select_account(req, pool)),
        allow_nan=False,
    )


@pytest.mark.parametrize("lane", m.LANES)
def test_urgency_ratio_can_exceed_float_range(lane: m.Lane) -> None:
    req = m.AcquireRequest("claude", lane, "runner")
    quota = m.QuotaWindows(seven_day=m.WindowUsage(0.1, NOW + 3600))
    snaps = {a: m.UsageSnapshot(a, "claude", "healthy", NOW, quota) for a in "ab"}
    specs = [
        m.AccountSpec("a", "claude", weight_5h=0.1, weight_7d=2e307),
        m.AccountSpec("b", "claude", weight_5h=0.1, weight_7d=1e308),
    ]
    pool = m.PoolSnapshot(NOW, specs, snaps)
    assert policy.select_account(req, pool, rng=random.Random(1)).account_id == "b"
