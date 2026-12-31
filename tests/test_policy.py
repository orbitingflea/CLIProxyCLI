"""Unit tests for the pure-function R6 dual-window scheduling policy."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import replace

import pytest

from cliproxycli import model as m
from cliproxycli import policy as p

NOW = 1_750_000_000.0
HOUR = 3600.0


def _snap(
    aid: str,
    u5: float | None = 0.1,
    u7: float | None = 0.1,
    *,
    r5: float | None = NOW + 4 * HOUR,
    r7: float | None = NOW + 72 * HOUR,
) -> m.UsageSnapshot:
    w5 = None if u5 is None else m.WindowUsage(u5, r5)
    w7 = None if u7 is None else m.WindowUsage(u7, r7)
    return m.UsageSnapshot(aid, "claude", "healthy", NOW - 10.0, m.QuotaWindows(w5, w7))


def _agy_snap(
    aid: str,
    h5: float,
    h7: float,
    *,
    tau7_h: float = 72.0,
) -> m.UsageSnapshot:
    u5 = max(0.0, (1.0 - h5) * m.DEFAULT_CUTOFF_5H)
    u7 = max(0.0, (1.0 - h7) * m.DEFAULT_CUTOFF_7D)
    return m.UsageSnapshot(
        aid,
        "agy",
        "healthy",
        NOW - 10.0,
        families={
            "gemini": m.QuotaWindows(
                m.WindowUsage(u5, NOW + 4 * HOUR),
                m.WindowUsage(u7, NOW + tau7_h * HOUR),
            )
        },
    )


def _pick(
    pool: m.PoolSnapshot,
    lane: m.Lane = "long",
    *,
    provider: m.Provider = "claude",
    rng: random.Random | None = None,
) -> m.SelectionResult:
    return p.select_account(m.AcquireRequest(provider, lane, "c1"), pool, rng=rng)


def test_multi_provider_selection_and_active_load_and_counts() -> None:
    specs = [
        m.AccountSpec("cl-1", "claude", floor_5h=m.RemainingFloor.from_cutoff(0.90)),
        m.AccountSpec("cx-1", "codex", floor_5h=m.RemainingFloor.from_cutoff(0.95)),
        m.AccountSpec("ag-1", "agy", floor_5h=m.RemainingFloor.from_cutoff(0.95)),
    ]
    snaps = {
        "cl-1": _snap("cl-1", u5=0.99, r5=NOW - 5.0),
        "cx-1": replace(_snap("cx-1", u5=0.20, u7=None), provider="codex"),
        "ag-1": replace(_snap("ag-1", u5=0.30, u7=None), provider="agy"),
    }
    pool = m.PoolSnapshot(NOW, specs, snaps)
    for prov, expected in (("claude", "cl-1"), ("codex", "cx-1"), ("agy", "ag-1")):
        res = _pick(pool, provider=prov)
        assert res.account_id == expected and res.reason == "selected"

    leases = [
        m.Lease("c1", "l1", "claude", "cl-1", "long", 1, NOW - 10, NOW + 60),
        m.Lease("c1", "l2", "claude", "cl-1", "short", 1, NOW - 10, NOW + 60),
        m.Lease("c2", "l3", "claude", "cl-1", "call", 1, NOW - 10, NOW + 60),
        m.Lease("c1", "l4", "claude", "cl-1", "long", 1, NOW - 50, NOW - 1),
        m.Lease("c2", "l5", "codex", "cx-1", "long", 1, NOW - 10, NOW + 60),
    ]
    assert p.lease_usage(leases, NOW) == (
        {"cl-1": 1.5, "cx-1": 1.0},
        {"cl-1": 3, "cx-1": 1},
        {"c1": 2, "c2": 2},
    )
    assert p.lease_usage(leases, NOW, exclude_lease=("c1", "l1")) == (
        {"cl-1": 0.5, "cx-1": 1.0},
        {"cl-1": 2, "cx-1": 1},
        {"c1": 1, "c2": 2},
    )


def test_agy_family_isolation_and_claude_model_scoped_quota() -> None:
    specs_agy = [m.AccountSpec("g1", "agy"), m.AccountSpec("g2", "agy")]
    snaps_agy = {
        "g1": m.UsageSnapshot(
            "g1",
            "agy",
            "healthy",
            NOW - 5.0,
            families={
                "gemini": m.QuotaWindows(m.WindowUsage(0.10, NOW + 3 * HOUR)),
                "3p": m.QuotaWindows(m.WindowUsage(1.0, NOW + 2 * HOUR)),
            },
        ),
        "g2": m.UsageSnapshot(
            "g2",
            "agy",
            "healthy",
            NOW - 5.0,
            families={
                "gemini": m.QuotaWindows(m.WindowUsage(1.0, NOW + 3 * HOUR)),
                "3p": m.QuotaWindows(m.WindowUsage(0.15, NOW + 2 * HOUR)),
            },
        ),
    }
    pool_agy = m.PoolSnapshot(NOW, specs_agy, snaps_agy)
    assert (
        p.select_account(
            m.AcquireRequest("agy", "long", "c1", model="gemini-2.5-pro"), pool_agy
        ).account_id
        == "g1"
    )
    assert (
        p.select_account(
            m.AcquireRequest("agy", "long", "c1", model="claude-sonnet-4-5"), pool_agy
        ).account_id
        == "g2"
    )
    no_model = _pick(pool_agy, provider="agy")
    assert no_model.account_id is None
    assert no_model.no_account_reason == "all_exhausted"
    assert no_model.retry_after_s == pytest.approx(2 * HOUR)

    spec_cl = m.AccountSpec("cl", "claude")
    both_full = m.UsageSnapshot(
        "cl",
        "claude",
        "healthy",
        NOW - 5.0,
        m.QuotaWindows(
            m.WindowUsage(0.10, NOW + 4 * HOUR),
            m.WindowUsage(1.0, NOW + 1 * HOUR),
        ),
        families={"sonnet": m.QuotaWindows(None, m.WindowUsage(0.99, NOW + 3 * HOUR))},
    )
    res_both = p.select_account(
        m.AcquireRequest("claude", "long", "c1", model="claude-sonnet-4-5"),
        m.PoolSnapshot(NOW, [spec_cl], {"cl": both_full}),
    )
    assert res_both.account_id is None
    assert res_both.retry_after_s == pytest.approx(3 * HOUR)

    sonnet_only_full = m.UsageSnapshot(
        "cl",
        "claude",
        "healthy",
        NOW - 5.0,
        m.QuotaWindows(
            m.WindowUsage(0.10, NOW + 4 * HOUR),
            m.WindowUsage(0.20, NOW + 72 * HOUR),
        ),
        families={"sonnet": m.QuotaWindows(None, m.WindowUsage(0.99, NOW + 5 * HOUR))},
    )
    pool_cl = m.PoolSnapshot(NOW, [spec_cl], {"cl": sonnet_only_full})
    assert (
        p.select_account(
            m.AcquireRequest("claude", "long", "c1", model="claude-sonnet-4-5"), pool_cl
        ).account_id
        is None
    )
    assert (
        p.select_account(
            m.AcquireRequest("claude", "long", "c1", model="claude-opus-4-1"), pool_cl
        ).account_id
        == "cl"
    )
    assert (
        p.select_account(m.AcquireRequest("claude", "long", "c1"), pool_cl).account_id
        == "cl"
    )


def test_cold_start_unread_priority_and_keep_current_and_reserves() -> None:
    specs = [m.AccountSpec("a1", "claude"), m.AccountSpec("a2", "claude")]
    pool_one = m.PoolSnapshot(NOW, specs, {"a1": _snap("a1", 0.50, 0.50)})
    rng = random.Random(7)
    for _ in range(15):
        res = _pick(pool_one, rng=rng)
        assert res.account_id == "a1" and res.reason == "selected"

    unread_pool = m.PoolSnapshot(NOW, specs, {})
    assert _pick(unread_pool, rng=rng).reason == "selected_unread"
    picks = Counter(_pick(unread_pool, rng=rng).account_id for _ in range(200))
    assert picks["a1"] > 60 and picks["a2"] > 60

    loaded = Counter(
        _pick(
            m.PoolSnapshot(NOW, specs, {}, active_load={"a1": 4.0}), rng=rng
        ).account_id
        for _ in range(200)
    )
    assert loaded["a2"] > loaded["a1"] * 3

    pool_res = m.PoolSnapshot(
        NOW, specs, {"a1": _snap("a1", 0.80, 0.80), "a2": _snap("a2", 0.10, 0.10)}
    )
    kept = p.select_account(
        m.AcquireRequest("claude", "long", "c1", current_account_id="a1"), pool_res
    )
    assert kept.account_id == "a1" and kept.reason == "keep_current"
    for _ in range(20):
        assert _pick(pool_res, "long", rng=rng).account_id == "a2"

    low_pool = m.PoolSnapshot(
        NOW, specs, {"a1": _snap("a1", 0.85), "a2": _snap("a2", 0.88)}
    )
    assert _pick(low_pool, "long", rng=rng).account_id in {"a1", "a2"}


def test_split_invariance_and_small_account_short_call_access() -> None:
    no_min = m.PolicyParams(min_weight5_ratio_long=0.0)
    pool_merged = m.PoolSnapshot(
        NOW,
        [
            m.AccountSpec("big", "agy", weight_5h=4.0, weight_7d=4.0),
            m.AccountSpec("alt", "agy", weight_5h=2.0, weight_7d=3.0),
        ],
        {
            "big": _agy_snap("big", 0.8, 0.6, tau7_h=48.0),
            "alt": _agy_snap("alt", 0.5, 0.9, tau7_h=24.0),
        },
        active_load={"big": 2.0, "alt": 0.5},
    )
    pool_split = m.PoolSnapshot(
        NOW,
        [
            *(
                m.AccountSpec(f"s{i}", "agy", weight_5h=1.0, weight_7d=1.0)
                for i in range(4)
            ),
            m.AccountSpec("alt", "agy", weight_5h=2.0, weight_7d=3.0),
        ],
        {
            **{f"s{i}": _agy_snap(f"s{i}", 0.8, 0.6, tau7_h=48.0) for i in range(4)},
            "alt": _agy_snap("alt", 0.5, 0.9, tau7_h=24.0),
        },
        active_load={**{f"s{i}": 0.5 for i in range(4)}, "alt": 0.5},
    )
    for lane in ("long", "short", "call"):
        req = m.AcquireRequest("agy", lane, "host", model="gemini-2.5-pro")
        log_m = p._log_scores(
            list(p.select_account(req, pool_merged).candidates),
            lane,
            pool_merged,
            no_min,
        )
        log_s = p._log_scores(
            list(p.select_account(req, pool_split).candidates), lane, pool_split, no_min
        )
        sc_m = [math.exp2(score) for score in log_m]
        sc_s = [math.exp2(score) for score in log_s]
        assert sc_s[:4] == pytest.approx([sc_m[0]] * 4, rel=1e-12)
        assert sc_m[1] == pytest.approx(sc_s[4], rel=1e-12)

    mixed = m.PoolSnapshot(
        NOW,
        [
            m.AccountSpec("big", "agy", weight_5h=4.0, weight_7d=4.0),
            m.AccountSpec("small", "agy", weight_5h=1.0, weight_7d=1.0),
        ],
        {
            "big": _agy_snap("big", 1.0, 0.25),
            "small": _agy_snap("small", 1.0, 0.90),
        },
    )
    rng = random.Random(5)
    req_long = m.AcquireRequest("agy", "long", "host", model="gemini-2.5-pro")
    req_short = m.AcquireRequest("agy", "short", "host", model="gemini-2.5-pro")
    assert all(
        p.select_account(req_long, mixed, rng=rng).account_id == "big"
        for _ in range(50)
    )
    short_hits = sum(
        p.select_account(req_short, mixed, rng=rng).account_id == "small"
        for _ in range(300)
    )
    assert short_hits > 100


def test_missing_7d_neutral_urgency_and_disabled_ignored_in_ref_w5() -> None:
    pool_no7 = m.PoolSnapshot(
        NOW,
        [m.AccountSpec("no7", "claude"), m.AccountSpec("fresh", "claude")],
        {
            "no7": _snap("no7", u5=0.50, u7=None),
            "fresh": _snap("fresh", u5=0.10, u7=0.0, r7=NOW + 100 * HOUR),
        },
    )
    rng = random.Random(42)
    picks = [_pick(pool_no7, "long", rng=rng).account_id for _ in range(200)]
    assert picks.count("fresh") > picks.count("no7") * 3

    pool_dis = m.PoolSnapshot(
        NOW,
        [
            m.AccountSpec("big_off", "claude", disabled=True, weight_5h=4.0),
            m.AccountSpec("s_low", "claude", weight_5h=0.3),
            m.AccountSpec("s_ok", "claude", weight_5h=0.3),
        ],
        {"s_low": _snap("s_low", 0.90, 0.10), "s_ok": _snap("s_ok", 0.20, 0.10)},
    )
    assert _pick(pool_dis, "long", rng=random.Random(1)).account_id == "s_ok"


def test_client_groups_providers_concurrency_caps_and_empty_reasons() -> None:
    clients = {
        "sbx": m.ClientSpec(
            "sbx",
            allowed_providers=frozenset({"claude"}),
            allowed_groups=frozenset({"sandbox"}),
            max_concurrent_leases=2,
        ),
    }
    specs = [
        m.AccountSpec("prod-1", "claude", groups=frozenset({"prod"})),
        m.AccountSpec(
            "sbx-1",
            "claude",
            groups=frozenset({"sandbox"}),
            max_concurrent_leases=1,
        ),
        m.AccountSpec("cx-1", "codex", groups=frozenset({"sandbox"})),
    ]
    snaps = {
        "prod-1": _snap("prod-1"),
        "sbx-1": _snap("sbx-1"),
        "cx-1": replace(_snap("cx-1"), provider="codex"),
    }
    pool = m.PoolSnapshot(NOW, specs, snaps, clients=clients)

    res_prov = p.select_account(m.AcquireRequest("codex", "long", "sbx"), pool)
    assert res_prov.account_id is None
    assert res_prov.no_account_reason == "no_scoped_account"

    res_unknown = p.select_account(m.AcquireRequest("claude", "long", "ghost"), pool)
    assert res_unknown.account_id is None
    assert res_unknown.no_account_reason == "no_scoped_account"

    assert (
        p.select_account(m.AcquireRequest("claude", "long", "sbx"), pool).account_id
        == "sbx-1"
    )

    pool_acct_cap = m.PoolSnapshot(
        NOW, specs, snaps, active_leases_by_account={"sbx-1": 1}, clients=clients
    )
    res_acct_cap = p.select_account(
        m.AcquireRequest("claude", "long", "sbx"), pool_acct_cap
    )
    assert res_acct_cap.account_id is None
    assert res_acct_cap.no_account_reason == "concurrency_limited"

    pool_cli_cap = m.PoolSnapshot(
        NOW, specs, snaps, active_leases_by_client={"sbx": 2}, clients=clients
    )
    res_cli_cap = p.select_account(
        m.AcquireRequest("claude", "long", "sbx"), pool_cli_cap
    )
    assert res_cli_cap.account_id is None
    assert res_cli_cap.no_account_reason == "concurrency_limited"

    req = m.AcquireRequest("claude", "long", "host")
    assert (
        p.select_account(req, m.PoolSnapshot(NOW, [], {})).no_account_reason
        == "no_accounts"
    )
    assert (
        p.select_account(
            req, m.PoolSnapshot(NOW, [m.AccountSpec("a", "claude", disabled=True)], {})
        ).no_account_reason
        == "all_disabled"
    )
    a1 = m.AccountSpec("a1", "claude")
    r_rl = p.select_account(
        req,
        m.PoolSnapshot(
            NOW,
            [a1],
            {
                "a1": m.UsageSnapshot(
                    "a1", "claude", "rate_limited", NOW - 5, limited_until=NOW + 90.0
                )
            },
        ),
    )
    assert r_rl.no_account_reason == "all_rate_limited"
    assert r_rl.retry_after_s == pytest.approx(90.0)
