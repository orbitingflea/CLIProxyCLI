"""Tests for per-window stepped remaining-quota floors."""

from __future__ import annotations

import math
import random
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import KEY_A, SIGN_KEY, FakeAdapter, FakeClock, _install_fakes

from cliproxycli import model as m
from cliproxycli import policy as p
from cliproxycli.config import parse_config
from cliproxycli.daemon.codec import UsageResponseMeta, format_usage_statuses
from cliproxycli.daemon.events import build_selection_attempt
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolOptions, SyncItem

NOW = 1_700_000_000.0
HOUR = 3600.0
FLOOR = m.RemainingFloor(start=1.0, end=0.05)


@dataclass
class _SnapAdapter(FakeAdapter):
    snapshot: m.UsageSnapshot | None = None

    def read_usage(self, *, force: bool = False) -> m.UsageSnapshot:
        del force
        self.usage_calls += 1
        if self.snapshot is not None:
            return replace(self.snapshot, read_at=self.clock())
        return super().read_usage()


def _snap(
    aid: str,
    provider: m.Provider,
    w5: m.WindowUsage | None,
    w7: m.WindowUsage | None,
) -> m.UsageSnapshot:
    return m.UsageSnapshot(aid, provider, "healthy", NOW - 5.0, m.QuotaWindows(w5, w7))


def _base_config(tmp_path: Path, account: dict[str, Any]) -> dict[str, Any]:
    return {
        "state_dir": str(tmp_path / "state"),
        "clients": [{"name": "c", "key": KEY_A, "role": "runner"}],
        "accounts": [account],
    }


def test_remaining_floor_stepped_schedule_and_uniform_owner_protection() -> None:
    dur = m.SEVEN_DAY_S
    cases = [
        (0.00, 1.00),
        (0.199, 1.00),
        (0.20, 0.80),
        (0.399, 0.80),
        (0.40, 0.60),
        (0.599, 0.60),
        (0.60, 0.40),
        (0.799, 0.40),
        (0.80, 0.20),
        (0.949, 0.20),
        (0.95, 0.05),
        (0.999, 0.05),
    ]
    for elapsed_frac, expected in cases:
        reset_at = NOW + dur * (1.0 - elapsed_frac)
        assert FLOOR.min_remaining(reset_at, NOW, dur) == pytest.approx(expected)
        assert FLOOR.shifted(0.02).min_remaining(reset_at, NOW, dur) == pytest.approx(
            expected + 0.02
        )

    for pct in range(1, 100):
        elapsed = pct / 100.0
        reset_at = NOW + dur * (1.0 - elapsed)
        uniform_owner = m.WindowUsage(elapsed, reset_at)
        assert FLOOR.headroom(uniform_owner, NOW, dur) == 0.0
        assert FLOOR.shifted(0.02).headroom(uniform_owner, NOW, dur) == 0.0

    just_before_first_step = NOW + dur * 0.802
    assert FLOOR.min_remaining(just_before_first_step, NOW, dur) == pytest.approx(1.0)
    assert FLOOR.shifted(0.02).min_remaining(
        just_before_first_step, NOW, dur
    ) == pytest.approx(1.02)
    assert (
        FLOOR.shifted(0.02).headroom(
            m.WindowUsage(0.0, just_before_first_step), NOW, dur
        )
        == 0.0
    )


def test_remaining_floor_variants_and_boundaries() -> None:
    dur = m.SEVEN_DAY_S
    mid = m.WindowUsage(0.20, NOW + dur * 0.50)
    assert FLOOR.min_remaining(mid.reset_at, NOW, dur) == pytest.approx(0.60)
    assert FLOOR.headroom(mid, NOW, dur) == pytest.approx((0.40 - 0.20) / 0.95)
    assert FLOOR.shifted(0.02).headroom(mid, NOW, dur) == pytest.approx(
        (0.38 - 0.20) / 0.93
    )
    assert FLOOR.headroom(m.WindowUsage(0.40, mid.reset_at), NOW, dur) == 0.0

    quarter = m.RemainingFloor(start=1.0, end=0.05, step=0.25)
    assert quarter.min_remaining(NOW + dur * 0.76, NOW, dur) == pytest.approx(1.0)
    assert quarter.min_remaining(NOW + dur * 0.75, NOW, dur) == pytest.approx(0.75)
    assert quarter.min_remaining(NOW + dur * 0.25, NOW, dur) == pytest.approx(0.25)
    assert quarter.min_remaining(NOW + dur * 0.06, NOW, dur) == pytest.approx(0.25)
    assert quarter.min_remaining(NOW + dur * 0.05, NOW, dur) == pytest.approx(0.05)

    above_one = m.RemainingFloor(start=1.20, end=0.05)
    assert above_one.min_remaining(NOW + dur, NOW, dur) == pytest.approx(1.20)
    assert above_one.min_remaining(NOW + dur * 0.70, NOW, dur) == pytest.approx(1.00)
    assert above_one.min_remaining(
        NOW + dur * (0.80 / 1.20), NOW, dur
    ) == pytest.approx(0.80)
    assert above_one.min_remaining(
        NOW + dur * (0.05 / 1.20), NOW, dur
    ) == pytest.approx(0.05)

    post_reset = m.WindowUsage(0.90, NOW - 1.0)
    assert FLOOR.headroom(post_reset, NOW, dur) == 0.0
    sub_one = m.RemainingFloor(start=0.80, end=0.05)
    assert sub_one.headroom(post_reset, NOW, dur) == pytest.approx(0.20 / 0.95)
    assert sub_one.min_remaining(NOW + dur * 0.75, NOW, dur) == pytest.approx(0.60)
    assert sub_one.min_remaining(NOW + dur * 0.0625, NOW, dur) == pytest.approx(0.05)

    assert FLOOR.headroom(m.WindowUsage(0.0, None), NOW, dur) == 0.0
    skewed = m.WindowUsage(0.0, NOW + dur + HOUR)
    assert FLOOR.min_remaining(skewed.reset_at, NOW, dur) == pytest.approx(1.0)
    assert FLOOR.headroom(skewed, NOW, dur) == 0.0
    assert FLOOR.headroom(m.WindowUsage(math.nan, NOW + HOUR), NOW, dur) == 0.0
    assert FLOOR.headroom(m.WindowUsage(0.95, NOW + HOUR), NOW, dur) == 0.0
    assert (
        m.RemainingFloor.from_cutoff(0.30).headroom(
            m.WindowUsage(0.30, NOW + HOUR), NOW, dur
        )
        == 0.0
    )


def test_config_parses_and_validates_remaining_floors(tmp_path: Path) -> None:
    cfg = parse_config(
        _base_config(
            tmp_path,
            {
                "id": "borrowed",
                "provider": "agy",
                "home": str(tmp_path / "b"),
                "remaining_floor_5h": {"start": 0.2, "end": 0.2},
                "remaining_floor_7d": {"start": 1.0, "end": 0.05, "step": 0.25},
                "leave_when_used_up": True,
            },
        )
    )
    spec = cfg.accounts[0].spec
    assert spec.floor_5h == m.RemainingFloor(start=0.2, end=0.2)
    assert spec.floor_7d == m.RemainingFloor(start=1.0, end=0.05, step=0.25)

    default_step_cfg = parse_config(
        _base_config(
            tmp_path,
            {
                "id": "borrowed-default",
                "provider": "codex",
                "home": str(tmp_path / "bd"),
                "remaining_floor_7d": {"start": 1.0, "end": 0.05},
            },
        )
    )
    assert default_step_cfg.accounts[0].spec.floor_7d == FLOOR

    bad_cases: list[dict[str, Any]] = [
        {"cutoff_5h": 0.6, "remaining_floor_5h": {"start": 1.0, "end": 0.05}},
        {"cutoff_7d": 0.6, "remaining_floor_7d": {"start": 1.0, "end": 0.05}},
        {"remaining_floor_5h": {"start": 0.1, "end": 0.5}},
        {"remaining_floor_7d": {"start": 1.0, "end": -0.01}},
        {"remaining_floor_7d": {"start": 1.0, "end": 1.0}},
        {"remaining_floor_5h": {"start": 1.0}},
        {"remaining_floor_5h": {"start": 1.0, "end": 0.05, "step": 0.0}},
        {"remaining_floor_5h": {"start": 1.0, "end": 0.05, "step": -0.1}},
        {"remaining_floor_5h": {"start": 1.0, "end": 0.05, "step": 1.1}},
        {"remaining_floor_5h": {"start": 1.0, "end": 0.05, "step": True}},
        {"remaining_floor_5h": {"start": 1.0, "end": 0.05, "extra": 1}},
        {
            "remaining_floor_7d": {"start": 1.0, "end": 0.98},
            "leave_when_used_up": True,
        },
    ]
    for idx, extra in enumerate(bad_cases):
        acct: dict[str, Any] = {
            "id": f"bad-{idx}",
            "provider": "codex",
            "home": str(tmp_path / f"bad-{idx}"),
            **extra,
        }
        with pytest.raises(ValueError):
            parse_config(_base_config(tmp_path, acct))


def test_policy_dual_window_floor_admission_and_forced_switch() -> None:
    borrowed = m.AccountSpec(
        "jx",
        "agy",
        floor_5h=FLOOR,
        floor_7d=FLOOR,
        leave_when_used_up=True,
    )
    req = m.AcquireRequest("agy", "call", "c", model="gemini-2.5-pro")

    def agy_snap(u5: float, r5_h: float, u7: float, r7_h: float) -> m.UsageSnapshot:
        return m.UsageSnapshot(
            "jx",
            "agy",
            "healthy",
            NOW - 5.0,
            families={
                "gemini": m.QuotaWindows(
                    m.WindowUsage(u5, NOW + r5_h * HOUR),
                    m.WindowUsage(u7, NOW + r7_h * HOUR),
                ),
                "3p": m.QuotaWindows(
                    m.WindowUsage(0.0, NOW + 4.9 * HOUR),
                    m.WindowUsage(0.0, NOW + 166.0 * HOUR),
                ),
            },
        )

    early_5h = agy_snap(0.0, 4.5, 0.10, 24.0)
    res_early = p.select_account(req, m.PoolSnapshot(NOW, [borrowed], {"jx": early_5h}))
    assert res_early.account_id is None
    assert res_early.no_account_reason == "all_exhausted"
    assert res_early.retry_after_s is None

    flat_7d_stepped_5h = m.AccountSpec(
        "jx2", "agy", floor_5h=FLOOR, floor_7d=m.RemainingFloor.from_cutoff(0.95)
    )
    res_mixed = p.select_account(
        req,
        m.PoolSnapshot(
            NOW,
            [flat_7d_stepped_5h],
            {
                "jx2": _snap(
                    "jx2",
                    "agy",
                    m.WindowUsage(0.0, NOW + 600.0),
                    m.WindowUsage(0.95, NOW + 1200.0),
                )
            },
        ),
    )
    assert res_mixed.account_id is None
    assert res_mixed.retry_after_s is None

    behind = agy_snap(0.10, 2.0, 0.20, 40.0)
    res_ok = p.select_account(req, m.PoolSnapshot(NOW, [borrowed], {"jx": behind}))
    assert res_ok.account_id == "jx"

    req_3p = m.AcquireRequest("agy", "call", "c", model="claude-opus-4-6")
    res_3p = p.select_account(req_3p, m.PoolSnapshot(NOW, [borrowed], {"jx": behind}))
    assert res_3p.account_id is None
    assert res_3p.no_account_reason == "all_exhausted"

    near_floor = agy_snap(0.59, 2.0, 0.20, 40.0)
    assert (
        p.select_account(
            req, m.PoolSnapshot(NOW, [borrowed], {"jx": near_floor})
        ).account_id
        is None
    )
    keep_req = m.AcquireRequest(
        "agy", "call", "c", model="gemini-2.5-pro", current_account_id="jx"
    )
    assert (
        p.select_account(
            keep_req, m.PoolSnapshot(NOW, [borrowed], {"jx": near_floor})
        ).account_id
        == "jx"
    )

    lease = m.Lease(
        "c", "l1", "agy", "jx", "long", 1, NOW - 60.0, NOW + 600.0, model="gemini"
    )
    pool = m.PoolSnapshot(NOW, [borrowed], {"jx": near_floor})
    assert p.forced_switch(lease, None, pool, {}) is None

    at_floor = agy_snap(0.60, 2.0, 0.20, 40.0)
    pool = m.PoolSnapshot(NOW, [borrowed], {"jx": at_floor})
    switch = p.forced_switch(lease, None, pool, {})
    assert switch is not None and switch.reason == "cutoff_reached"


def test_policy_prioritizes_expiring_borrowed_quota_and_balances_5h() -> None:
    own = m.AccountSpec("own", "agy", weight_5h=4.0, weight_7d=4.0)
    borrowed = m.AccountSpec(
        "jx",
        "agy",
        weight_5h=4.0,
        weight_7d=4.0,
        floor_5h=FLOOR,
        floor_7d=FLOOR,
        leave_when_used_up=True,
    )
    req = m.AcquireRequest("agy", "long", "c")

    expiring_snaps = {
        "own": _snap(
            "own",
            "agy",
            m.WindowUsage(0.05, NOW + 4.0 * HOUR),
            m.WindowUsage(0.05, NOW + 160.0 * HOUR),
        ),
        "jx": _snap(
            "jx",
            "agy",
            m.WindowUsage(0.05, NOW + 1.0 * HOUR),
            m.WindowUsage(0.15, NOW + 8.0 * HOUR),
        ),
    }
    rng = random.Random(7)
    expiring_picks = [
        p.select_account(
            req, m.PoolSnapshot(NOW, [own, borrowed], expiring_snaps), rng=rng
        ).account_id
        for _ in range(100)
    ]
    assert expiring_picks.count("jx") > 85

    tight_5h_snaps = {
        "own": _snap(
            "own",
            "agy",
            m.WindowUsage(0.05, NOW + 4.0 * HOUR),
            m.WindowUsage(0.10, NOW + 48.0 * HOUR),
        ),
        "jx": _snap(
            "jx",
            "agy",
            m.WindowUsage(0.45, NOW + 2.0 * HOUR),
            m.WindowUsage(0.10, NOW + 48.0 * HOUR),
        ),
    }
    rng2 = random.Random(11)
    balanced_picks = [
        p.select_account(
            req, m.PoolSnapshot(NOW, [own, borrowed], tight_5h_snaps), rng=rng2
        ).account_id
        for _ in range(100)
    ]
    assert balanced_picks.count("own") == 100


def test_codex_weekly_only_with_floor_and_end_to_end_pool_and_usage(
    tmp_path: Path,
) -> None:
    clock = FakeClock(NOW)
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "lease_ttl_s": 600.0,
            "clients": [{"name": "c", "key": KEY_A, "role": "runner"}],
            "accounts": [
                {
                    "id": "jx-codex",
                    "provider": "codex",
                    "home": str(tmp_path / "jx"),
                    "remaining_floor_5h": {"start": 0.2, "end": 0.2},
                    "remaining_floor_7d": {"start": 1.0, "end": 0.05},
                    "weight_7d": 2.5,
                    "leave_when_used_up": True,
                }
            ],
        }
    )
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        _install_fakes(eng, clock)
        acct = eng.accounts["jx-codex"]
        fake = _SnapAdapter("jx-codex", "codex", acct.home, clock)
        eng.adapters["jx-codex"] = fake

        fake.snapshot = _snap(
            "jx-codex", "codex", None, m.WindowUsage(0.02, NOW + 165 * HOUR)
        )
        eng.refresh_account("jx-codex")
        usage_payload = format_usage_statuses(
            eng.account_statuses(),
            clock(),
            meta=UsageResponseMeta(eng.pool_id, "full"),
        )
        acct_info = usage_payload["accounts"][0]
        assert acct_info["remaining_floor_5h"] == {"start": 0.2, "end": 0.2}
        assert acct_info["remaining_floor_7d"] == {
            "start": 1.0,
            "end": 0.05,
            "step": 0.2,
        }
        assert (acct_info["weight_5h"], acct_info["weight_7d"]) == (None, 2.5)

        denied = eng.acquire("c", "l1", m.AcquireRequest("codex", "long", "c"))
        assert not denied.ok
        assert denied.no_account_reason == "all_exhausted"

        fake.snapshot = _snap(
            "jx-codex", "codex", None, m.WindowUsage(0.10, NOW + 40 * HOUR)
        )
        eng.refresh_account("jx-codex")
        acq = eng.acquire("c", "l1", m.AcquireRequest("codex", "long", "c"))
        assert acq.ok and acq.lease is not None and acq.lease_token is not None
        assert acq.lease.account_id == "jx-codex"

        fake.snapshot = _snap(
            "jx-codex", "codex", None, m.WindowUsage(0.60, NOW + 40 * HOUR)
        )
        eng.refresh_account("jx-codex")
        sync = eng.sync("c", [SyncItem(acq.lease_token)])
        assert sync[0].status == "restart_required"
        assert sync[0].forced_switch is not None
        assert sync[0].forced_switch.reason == "cutoff_reached"

        fake.snapshot = _snap(
            "jx-codex", "codex", None, m.WindowUsage(0.80, NOW + 8.0 * HOUR)
        )
        eng.refresh_account("jx-codex")
        late_acq = eng.acquire("c", "l2", m.AcquireRequest("codex", "long", "c"))
        assert late_acq.ok and late_acq.lease is not None
        assert late_acq.lease.account_id == "jx-codex"

    claude_spec = m.AccountSpec(
        "cl",
        "claude",
        floor_7d=FLOOR,
        leave_when_used_up=True,
    )
    claude_snap = m.UsageSnapshot(
        "cl",
        "claude",
        "healthy",
        NOW - 5.0,
        m.QuotaWindows(None, m.WindowUsage(0.20, NOW + 84.0 * HOUR)),
        families={"opus": m.QuotaWindows(None, m.WindowUsage(0.30, NOW + 42.0 * HOUR))},
    )
    req_cl = m.AcquireRequest("claude", "long", "c", model="claude-opus-4-6")
    pool_cl = m.PoolSnapshot(NOW, [claude_spec], {"cl": claude_snap})
    sel = p.select_account(req_cl, pool_cl)
    attempt = build_selection_attempt(req_cl, pool_cl, sel)
    cand = attempt["candidates"][0]
    assert cand["h7_total"] == pytest.approx(0.1935)
    assert cand["h7_opus"] == pytest.approx(0.3011)
