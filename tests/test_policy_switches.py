"""Unit tests for forced-switch evaluation and strict account checks."""

from __future__ import annotations

import math
from collections.abc import Sequence

from cliproxycli import model as m
from cliproxycli import policy as p

NOW = 1_700_000_000.0
HOUR = 3600.0
DAY = 86400.0


def _snap(
    aid: str,
    u5: float,
    u7: float,
    *,
    r5: float = NOW + 2 * HOUR,
    r7: float = NOW + 3 * DAY,
) -> m.UsageSnapshot:
    return m.UsageSnapshot(
        aid,
        "claude",
        "healthy",
        NOW - 10.0,
        m.QuotaWindows(m.WindowUsage(u5, r5), m.WindowUsage(u7, r7)),
    )


def forced_switches(
    leases: Sequence[m.Lease], pool: m.PoolSnapshot
) -> dict[str, m.ForcedSwitch]:
    """Return the switch of each live lease that needs one, by lease id."""
    accounts = {spec.id: spec for spec in pool.accounts}
    can_start: p.CanStart = {}
    found: dict[str, m.ForcedSwitch] = {}
    for lease in leases:
        client = (
            m.ClientSpec(lease.client_name)
            if pool.clients is None
            else pool.clients.get(lease.client_name)
        )
        lost = p.lost_reason(lease, client, accounts.get(lease.account_id))
        if (sw := p.forced_switch(lease, lost, pool, can_start)) is not None:
            found[lease.lease_id] = sw
    return found


def test_forced_switches_revocation_scope_leave_and_nan() -> None:
    specs = [
        m.AccountSpec(
            "stay",
            "claude",
            floor_5h=m.RemainingFloor.from_cutoff(0.80),
            leave_when_used_up=False,
        ),
        m.AccountSpec(
            "leave",
            "claude",
            floor_5h=m.RemainingFloor.from_cutoff(0.80),
            leave_when_used_up=True,
        ),
        m.AccountSpec("dis", "claude", disabled=True),
        m.AccountSpec("bad", "claude"),
        m.AccountSpec("grp", "claude", groups=frozenset({"prod"})),
        m.AccountSpec("agy1", "agy"),
    ]
    snaps = {
        "stay": _snap("stay", 0.85, 0.10),
        "leave": _snap("leave", 0.85, 0.10),
        "bad": m.UsageSnapshot("bad", "claude", "needs_login", NOW - 5.0),
        "grp": _snap("grp", 0.10, 0.10),
        "agy1": m.UsageSnapshot(
            "agy1",
            "agy",
            "healthy",
            NOW - 5.0,
            families={
                "gemini": m.QuotaWindows(m.WindowUsage(0.99, NOW + HOUR)),
                "3p": m.QuotaWindows(m.WindowUsage(0.10, NOW + HOUR)),
            },
        ),
    }
    clients = {
        "c": m.ClientSpec("c", allowed_groups=frozenset()),
        "sbx": m.ClientSpec("sbx", allowed_groups=frozenset({"sandbox"})),
    }
    leases = [
        m.Lease("c", "l-stay", "claude", "stay", "long", 1, NOW - 10, NOW + 600),
        m.Lease("c", "l-lv", "claude", "leave", "long", 2, NOW - 10, NOW + 600),
        m.Lease("c", "l-dis", "claude", "dis", "long", 1, NOW - 10, NOW + 600),
        m.Lease("c", "l-gone", "claude", "miss", "long", 1, NOW - 10, NOW + 600),
        m.Lease("c", "l-bad", "claude", "bad", "long", 1, NOW - 10, NOW + 600),
        m.Lease("revoked", "l-rev", "claude", "grp", "long", 1, NOW - 10, NOW + 600),
        m.Lease("sbx", "l-grp", "claude", "grp", "long", 1, NOW - 10, NOW + 600),
        m.Lease(
            "c",
            "l-agy-ok",
            "agy",
            "agy1",
            "long",
            1,
            NOW - 10,
            NOW + 600,
            model="claude-sonnet-4-5",
        ),
    ]
    pool = m.PoolSnapshot(NOW, specs, snaps, clients=clients)
    by_id = forced_switches(leases, pool)
    assert "l-agy-ok" not in by_id
    assert by_id["l-stay"].reason == "cutoff_reached"
    assert by_id["l-lv"].reason == "cutoff_reached"
    assert by_id["l-dis"].reason == "account_disabled"
    assert by_id["l-gone"].reason == "account_removed"
    assert by_id["l-bad"].reason == "needs_login"
    assert by_id["l-rev"].reason == "client_revoked"
    assert by_id["l-grp"].reason == "scope_changed"

    empty_clients_sw = forced_switches(
        [leases[0]], m.PoolSnapshot(NOW, specs, snaps, clients={})
    )
    assert empty_clients_sw["l-stay"].reason == "client_revoked"

    strict = m.AccountSpec(
        "s",
        "claude",
        floor_5h=m.RemainingFloor.from_cutoff(0.90),
        leave_when_used_up=True,
    )
    p_near = m.PoolSnapshot(NOW, [strict], {"s": _snap("s", 0.89, 0.10)})
    assert (
        p.select_account(m.AcquireRequest("claude", "call", "c"), p_near).account_id
        is None
    )
    assert (
        p.select_account(
            m.AcquireRequest("claude", "call", "c", current_account_id="s"), p_near
        ).account_id
        == "s"
    )
    p_nan = m.PoolSnapshot(NOW, [strict], {"s": _snap("s", math.nan, 0.10)})
    assert (
        p.select_account(m.AcquireRequest("claude", "call", "c"), p_nan).account_id
        is None
    )


def test_family_rate_limit_isolation_and_client_tightening() -> None:
    agy = m.AccountSpec("agy1", "agy")
    fam_lim = m.UsageSnapshot(
        "agy1",
        "agy",
        "rate_limited",
        NOW - 10,
        m.QuotaWindows(m.WindowUsage(0.1), m.WindowUsage(0.1)),
        family_limited_until={"gemini": NOW + 120.0},
    )
    assert p.evaluate_account(agy, fam_lim, "3p", NOW).usable
    assert p.evaluate_account(agy, fam_lim, "gemini", NOW).failure == "rate_limited"

    weekly_only = m.AccountSpec(
        "w", "claude", has_five_hour=False, leave_when_used_up=True
    )
    snap_5h_only = m.UsageSnapshot(
        "w", "claude", "healthy", NOW - 10, m.QuotaWindows(m.WindowUsage(0.1), None)
    )
    unsure = p.evaluate_account(weekly_only, snap_5h_only, None, NOW, strict_leave=True)
    assert (unsure.quota_status, unsure.failure) == ("unhealthy", None)

    specs = [m.AccountSpec("a1", "claude"), agy]
    snaps = {"a1": _snap("a1", 0.1, 0.1), "agy1": _snap("agy1", 0.1, 0.1)}
    tight = {"c": m.ClientSpec("c", allowed_providers=frozenset({"codex"}))}
    tight_sw = forced_switches(
        [
            m.Lease("c", "l-cl", "claude", "a1", "long", 1, NOW - 10, NOW + 600),
            m.Lease("c", "l-ag", "agy", "agy1", "long", 1, NOW - 10, NOW + 600),
        ],
        m.PoolSnapshot(NOW, specs, snaps, clients=tight),
    )
    assert {key: sw.reason for key, sw in tight_sw.items()} == {
        "l-cl": "scope_changed",
        "l-ag": "scope_changed",
    }


def test_a_used_up_account_is_left_only_when_another_one_fits_the_lease() -> None:
    def agy(aid: str, gemini: float) -> m.UsageSnapshot:
        families = {
            name: m.QuotaWindows(m.WindowUsage(used), m.WindowUsage(0.1))
            for name, used in (("gemini", gemini), ("3p", 0.99))
        }
        return m.UsageSnapshot(
            aid,
            "agy",
            "healthy",
            NOW - 10,
            m.QuotaWindows(m.WindowUsage(0.1), m.WindowUsage(0.1)),
            families=families,
        )

    floor = m.RemainingFloor.from_cutoff(0.90)
    specs = [
        m.AccountSpec("used", "claude", floor_5h=floor),
        m.AccountSpec("full", "claude", max_concurrent_leases=1),
        m.AccountSpec("nearly", "claude", floor_5h=floor, leave_when_used_up=True),
        m.AccountSpec(
            "work",
            "claude",
            allowed_clients=frozenset({"c"}),
            allowed_cwd_prefixes=("/w",),
        ),
        m.AccountSpec("x-used", "codex", floor_5h=floor),
        m.AccountSpec("g-used", "agy"),
        m.AccountSpec("g-other", "agy"),
    ]
    snaps = {
        "used": _snap("used", 0.95, 0.1),
        "full": _snap("full", 0.1, 0.1),
        "nearly": _snap("nearly", 0.89, 0.1),
        "work": _snap("work", 0.1, 0.1),
        "x-used": _snap("x-used", 0.95, 0.1),
        "g-used": agy("g-used", 0.99),
        "g-other": agy("g-other", 0.1),
    }

    def lease(
        lid: str, provider: m.Provider, aid: str, cwd: str, model: str | None = None
    ) -> m.Lease:
        client = "d" if lid == "other-client" else "c"
        return m.Lease(
            client, lid, provider, aid, "long", 1, NOW, NOW + 600, cwd=cwd, model=model
        )

    leases = [
        lease("moves", "claude", "used", "/w/x"),
        lease("other-cwd", "claude", "used", "/h"),
        lease("other-client", "claude", "used", "/w/x"),
        lease("other-provider", "codex", "x-used", "/w/x"),
        lease("gemini-moves", "agy", "g-used", "/w/x", "gemini-3-pro"),
        lease("other-family", "agy", "g-used", "/w/x", "claude-opus-4-6"),
    ]
    pool = m.PoolSnapshot(NOW, specs, snaps, active_leases_by_account={"full": 1})
    found = forced_switches(leases, pool)
    assert {lid: sw.reason for lid, sw in found.items()} == {
        "moves": "cutoff_reached",
        "gemini-moves": "cutoff_reached",
    }


def test_usage_role_denied_and_downgrade_revokes_active_leases() -> None:
    """Issue #8: usage clients cannot acquire and lose active leases on downgrade."""
    specs = [m.AccountSpec("a1", "claude"), m.AccountSpec("agy1", "agy")]
    snaps = {"a1": _snap("a1", 0.1, 0.1), "agy1": _snap("agy1", 0.1, 0.1)}
    clients = {
        "metrics": m.ClientSpec("metrics", role="usage"),
        "runner1": m.ClientSpec("runner1", role="runner"),
    }
    pool = m.PoolSnapshot(NOW, specs, snaps, clients=clients)

    sel = p.select_account(m.AcquireRequest("claude", "long", "metrics"), pool)
    assert sel.account_id is None
    assert sel.no_account_reason == "no_scoped_account"

    leases = [
        m.Lease("metrics", "l-down", "claude", "a1", "long", 1, NOW - 10, NOW + 600),
        m.Lease("runner1", "l-ok", "agy", "agy1", "long", 1, NOW - 10, NOW + 600),
    ]
    by_id = {key: sw.reason for key, sw in forced_switches(leases, pool).items()}
    assert by_id == {"l-down": "client_revoked"}
