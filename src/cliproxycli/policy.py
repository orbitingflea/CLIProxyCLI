"""Pure-function R6 dual-window smooth pace scheduling policy for CLIProxyCLI."""

from __future__ import annotations

import bisect
import random
from collections.abc import Iterable
from dataclasses import replace
from itertools import accumulate
from math import exp2, log2
from typing import NamedTuple

from cliproxycli import model as m

_DEFAULT_RNG = random.Random()
_LANE_EXP: dict[m.Lane, tuple[float, float]] = {
    "long": (0.8, 1.8),
    "short": (1.4, 1.0),
    "call": (2.0, 0.6),
}
_UNKNOWN_TAU7_H = 84.0
_LOG_FLOOR = log2(1e-6)


class _StartCache:
    __slots__ = ("skipped", "usable")

    def __init__(self, skipped: str | None, usable: set[str]) -> None:
        self.skipped = skipped
        self.usable = usable


# Cached replacement availability, by client, cwd, provider and quota family.
CanStart = dict[tuple[str, str | None, m.Provider, str | None], _StartCache]


class LeaseUsage(NamedTuple):
    """Lane-weighted load per account, and live leases per account and client."""

    load: dict[str, float]
    by_account: dict[str, int]
    by_client: dict[str, int]


def lease_usage(
    leases: Iterable[m.Lease],
    now: float,
    *,
    exclude_lease: tuple[str, str] | None = None,
) -> LeaseUsage:
    """Add up the live leases other than `exclude_lease`."""
    usage = LeaseUsage({}, {}, {})
    for lease in leases:
        if lease.expires_at <= now or lease.key == exclude_lease:
            continue
        aid, name = lease.account_id, lease.client_name
        usage.load[aid] = usage.load.get(aid, 0.0) + m.LANE_WEIGHTS[lease.lane]
        usage.by_account[aid] = usage.by_account.get(aid, 0) + 1
        usage.by_client[name] = usage.by_client.get(name, 0) + 1
    return usage


def select_account(
    request: m.AcquireRequest,
    pool: m.PoolSnapshot,
    *,
    params: m.PolicyParams = m.DEFAULT_PARAMS,
    rng: random.Random | None = None,
) -> m.SelectionResult:
    """Select one account for `request` from `pool` using the R6 policy."""
    client, denied = _admit_client(request, pool)
    candidates = _candidates(request, pool, client)
    eligible = [c for c in candidates if c.usable]
    if denied or not eligible:
        reason, retry = (
            (denied, None) if denied else _diagnose_empty(candidates, pool.now)
        )
        return m.SelectionResult(
            None, "no_available_account", reason, retry, candidates
        )
    cur_id = request.current_account_id
    if cur_id is not None and any(c.spec.id == cur_id for c in eligible):
        return m.SelectionResult(cur_id, "keep_current", candidates=candidates)
    tier = min(map(_tier, eligible))
    cands = _apply_lane_reserve(
        [c for c in eligible if _tier(c) == tier], request.lane, params
    )
    picked = (
        cands[0].spec.id
        if len(cands) == 1
        else _pick_scored(cands, request.lane, pool, params, rng or _DEFAULT_RNG)
    )
    return m.SelectionResult(
        picked, "selected_unread" if tier[1] else "selected", candidates=candidates
    )


def _tier(candidate: m.Candidate) -> tuple[int, bool]:
    return candidate.spec.backup, candidate.quota_status == "unread"


def _client(pool: m.PoolSnapshot, name: str) -> m.ClientSpec | None:
    return m.ClientSpec(name) if pool.clients is None else pool.clients.get(name)


def _admit_client(
    request: m.AcquireRequest, pool: m.PoolSnapshot
) -> tuple[m.ClientSpec | None, m.NoAccountReason | None]:
    client = _client(pool, request.client_name)
    if (
        client is None
        or client.role == "usage"
        or not client.allows_provider(request.provider)
    ):
        return None, "no_scoped_account"
    cap = client.max_concurrent_leases
    if cap is not None and pool.active_leases_by_client.get(client.name, 0) >= cap:
        return client, "concurrency_limited"
    return client, None


def lost_reason(
    lease: m.Lease,
    client: m.ClientSpec | None,
    account: m.AccountSpec | None,
) -> m.ForcedSwitchReason | None:
    """Return why the config no longer allows `lease`, or None if it does."""
    if client is None or client.role == "usage":
        return "client_revoked"
    if account is None or account.provider != lease.provider:
        return "account_removed"
    if account.disabled:
        return "account_disabled"
    if not client.may_use(account, lease.cwd):
        return "scope_changed"
    return None


def evaluate_account(
    spec: m.AccountSpec,
    snap: m.UsageSnapshot | None,
    family: str | None,
    now: float,
    *,
    strict_leave: bool = False,
) -> m.Candidate:
    """Judge one account by its health and by its usage for `family`."""
    margin = m.NEAR_CUTOFF if strict_leave else 0.0
    f5, f7 = spec.floor_5h.shifted(margin), spec.floor_7d.shifted(margin)
    w5, w7, lim = (
        snap.resolve_windows(family, now, f5, f7) if snap else (None, None, None)
    )
    w5 = w5 if spec.has_five_hour else None
    w7 = w7 if spec.has_seven_day else None
    h5 = f5.headroom(w5, now, m.FIVE_HOUR_S) if w5 else 1.0
    h7 = f7.headroom(w7, now, m.SEVEN_DAY_S) if w7 else 1.0
    health = snap.health if snap else "unknown"
    unread = snap is None or health == "unknown" or snap.read_at is None
    ready = None
    if snap and snap.shut_out:
        status = "unhealthy"
    elif (lim is not None and lim > now) or (
        snap is not None
        and health == "rate_limited"
        and snap.limited_until is None
        and not snap.family_limited_until
    ):
        status, ready = "rate_limited", lim
    elif strict_leave and (unread or not (w5 or w7)):
        status = "unhealthy"
    elif unread:
        status = "unread"
        w5, w7, h5, h7 = None, None, 1.0, 1.0
    elif spent := [w for w, h in ((w5, h5), (w7, h7)) if w and h == 0.0]:
        status = "exhausted"
        sloped = (w5 and f5.start != f5.end) or (w7 and f7.start != f7.end)
        waits = [w.reset_at for w in spent if w.reset_at and w.reset_at > now]
        ready = max(waits) if not sloped and len(waits) == len(spent) else None
    else:
        status = "eligible"
    return m.Candidate(spec, health, status, w5, w7, h5, h7, f7, lim, ready)


def _candidates(
    request: m.AcquireRequest,
    pool: m.PoolSnapshot,
    client: m.ClientSpec | None,
) -> tuple[m.Candidate, ...]:
    family = m.resolve_quota_family(request.provider, request.model)
    candidates: list[m.Candidate] = []
    for spec in pool.accounts:
        if spec.provider != request.provider:
            continue
        strict = spec.leave_when_used_up and spec.id != request.current_account_id
        snap = pool.snapshots.get(spec.id)
        cand = evaluate_account(spec, snap, family, pool.now, strict_leave=strict)
        cap = spec.max_concurrent_leases
        if spec.disabled:
            cand = cand._replace(blocked="disabled")
        elif spec.id in request.exclude_account_ids:
            cand = cand._replace(blocked="excluded")
        elif client is None or not client.may_use(spec, request.cwd):
            cand = cand._replace(blocked="out_of_scope")
        elif cap is not None and pool.active_leases_by_account.get(spec.id, 0) >= cap:
            cand = cand._replace(blocked="concurrency_limited")
        candidates.append(cand)
    return tuple(candidates)


def _diagnose_empty(
    candidates: tuple[m.Candidate, ...], now: float
) -> tuple[m.NoAccountReason, float | None]:
    if not candidates:
        return "no_accounts", None
    if all(c.blocked == "disabled" for c in candidates):
        return "all_disabled", None
    scoped = [c for c in candidates if c.blocked in (None, "concurrency_limited")]
    if not scoped:
        return "no_scoped_account", None
    statuses = {c.quota_status for c in scoped}
    if statuses & {"eligible", "unread"}:
        return "concurrency_limited", None
    readies = [c.ready_at for c in scoped if c.ready_at is not None]
    retry = max(1.0, min(readies) - now) if readies else None
    if "exhausted" in statuses:
        return "all_exhausted", retry
    return (
        "all_rate_limited" if "rate_limited" in statuses else "all_unhealthy"
    ), retry


def _apply_lane_reserve(
    cands: list[m.Candidate], lane: m.Lane, params: m.PolicyParams
) -> list[m.Candidate]:
    if lane == "call" or len(cands) <= 1:
        return cands
    ref = max((c.spec.eff_w5 for c in cands if c.spec.has_five_hour), default=0.0)
    if lane == "long":
        min_w5 = ref * params.min_weight5_ratio_long
        sized = [
            c for c in cands if not c.spec.has_five_hour or c.spec.eff_w5 >= min_w5
        ]
        strict = [
            c
            for c in sized
            if c.h5 >= params.theta5_long and c.h7 >= params.theta7_long
        ]
        return strict or sized or cands
    min_w5 = ref * params.min_weight5_ratio_short
    return [
        c
        for c in cands
        if c.h5 >= params.theta5_short
        and (not c.spec.has_five_hour or c.spec.eff_w5 >= min_w5)
    ] or cands


def _log_weight(c: m.Candidate) -> float:
    return max(c.spec.log_weight_5h, _LOG_FLOOR)


def _log_urgency(c: m.Candidate, now: float, min_t7: float) -> float | None:
    if c.seven_day is None:
        return None
    hours = m.hours_until(c.seven_day.reset_at, now)
    tau = max(min_t7, _UNKNOWN_TAU7_H if hours is None else hours)
    return log2(c.spec.weight_7d) - _log_weight(c) + log2(max(c.h7, 1e-3)) - log2(tau)


def _log_scores(
    cands: list[m.Candidate],
    lane: m.Lane,
    pool: m.PoolSnapshot,
    params: m.PolicyParams,
) -> list[float]:
    urgency_exp, pressure_exp = _LANE_EXP[lane]
    urgs = [_log_urgency(c, pool.now, params.min_tau7_hours) for c in cands]
    known = sorted(u for u in urgs if u is not None)
    neutral = known[len(known) // 2] if known else 0.0
    scores = []
    for c, urgency in zip(cands, urgs, strict=True):
        has_five = c.spec.has_five_hour
        pressure = max(c.h5 if has_five else c.h7, 1e-3) ** pressure_exp
        if load := pool.active_load.get(c.spec.id):
            beta = params.beta if has_five else 0.25 * params.beta
            pressure /= 1.0 + beta * exp2(-_log_weight(c)) * load
        log_urg = max(_LOG_FLOOR, neutral if urgency is None else urgency)
        scores.append(log_urg * urgency_exp + log2(max(pressure, 1e-6)))
    return scores


def _pick_scored(
    cands: list[m.Candidate],
    lane: m.Lane,
    pool: m.PoolSnapshot,
    params: m.PolicyParams,
    rng: random.Random,
) -> str:
    scores = _log_scores(cands, lane, pool, params)
    alpha = (
        params.alpha_long
        if lane == "long"
        else (params.alpha_short if lane == "short" else params.alpha_call)
    )
    weights = [
        _log_weight(c) + alpha * score for c, score in zip(cands, scores, strict=True)
    ]
    peak = max(weights)
    cdf = list(accumulate(exp2(w - peak) for w in weights))
    return cands[bisect.bisect_left(cdf, rng.random() * cdf[-1])].spec.id


def forced_switch(
    lease: m.Lease,
    lost: m.ForcedSwitchReason | None,
    pool: m.PoolSnapshot,
    can_start: CanStart,
    *,
    start_pool: m.PoolSnapshot | None = None,
) -> m.ForcedSwitch | None:
    """Return the switch that a live `lease` needs now. `lost` is its lost reason.

    `can_start` keeps answers for the next leases that are checked with this `pool`.
    When `start_pool` is given, replacement availability is evaluated against it.
    """
    reason = _switch_reason(lease, lost, pool, can_start, start_pool or pool)
    if reason is None:
        return None
    return m.ForcedSwitch(*lease.key, lease.lease_epoch, lease.account_id, reason)


def _has_replacement(
    lease: m.Lease,
    family: str | None,
    can_start: CanStart,
    start_pool: m.PoolSnapshot,
) -> bool:
    key = (lease.client_name, lease.cwd, lease.provider, family)
    entry = can_start.get(key)
    if entry is None:
        request = m.AcquireRequest(
            lease.provider, lease.lane, lease.client_name, lease.cwd, lease.model
        )
        client = _client(start_pool, lease.client_name)
        others = replace(
            start_pool,
            accounts=tuple(a for a in start_pool.accounts if a.id != lease.account_id),
        )
        usable = {c.spec.id for c in _candidates(request, others, client) if c.usable}
        entry = _StartCache(lease.account_id, usable)
        can_start[key] = entry
    elif (
        entry.skipped is not None
        and entry.skipped != lease.account_id
        and not any(aid != lease.account_id for aid in entry.usable)
    ):
        skipped = tuple(a for a in start_pool.accounts if a.id == entry.skipped)
        if skipped:
            request = m.AcquireRequest(
                lease.provider,
                lease.lane,
                lease.client_name,
                lease.cwd,
                lease.model,
            )
            client = _client(start_pool, lease.client_name)
            if any(
                c.usable
                for c in _candidates(
                    request, replace(start_pool, accounts=skipped), client
                )
            ):
                entry.usable.add(entry.skipped)
        entry.skipped = None
    return any(aid != lease.account_id for aid in entry.usable)


def _switch_reason(
    lease: m.Lease,
    lost: m.ForcedSwitchReason | None,
    pool: m.PoolSnapshot,
    can_start: CanStart,
    start_pool: m.PoolSnapshot,
) -> m.ForcedSwitchReason | None:
    if lost in ("client_revoked", "account_removed"):
        return lost
    spec = next(a for a in pool.accounts if a.id == lease.account_id)
    family = m.resolve_quota_family(spec.provider, lease.model)
    judged = evaluate_account(spec, pool.snapshots.get(spec.id), family, pool.now)
    if judged.failure or lost or judged.quota_status != "exhausted":
        return judged.failure or lost
    if spec.leave_when_used_up:
        return "cutoff_reached"
    return (
        "cutoff_reached"
        if _has_replacement(lease, family, can_start, start_pool)
        else None
    )
