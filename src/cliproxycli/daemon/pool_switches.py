"""Lease authorization, forced-switch grace state machine, and revocation helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict, Unpack

from cliproxycli._validate import DAY_S
from cliproxycli.daemon.events import build_forced_switch_event
from cliproxycli.daemon.lease_core import HeldLease, Standing, SwitchAsk, Visit
from cliproxycli.daemon.types import PoolEvent
from cliproxycli.model import (
    ForcedSwitch,
    ForcedSwitchReason,
    Lease,
    PoolSnapshot,
    Provider,
    UsageSnapshot,
    resolve_quota_family,
)
from cliproxycli.policy import (
    CanStart,
    evaluate_account,
    forced_switch,
    lease_usage,
    lost_reason,
)

if TYPE_CHECKING:
    from cliproxycli.daemon.account_state import AccountStates
    from cliproxycli.daemon.pool import PoolEngine

_logger = logging.getLogger("cliproxycli.daemon.pool")

ROUTINE_SWITCH_REASONS: frozenset[ForcedSwitchReason] = frozenset(
    {"cutoff_reached", "account_disabled", "scope_changed"}
)
_WAKE_CLOSED: ContextVar[tuple[PoolEngine, list[int]] | None] = ContextVar(
    "_WAKE_CLOSED", default=None
)


def _log_acker_locked(engine: PoolEngine) -> Callable[[int], None]:
    acker = engine.lease_core.log_acker
    if acker is None:

        def acker(up_to: int) -> None:
            with engine.lock:
                engine.lease_core.ack_log(up_to)

        engine.lease_core.log_acker = acker
    return acker


class _SwitchSnapshots(Mapping[str, UsageSnapshot]):
    """Read each account at most once during one locked switch evaluation."""

    def __init__(
        self,
        states: AccountStates,
        *,
        include_cooldowns: bool = False,
        plain: dict[str, UsageSnapshot] | None = None,
        for_use: dict[str, UsageSnapshot] | None = None,
    ) -> None:
        states.check()
        self._states = states
        self._include_cooldowns = include_cooldowns
        self._plain: dict[str, UsageSnapshot] = {} if plain is None else plain
        self._for_use: dict[str, UsageSnapshot] = {} if for_use is None else for_use

    def for_use_view(self) -> _SwitchSnapshots:
        return _SwitchSnapshots(
            self._states,
            include_cooldowns=True,
            plain=self._plain,
            for_use=self._for_use,
        )

    def __getitem__(self, aid: str) -> UsageSnapshot:
        if self._include_cooldowns:
            if aid not in self._for_use:
                if aid not in self._states:
                    raise KeyError(aid)
                plain = self._plain.get(aid)
                if plain is not None and plain.shut_out:
                    self._for_use[aid] = plain
                else:
                    snap = self._states.for_use(aid)
                    self._for_use[aid] = snap
                    if snap.limited_until is None:
                        self._plain.setdefault(aid, snap)
            return self._for_use[aid]
        if aid not in self._plain:
            if aid not in self._states:
                raise KeyError(aid)
            for_use = self._for_use.get(aid)
            if for_use is not None and for_use.limited_until is None:
                self._plain[aid] = for_use
            else:
                self._plain[aid] = self._states[aid]
        return self._plain[aid]

    def __contains__(self, aid: object) -> bool:
        return aid in self._states

    def __iter__(self) -> Iterator[str]:
        return iter(self._states)

    def __len__(self) -> int:
        return len(self._states)


class _SnapshotFlags(TypedDict, total=False):
    include_cooldowns: bool
    lazy: bool


def snapshot_locked(
    engine: PoolEngine,
    now: float,
    *,
    exclude_lease: tuple[str, str] | None = None,
    provider: Provider | None = None,
    **flags: Unpack[_SnapshotFlags],
) -> PoolSnapshot:
    """Build a pool snapshot. A lazy view is only valid under `engine.lock`."""
    states = engine.snapshots
    snapshots: Mapping[str, UsageSnapshot]
    include_cooldowns = flags.get("include_cooldowns", False)
    if flags.get("lazy"):
        snapshots = _SwitchSnapshots(states, include_cooldowns=include_cooldowns)
    else:
        show = states.for_use if include_cooldowns else states.__getitem__
        if provider is None:
            snapshots = {aid: show(aid) for aid in states}
        else:
            states.check()
            snapshots = {
                aid: show(aid)
                for aid, acct in engine.accounts.items()
                if acct.spec.provider == provider
            }
    usage = lease_usage(engine.leases_locked(), now, exclude_lease=exclude_lease)
    return PoolSnapshot(
        now=now,
        accounts=tuple(a.spec for a in engine.accounts.values()),
        snapshots=snapshots,
        active_load=usage.load,
        active_leases_by_account=usage.by_account,
        active_leases_by_client=usage.by_client,
        clients=engine.cfg.client_specs,
    )


def lease_room_locked(
    engine: PoolEngine, key: tuple[str, str], aid: str, now: float
) -> tuple[bool, bool]:
    """Return whether the client and the account have room for the lease `key`."""
    others = lease_usage(engine.leases_locked(), now, exclude_lease=key)
    return room_beside_locked(
        engine, key[0], aid, (others.by_account, others.by_client)
    )


def room_beside_locked(
    engine: PoolEngine,
    client_name: str,
    aid: str,
    others: tuple[Mapping[str, int], Mapping[str, int]],
) -> tuple[bool, bool]:
    """Return whether the client and the account have room beside `others`.

    `others` counts the other live leases by account and by client.
    """
    by_acct, by_cli = others
    client, acct = engine.clients_by_name.get(client_name), engine.accounts.get(aid)
    return (
        client is not None
        and _below(by_cli.get(client_name, 0), client.spec.max_concurrent_leases),
        acct is not None
        and _below(by_acct.get(aid, 0), acct.spec.max_concurrent_leases),
    )


def _below(count: int, limit: int | None) -> bool:
    return limit is None or count < limit


def live_lease_locked(
    engine: PoolEngine, key: tuple[str, str], epoch: int, now: float
) -> HeldLease | None:
    """Return the lease `epoch` of `key`. End the lease it holds if that expired."""
    held = engine.held.get(key)
    if held is not None and held.lease.expires_at <= now:
        engine.end_lease_locked(held.lease)
        return None
    return held if held is not None and held.lease.lease_epoch == epoch else None


def renew_lease_locked(engine: PoolEngine, held: HeldLease, now: float) -> bool:
    """Renew the lease, or end it and return False if it is over."""
    lease = held.lease
    visit = Visit(lease.lease_epoch, now)
    standing = engine.lease_core.renew(lease.key, visit, now + engine.cfg.lease_ttl_s)
    if standing.over:
        engine.held.pop(lease.key, None)
        return False
    if standing.kind == "goes":
        engine.update_lease_locked(held, replace(lease, expires_at=standing.until))
    return True


def record_switch_locked(
    engine: PoolEngine,
    now: float,
    sw: ForcedSwitch,
    lease: Lease,
    log_id: int | None,
) -> list[PoolEvent]:
    """Queue a proven forced switch for log flush and return its subscriber event."""
    if log_id is None:
        return []
    record = build_forced_switch_event(now, sw, lease)
    line = engine.event_log.queue_confirmed(
        record, log_id, _log_acker_locked(engine), ready=False
    )
    engine.lease_core.pending_logs[log_id] = line
    engine.lease_core.track_log(log_id, sw if engine.subscribers else None)
    return [sw]


def end_matching_locked(
    engine: PoolEngine,
    pred: Callable[[Lease], bool],
    reason: ForcedSwitchReason,
    now: float,
    events: list[PoolEvent],
) -> list[ForcedSwitch]:
    """End matching leases and announce their switches."""
    switches: list[ForcedSwitch] = []
    for held in [held for held in engine.held.values() if pred(held.lease)]:
        ls = held.lease
        log_id = engine.end_lease_locked(ls, reason)
        sw = ForcedSwitch(*ls.key, ls.lease_epoch, ls.account_id, reason)
        switches.append(sw)
        events += record_switch_locked(engine, now, sw, ls, log_id)
    return switches


def revoke_matching(
    engine: PoolEngine,
    pred: Callable[[Lease], bool],
    reason: ForcedSwitchReason,
) -> tuple[int, int]:
    """End matching leases, close proxy tunnels, save, and emit restart events."""
    closed: list[int] = []
    token = _WAKE_CLOSED.set((engine, closed))
    try:
        with engine.changing() as events:
            switches = end_matching_locked(engine, pred, reason, engine.now(), events)
    finally:
        _WAKE_CLOSED.reset(token)
    return len(switches), closed[0] if closed else 0


def prune_and_check_switches(engine: PoolEngine) -> None:
    """End expired leases, close their proxy tunnels, and emit switches."""
    with engine.changing(background=True) as events:
        now = engine.now()
        for lease in engine.leases_locked():
            if lease.expires_at <= now:
                engine.end_lease_locked(lease)
        collect_forced_locked(engine, now, events)
        engine.lease_core.forget_ended(now - DAY_S)


def lost_reason_locked(
    engine: PoolEngine, held: HeldLease
) -> ForcedSwitchReason | None:
    """Return why the config no longer allows the lease, or None if it does.

    An account with a new home counts as removed.
    """
    lease = held.lease
    client = engine.clients_by_name.get(lease.client_name)
    acct = engine.accounts.get(lease.account_id)
    return lost_reason(
        lease,
        client.spec if client is not None else None,
        acct.spec if acct is not None and acct.home == held.home else None,
    )


def lease_use_locked(
    engine: PoolEngine, held: HeldLease, now: float
) -> Standing | None:
    """Return the standing of a lease that may use its account now, else None.

    A lease in its grace period may still use an account that is disabled
    or out of scope.
    """
    lease = held.lease
    visit = Visit(lease.lease_epoch, now)
    standing = engine.lease_core.serve(lease.key, visit)
    lost = lost_reason_locked(engine, held)
    if standing.over or (lost and lost not in ROUTINE_SWITCH_REASONS):
        return None
    spec = engine.accounts[lease.account_id].spec
    family = resolve_quota_family(spec.provider, lease.model)
    judged = evaluate_account(spec, engine.snapshots.get(spec.id), family, now)
    return None if judged.failure else standing


def find_switches_locked(
    engine: PoolEngine, group: Sequence[HeldLease], pool: PoolSnapshot
) -> dict[tuple[str, str], ForcedSwitch]:
    """Return the switches that the leases of `group` need now."""
    found: dict[tuple[str, str], ForcedSwitch] = {}
    can_start: CanStart = {}
    start_snapshots = (
        pool.snapshots.for_use_view()
        if isinstance(pool.snapshots, _SwitchSnapshots)
        else _SwitchSnapshots(engine.snapshots, include_cooldowns=True)
    )
    start_pool = replace(pool, snapshots=start_snapshots)
    for held in group:
        lease = held.lease
        if lease.expires_at <= pool.now:
            continue
        lost = lost_reason_locked(engine, held)
        sw = forced_switch(lease, lost, pool, can_start, start_pool=start_pool)
        leave_by = engine.lease_core.records[lease.key].leave_by
        if sw is None and leave_by is not None:
            reason = held.reason or "scope_changed"
            sw = ForcedSwitch(
                *lease.key, lease.lease_epoch, lease.account_id, reason, None
            )
        if sw is not None:
            found[lease.key] = sw
    return found


def apply_switch_locked(
    engine: PoolEngine, held: HeldLease, sw: ForcedSwitch, now: float
) -> tuple[ForcedSwitch, list[PoolEvent]]:
    """Apply `sw` through the proven core; return resolved switch and events."""
    lease, grace = held.lease, engine.cfg.switch_grace_s
    key = lease.key
    before_leave_by = engine.lease_core.records[key].leave_by
    ask = SwitchAsk(sw.reason, grace)
    out = engine.lease_core.switch(key, Visit(lease.lease_epoch, now), ask)
    if out.over:
        engine.held.pop(key, None)
    else:
        after_leave_by = engine.lease_core.records[key].leave_by
        if (
            after_leave_by is not None
            and grace > 0
            and sw.reason in ROUTINE_SWITCH_REASONS
            and held.reason != sw.reason
        ):
            held.reason = sw.reason
            engine.lease_core.dirty.add(key)
        if after_leave_by != before_leave_by:
            engine.wake_loop()
    resolved = replace(sw, deadline_at=out.deadline_at)
    events = record_switch_locked(engine, now, resolved, lease, out.log_id)
    return resolved, events


def collect_forced_locked(
    engine: PoolEngine, now: float, events: list[PoolEvent]
) -> tuple[ForcedSwitch, ...]:
    """Evaluate forced switches, enforce grace deadlines, and deduplicate events."""
    if not engine.held:
        engine.snapshots.check()
        return ()
    now = max(now, engine.now())
    group = list(engine.held.values())
    pool = snapshot_locked(engine, now, lazy=True)
    found = find_switches_locked(engine, group, pool)
    switches: list[ForcedSwitch] = []
    for held in group:
        if (sw := found.get(held.lease.key)) is not None:
            sw, sw_events = apply_switch_locked(engine, held, sw, now)
            switches.append(sw)
            events.extend(sw_events)
    return tuple(switches)


def wake_tunnels(engine: PoolEngine) -> int:
    """Make tunnels of leases with proven wake obligations recheck them.

    A tunnel closes if its lease has ended. Return how many tunnels there were.
    """
    closed = 0
    with engine.wake_lock:
        with engine.lock:
            wakes = engine.lease_core.pending_wakes()
            waker = engine.tunnel_waker
            woken_logs = engine.lease_core.wake_only_logs()
        for wake in wakes:
            if waker is not None:
                closed += waker.wake_lease(
                    wake.client_name, wake.lease_id, wake.lease_epoch
                )
            with engine.lock:
                engine.lease_core.ack_wake(
                    (wake.client_name, wake.lease_id), wake.lease_epoch, wake.ver
                )
        if woken_logs:
            with engine.lock:
                engine.lease_core.finish_wake_logs(woken_logs)
            engine.event_log.mark_ready(woken_logs)
    if (
        (watch := _WAKE_CLOSED.get()) is not None
        and watch[0] is engine
        and not watch[1]
    ):
        watch[1].append(closed)
    return closed


def flush_events(engine: PoolEngine) -> None:
    """Flush queued event rows and proven forced-switch logs, confirming on success."""
    with engine.lock:
        ready = (
            engine.lease_core.drain_tracked_logs()
            if not engine.lease_core.pending_wakes()
            else ()
        )
    engine.event_log.mark_ready(ready)
    engine.event_log.flush()


def dispatch_events(engine: PoolEngine, events: Sequence[PoolEvent]) -> list[bool]:
    """Send `events` to every subscriber and flush the event log."""
    with engine.lock:
        subs = list(engine.subscribers) if events else []
    delivered: list[bool] = []
    for event in events:
        sent = False
        for cb in subs:
            try:
                if cb(event) is True:
                    sent = True
            except Exception:
                _logger.exception("pool event subscriber failed")
        delivered.append(sent)
    if events:
        with engine.lock:
            ready = engine.lease_core.take_dispatched_logs(events)
        engine.event_log.mark_ready(ready)
    engine.event_log.flush()
    return delivered
