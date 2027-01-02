"""Lease sync by signed `lease_token`, and proxy lease lookup, for `PoolEngine`."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from typing import TYPE_CHECKING

from cliproxycli.daemon.lease_core import HeldLease
from cliproxycli.daemon.pool_state import (
    AccountRead,
    IssueFailure,
    cache_access_token_locked,
    has_fresh_cached_token_locked,
    refresh_due_locked,
)
from cliproxycli.daemon.pool_switches import (
    apply_switch_locked,
    find_switches_locked,
    lease_use_locked,
    live_lease_locked,
    record_switch_locked,
    renew_lease_locked,
    room_beside_locked,
    snapshot_locked,
)
from cliproxycli.daemon.types import PoolEvent, SyncEntry, SyncItem
from cliproxycli.model import ForcedSwitch, ForcedSwitchReason, Lease
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.types import (
    ProxyLeaseContext,
    ProxyLeaseLookup,
    ProxyLeaseRecovering,
)
from cliproxycli.tokens import verify_lease_token

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_WARMS_AT_ONCE = 4


def sync_leases(
    engine: PoolEngine, client_name: str, items: Sequence[SyncItem]
) -> list[SyncEntry]:
    """Renew the leases of signed `lease_token`s and evaluate their switches."""
    cold: dict[str, AccountRead] = {}
    with engine.changing() as events:
        now = engine.now()
        entries = [_find_locked(engine, client_name, item, now) for item in items]
        _settle_locked(engine, entries, now, events)
        for lease in _good_leases(entries):
            aid = lease.account_id
            if not has_fresh_cached_token_locked(engine, aid, now):
                cold[aid] = engine.account_read_locked(aid)
    if cold:
        _warm_proxy_tokens(engine, list(cold.values()))
        with engine.changing() as events:
            now = engine.now()
            _settle_locked(engine, entries, now, events, warmed=True)
    with engine.lock:
        now = engine.now()
        seen: set[str] = set()
        wake = False
        for lease in _good_leases(entries):
            held = engine.held.get(lease.key)
            if held is None:
                continue
            aid = held.lease.account_id
            if aid in seen:
                continue
            due = refresh_due_locked(engine, held, now, horizon=now)
            if due is not None:
                seen.add(aid)
                if due <= now:
                    wake = True
        engine.snapshots.check()
    if wake:
        engine.wake_loop()
    return entries


def _good_leases(entries: Sequence[SyncEntry]) -> list[Lease]:
    return [e.lease for e in entries if e.status == "ok" and e.lease is not None]


def _find_locked(
    engine: PoolEngine, client_name: str, item: SyncItem, now: float
) -> SyncEntry:
    """Find the live lease of `item` and take in the facts that the runner sent."""
    try:
        owner, lease_id, epoch = verify_lease_token(
            engine.signing_key, item.lease_token
        )
    except ValueError as err:
        return SyncEntry("invalid", error=str(err))
    if owner != client_name:
        return SyncEntry("invalid", error="lease_token client mismatch")
    held = live_lease_locked(engine, (client_name, lease_id), epoch, now)
    if held is None:
        return SyncEntry("stale", lease_id, epoch)
    lease = replace(
        held.lease,
        model=held.lease.model if item.model is None else item.model,
        cwd=held.lease.cwd if item.cwd is None else item.cwd,
    )
    engine.update_lease_locked(held, lease)
    return SyncEntry("ok", lease_id, epoch, lease)


def _settle_locked(
    engine: PoolEngine,
    entries: list[SyncEntry],
    now: float,
    events: list[PoolEvent],
    *,
    warmed: bool = False,
) -> None:
    """Renew the lease of each good entry, or move it off its account.

    Once its account is `warmed`, a proxy lease stays only if a token is there.
    """
    group: dict[int, HeldLease] = {}
    for idx, entry in enumerate(entries):
        if entry.status == "ok" and (lease := entry.lease) is not None:
            held = live_lease_locked(engine, lease.key, lease.lease_epoch, now)
            entries[idx] = replace(entry, status="stale", lease=None)
            if held is not None:
                group[idx] = held
    pool = snapshot_locked(engine, now, lazy=True)
    found = find_switches_locked(engine, list(group.values()), pool)
    by_acct = Counter(pool.active_leases_by_account)
    by_client = Counter(pool.active_leases_by_client)
    for idx, held in group.items():
        lease = held.lease
        key, epoch, aid = lease.key, lease.lease_epoch, lease.account_id
        if engine.held.get(key) is not held:
            continue
        by_acct[aid] -= 1
        by_client[lease.client_name] -= 1
        room = room_beside_locked(engine, key[0], aid, (by_acct, by_client))
        if key in found:
            sw, sw_events = _leave_locked(engine, held, found[key], now)
        elif not all(room):
            log_id = engine.end_lease_locked(lease, "scope_changed")
            sw = ForcedSwitch(*key, epoch, aid, "scope_changed")
            sw_events = record_switch_locked(engine, now, sw, lease, log_id)
        elif warmed and not has_fresh_cached_token_locked(engine, aid, now):
            sw, sw_events = _leave_locked(engine, held, "credential_expiring", now)
        else:
            sw, sw_events = None, []
        if sw is not None:
            events.extend(sw_events)
            entries[idx] = SyncEntry(
                "restart_required", lease.lease_id, epoch, lease, sw
            )
        elif renew_lease_locked(engine, held, now):
            entries[idx] = SyncEntry("ok", lease.lease_id, epoch, held.lease)
        if key in engine.held:
            by_acct[aid] += 1
            by_client[lease.client_name] += 1


def _leave_locked(
    engine: PoolEngine,
    held: HeldLease,
    reason: ForcedSwitchReason | None,
    now: float,
) -> tuple[ForcedSwitch | None, list[PoolEvent]]:
    """Move the lease off its account for `reason` or active switch grace."""
    lease = held.lease
    if reason == "client_revoked":
        log_id = engine.end_lease_locked(lease, "client_revoked")
        sw = ForcedSwitch(*lease.key, lease.lease_epoch, lease.account_id, reason)
        return sw, record_switch_locked(engine, now, sw, lease, log_id)
    return apply_switch_locked(engine, held, reason, now)


def _apply_warmed_token(
    engine: PoolEngine,
    read: AccountRead,
    cred: IssuedCredential | IssueFailure,
) -> None:
    if isinstance(cred, str):
        read.mark_failure(engine, cred)
    else:
        with engine.lock:
            if read.current_locked(engine):
                cache_access_token_locked(engine, cred, read.ticket)


def _warm_proxy_tokens(engine: PoolEngine, reads: Sequence[AccountRead]) -> None:
    if len(reads) == 1:
        _apply_warmed_token(engine, *reads[0].issue(engine, LeaseContext()))
        return
    max_workers = min(_WARMS_AT_ONCE, len(reads))
    remaining = iter(reads)
    pending: set[Future[tuple[AccountRead, IssuedCredential | IssueFailure]]] = set()
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="cliproxycli-sync-warm",
    ) as pool:
        try:
            for read in itertools.islice(remaining, max_workers):
                pending.add(pool.submit(read.issue, engine, LeaseContext()))
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    issued, cred = future.result()
                    _apply_warmed_token(engine, issued, cred)
                for read in itertools.islice(remaining, max_workers - len(pending)):
                    pending.add(pool.submit(read.issue, engine, LeaseContext()))
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def resolve_proxy_lease(
    engine: PoolEngine, client_name: str, lease_id: str, lease_epoch: int
) -> ProxyLeaseLookup:
    """Resolve a verified proxy credential or report post-restart recovery."""
    with engine.lock:
        now = engine.now()
        held = engine.held.get((client_name, lease_id))
        if held is None or held.lease.lease_epoch != lease_epoch:
            return None
        lease = held.lease
        use = lease_use_locked(engine, held, now)
        if use is None:
            return None
        tok = engine.token_cache.get(lease.account_id)
        if tok is None:
            left = engine.cfg.recovery_window_s - (now - engine.started_at)
            return ProxyLeaseRecovering(left, lease.provider) if left > 0 else None
        if tok.expires_at is not None and tok.expires_at <= now:
            return None
        return ProxyLeaseContext(
            client_name=lease.client_name,
            lease_id=lease.lease_id,
            lease_epoch=lease.lease_epoch,
            provider=lease.provider,
            account_id=lease.account_id,
            access_token=tok.access_token,
            expires_at=use.until,
            chatgpt_account_id=tok.chatgpt_account_id,
            account_email=tok.email,
        )
