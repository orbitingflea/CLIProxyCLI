"""Release, report, and credential refresh ops."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from cliproxycli.daemon.pool_state import (
    AccountRead,
    cache_access_token_locked,
    learn_locked,
    proxy_token_due_locked,
    record_poll,
    refresh_due_locked,
    store_poll_locked,
)
from cliproxycli.daemon.pool_switches import (
    collect_forced_locked,
    live_lease_locked,
    lost_reason_locked,
)
from cliproxycli.daemon.types import (
    LeaseOpResult,
    LeaseReport,
    read_lease_report,
)
from cliproxycli.files import is_local_resource_error
from cliproxycli.model import UsageSnapshot
from cliproxycli.providers.base import IssuedCredential, LeaseContext

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine


def release_lease(
    engine: PoolEngine,
    client_name: str,
    lease_id: str,
    lease_epoch: int,
    report: LeaseReport | None = None,
) -> LeaseOpResult:
    """Release an active lease if `lease_epoch` matches; revoke its proxy tunnels."""
    key = (client_name, lease_id)
    with engine.changing() as events:
        now = engine.now()
        cur = live_lease_locked(engine, key, lease_epoch, now)
        if cur is None:
            status, epoch = _missed_locked(engine, key, lease_epoch)
            return LeaseOpResult(status, current_epoch=epoch)
        aid = cur.lease.account_id
        if (
            report is not None
            and aid in engine.snapshots
            and lost_reason_locked(engine, cur) is None
        ):
            learn_locked(
                engine,
                engine.account_read_locked(aid),
                read_lease_report(cur.lease, report, now),
            )
        engine.end_lease_locked(cur.lease)
        switches = collect_forced_locked(engine, now, events)
    return LeaseOpResult("released", aid, lease_epoch, switches)


def report_lease(
    engine: PoolEngine,
    client_name: str,
    lease_id: str,
    lease_epoch: int,
    data: LeaseReport,
) -> LeaseOpResult:
    """Absorb a runner report for an active lease, ignoring stale epochs."""
    key = (client_name, lease_id)
    with engine.changing() as events:
        now = engine.now()
        cur = live_lease_locked(engine, key, lease_epoch, now)
        if cur is None:
            status, epoch = _missed_locked(engine, key, lease_epoch)
            return LeaseOpResult(status, current_epoch=epoch)
        if lost_reason_locked(engine, cur) is not None:
            return LeaseOpResult("stale_ignored", current_epoch=lease_epoch)
        aid = cur.lease.account_id
        if aid in engine.snapshots:
            learn_locked(
                engine,
                engine.account_read_locked(aid),
                read_lease_report(cur.lease, data, now),
            )
        switches = collect_forced_locked(engine, now, events)
    return LeaseOpResult("accepted", aid, lease_epoch, switches)


def refresh_due_credentials(engine: PoolEngine, now: float) -> None:
    """Refresh each due account once for all active leases."""
    with engine.lock:
        now = max(now, engine.now())
        reads: dict[str, AccountRead] = {}
        for held in engine.held.values():
            aid = held.lease.account_id
            if aid in reads:
                continue
            due = refresh_due_locked(engine, held, now, horizon=now)
            if due is not None and due <= now:
                reads[aid] = engine.account_read_locked(aid)
    for read in reads.values():
        _refresh_credentials(engine, read)


def refresh_account(engine: PoolEngine, account_id: str) -> UsageSnapshot:
    """Publish the forced usage read and the verified login together."""
    with engine.lock:
        read = engine.account_read_locked(account_id)
    usage = read.adapter.read_usage(force=True)
    if usage.shut_out:
        record_poll(engine, read, usage, engine.now())
        stored = None
    else:
        stored = _refresh_credentials(engine, read, usage)
    if stored is None:
        raise RuntimeError(f"credential refresh failed for account {account_id!r}")
    if stored.provider == "claude" and stored.health in ("healthy", "rate_limited"):
        engine.reset_credits.refresh_claude_account(engine, account_id, force=True)
    return stored


def _refresh_credentials(
    engine: PoolEngine, read: AccountRead, usage: UsageSnapshot | None = None
) -> UsageSnapshot | None:
    aid = read.adapter.account_id
    started = read.begin(engine)
    try:
        issued, cred = read.issue(engine, LeaseContext())
    except OSError as err:
        if not is_local_resource_error(err):
            raise
        issued, cred = started, "error"
    if cred == "needs_login":
        issued.mark_failure(engine, cred)
        return None
    with engine.changing(background=True) as events:
        now = engine.now()
        if not read.current_locked(engine):
            return None
        if usage is not None:
            reach = "windows" if cred == "error" else "login"
            store_poll_locked(engine, read, usage, reach)
        stored = engine.snapshots[aid]
        if stored.shut_out:
            return None
        if isinstance(cred, IssuedCredential):
            if usage is not None:
                engine.new_login_locked(aid)
            cache_access_token_locked(engine, cred, issued.ticket)
        due = proxy_token_due_locked(engine, aid)
        worked = cred != "error" and (due is None or due >= now)
        engine.snapshots.tried(aid, issued.ticket, "login", worked=worked)
        collect_forced_locked(engine, now, events)
    if isinstance(cred, str):
        return None
    return stored


def _missed_locked(
    engine: PoolEngine, key: tuple[str, str], lease_epoch: int
) -> tuple[Literal["stale_ignored", "not_found"], int | None]:
    """Return why `lease_epoch` is not live, and the last epoch of the session."""
    record = engine.lease_core.records.get(key)
    if record is None:
        return "not_found", None
    known = lease_epoch <= record.epoch
    return "stale_ignored" if known else "not_found", record.epoch
