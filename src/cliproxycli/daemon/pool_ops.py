"""Release, report, and credential refresh ops."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Literal, NamedTuple

from cliproxycli.daemon.lease_core import HeldLease
from cliproxycli.daemon.pool_state import (
    AccountRead,
    IssueFailure,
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


class RefreshOutcome(NamedTuple):
    """Completed credential issue waiting to be applied on the caller thread."""

    read: AccountRead
    issued: AccountRead
    cred: IssuedCredential | IssueFailure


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


def _refresh_due_state_locked(
    engine: PoolEngine,
    held: HeldLease,
    now: float,
    backoff_until: dict[str, tuple[int, float]] | None,
) -> float | None:
    aid = held.lease.account_id
    version = engine.login_versions.get(aid, 0)
    if backoff_until is not None:
        cached = backoff_until.get(aid)
        if cached is not None and cached[0] == version and cached[1] > now:
            return cached[1]
    due = refresh_due_locked(engine, held, now, horizon=now)
    if due is not None and backoff_until is not None:
        if due > now:
            backoff_until[aid] = (version, due)
        else:
            backoff_until.pop(aid, None)
    return due


def take_due_credentials(
    engine: PoolEngine,
    now: float,
    limit: int | None = None,
    *,
    skip: Collection[str] = (),
    backoff_until: dict[str, tuple[int, float]] | None = None,
) -> list[AccountRead]:
    """Take up to `limit` due credential reads for live leases without ticket churn."""
    if limit is not None and limit <= 0:
        return []
    with engine.lock:
        now = max(now, engine.now())
        due_reads: list[AccountRead] = []
        seen: set[str] = set()
        for held in engine.held.values():
            aid = held.lease.account_id
            if aid in seen or aid in skip:
                continue
            due = _refresh_due_state_locked(engine, held, now, backoff_until)
            if due is None:
                continue
            seen.add(aid)
            if due <= now:
                due_reads.append(engine.account_read_locked(aid))
                if limit is not None and len(due_reads) >= limit:
                    break
    return due_reads


def is_credential_refresh_due(
    engine: PoolEngine,
    account_id: str,
    now: float,
    *,
    backoff_until: dict[str, tuple[int, float]] | None = None,
) -> bool:
    """Return whether any live lease on `account_id` currently needs a refresh."""
    with engine.lock:
        now = max(now, engine.now())
        return any(
            held.lease.account_id == account_id
            and (due := _refresh_due_state_locked(engine, held, now, backoff_until))
            is not None
            and due <= now
            for held in engine.held.values()
        )


def issue_credential_refresh(engine: PoolEngine, read: AccountRead) -> RefreshOutcome:
    """Issue credentials for `read` without holding the pool lock."""
    started = read.begin(engine)
    try:
        issued, cred = read.issue(engine, LeaseContext())
    except OSError as err:
        if not is_local_resource_error(err):
            raise
        issued, cred = started, "error"
    return RefreshOutcome(read, issued, cred)


def refresh_due_credentials(engine: PoolEngine, now: float) -> None:
    """Refresh each due account once for all active leases."""
    for read in take_due_credentials(engine, now):
        apply_credential_refresh(engine, issue_credential_refresh(engine, read))


def refresh_account(engine: PoolEngine, account_id: str) -> UsageSnapshot:
    """Publish the forced usage read and the verified login together."""
    with engine.lock:
        read = engine.account_read_locked(account_id)
    usage = read.adapter.read_usage(force=True)
    if usage.shut_out:
        record_poll(engine, read, usage, engine.now())
        stored = None
    else:
        stored = apply_credential_refresh(
            engine, issue_credential_refresh(engine, read), usage
        )
    if stored is None:
        raise RuntimeError(f"credential refresh failed for account {account_id!r}")
    if stored.provider == "claude" and stored.health in ("healthy", "rate_limited"):
        engine.reset_credits.refresh_claude_account(engine, account_id, force=True)
    return stored


def apply_credential_refresh(
    engine: PoolEngine,
    outcome: RefreshOutcome,
    usage: UsageSnapshot | None = None,
) -> UsageSnapshot | None:
    """Commit a completed credential refresh outcome onto `engine`."""
    read, issued, cred = outcome
    aid = read.adapter.account_id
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
