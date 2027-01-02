"""Polling/probe recording, status views, credential helpers, and config reload."""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, NamedTuple

from cliproxycli.config import AccountConfig, ClientConfig, Config
from cliproxycli.config_store import Commit, Notice
from cliproxycli.daemon.account_state import Look, Reach
from cliproxycli.daemon.lease_core import HeldLease
from cliproxycli.daemon.pool_switches import (
    collect_forced_locked,
    dispatch_events,
    end_matching_locked,
    lease_use_locked,
    wake_tunnels,
)
from cliproxycli.daemon.types import (
    AccountRuntimeStatus,
    CachedAccessToken,
    PoolEvent,
    PoolReloadResult,
    resolve_display_labels,
)
from cliproxycli.files import (
    create_file_if_absent,
    format_os_error,
    is_local_resource_error,
    read_regular_file,
)
from cliproxycli.model import UsageSnapshot, VisibilityScope
from cliproxycli.policy import lease_usage
from cliproxycli.providers import make_adapter
from cliproxycli.providers.agy import AGY_REFRESH_MARGIN_S
from cliproxycli.providers.base import (
    IssuedCredential,
    LeaseContext,
    ProviderAdapter,
    RefreshError,
)
from cliproxycli.tokens import client_with_key

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_LOG = logging.getLogger("cliproxycli.daemon.pool")

POOL_ID_FILENAME = "pool.id"


def _read_pool_id(path: str) -> str:
    raw, _ = read_regular_file(path, follow_symlinks=False, max_bytes=128)
    try:
        text = raw.decode("ascii").strip()
        parsed = uuid.UUID(text)
    except (UnicodeDecodeError, ValueError) as err:
        raise ValueError(f"invalid pool id in {path}") from err
    if str(parsed) != text:
        raise ValueError(f"invalid pool id in {path}")
    return text


def load_pool_id(state_dir: str | os.PathLike[str]) -> str:
    """Load or atomically create `<state_dir>/pool.id` with mode 0600."""
    base = os.path.expanduser(os.fspath(state_dir))
    os.makedirs(base, mode=0o700, exist_ok=True)
    path = os.path.join(base, POOL_ID_FILENAME)
    if os.path.lexists(path):
        return _read_pool_id(path)
    pool_id = str(uuid.uuid4())
    if create_file_if_absent(path, f"{pool_id}\n".encode("ascii"), fsync=True):
        return pool_id
    return _read_pool_id(path)


type IssueFailure = Literal["needs_login", "error"]


def _issue(
    adapter: ProviderAdapter, ctx: LeaseContext
) -> IssuedCredential | IssueFailure:
    aid = adapter.account_id
    try:
        return adapter.issue_credential(ctx)
    except LookupError as err:
        _LOG.warning("account %s: credential requires login (%s)", aid, err)
        return "needs_login"
    except RefreshError as err:
        _LOG.warning("account %s: credential refresh failed (%s)", aid, err)
        return "needs_login" if err.needs_login else "error"
    except (OSError, ValueError, RuntimeError) as err:
        _LOG.warning(
            "account %s: credential issue failed (%s)", aid, format_os_error(err)
        )
        if (
            isinstance(err, OSError)
            and err.errno is not None
            and is_local_resource_error(err)
        ):
            raise OSError(err.errno, os.strerror(err.errno)) from None
        return "error"


@dataclass(frozen=True, slots=True)
class AccountRead:
    """One provider operation bound to the login current when it began."""

    adapter: ProviderAdapter
    version: int
    ticket: str

    def current_locked(self, engine: PoolEngine) -> bool:
        return engine.login_versions.get(self.adapter.account_id) == self.version

    def begin(self, engine: PoolEngine) -> AccountRead:
        """Return this operation as one that begins now."""
        return replace(self, ticket=engine.snapshots.ticket())

    def issue(
        self,
        engine: PoolEngine,
        ctx: LeaseContext,
        *,
        catch_resource_error: bool = False,
    ) -> tuple[AccountRead, IssuedCredential | IssueFailure]:
        """Issue a credential, with the operation that began at its turn."""
        turns = [self.begin(engine)]
        ctx = replace(ctx, on_turn=lambda: turns.append(self.begin(engine)))
        try:
            cred = _issue(self.adapter, ctx)
        except OSError as err:
            if not catch_resource_error or not is_local_resource_error(err):
                raise
            cred = "error"
        return turns[-1], cred

    def mark_failure(self, engine: PoolEngine, health: IssueFailure) -> bool:
        aid, now = self.adapter.account_id, engine.now()
        failure = UsageSnapshot(aid, self.adapter.provider, health, now)
        with engine.changing(background=True) as events:
            if not self.current_locked(engine):
                return False
            learn_locked(engine, self, failure)
            collect_forced_locked(engine, now, events)
        return True


def learn_locked(
    engine: PoolEngine,
    read: AccountRead,
    snap: UsageSnapshot,
    look: Look | None = None,
) -> UsageSnapshot:
    """Take in the answer to `read`, which looked at `look`."""
    engine.snapshots.learn(snap, read.ticket, look)
    known = engine.snapshots[snap.account_id]
    if known.health == "needs_login":
        engine.token_cache.pop(snap.account_id, None)
    return known


def _same_held_token(held: CachedAccessToken | None, cred: IssuedCredential) -> bool:
    if held is None or held.access_token != cred.access_token:
        return False
    if held.expires_at is None:
        return cred.expires_at is None
    return cred.expires_at is not None and cred.expires_at >= held.expires_at


def cache_access_token_locked(
    engine: PoolEngine, cred: IssuedCredential, ticket: str
) -> str | None:
    """Offer the token of `cred`, and return its held stamp if the pool holds it."""
    if not cred.access_token:
        return None
    aid = cred.account_id
    held = engine.token_cache.get(aid)
    same = _same_held_token(held, cred)
    stamp = engine.snapshots.offer_token(aid, ticket, same=same)
    if stamp is None:
        if same and held is not None and engine.snapshots.holds_token(aid, held.ticket):
            return held.ticket
        return None
    if not engine.snapshots.holds_token(aid, stamp):
        return None
    engine.token_cache[cred.account_id] = CachedAccessToken(
        access_token=cred.access_token,
        provider=cred.provider,
        expires_at=cred.expires_at,
        email=cred.email,
        chatgpt_account_id=cred.chatgpt_account_id,
        ticket=stamp,
    )
    return stamp


def has_fresh_cached_token_locked(engine: PoolEngine, aid: str, now: float) -> bool:
    tok = engine.token_cache.get(aid)
    return tok is not None and (tok.expires_at is None or tok.expires_at > now)


def record_poll(
    engine: PoolEngine,
    read: AccountRead,
    snap: UsageSnapshot | None,
    now: float,
    *,
    reach: Reach = "windows",
) -> UsageSnapshot | None:
    """Publish a usage poll for the original login."""
    with engine.changing(background=True) as events:
        if not read.current_locked(engine):
            return None
        stored = store_poll_locked(engine, read, snap, reach)
        collect_forced_locked(engine, now, events)
    return stored


def store_poll_locked(
    engine: PoolEngine,
    read: AccountRead,
    snap: UsageSnapshot | None,
    reach: Reach = "windows",
) -> UsageSnapshot:
    aid = read.adapter.account_id
    known = (
        engine.snapshots[aid]
        if snap is None
        else learn_locked(engine, read, snap, Look(reach))
    )
    worked = snap is not None and snap.health == "healthy"
    engine.snapshots.tried(aid, read.ticket, "poll", worked=worked)
    if worked and reach == "account":
        engine.snapshots.tried(aid, read.ticket, "login", worked=True)
    return known


def record_probe(
    engine: PoolEngine,
    read: AccountRead,
    snap: UsageSnapshot | None,
    now: float,
    look: Look | None = None,
) -> None:
    """Take in a probe answer and emit any newly triggered switches."""
    if snap is None:
        return
    account_id = read.adapter.account_id
    with engine.changing(background=True) as events:
        if not read.current_locked(engine):
            return
        learn_locked(engine, read, snap, look)
        wins = snap.windows
        has_data = bool(wins.five_hour or wins.seven_day or snap.families)
        if (
            has_data
            and snap.health == "healthy"
            and not snap.family_limited_until
            and snap.provider in ("codex", "agy")
            and snap.read_at is not None
        ):
            engine.snapshots.tried(account_id, read.ticket, "poll", worked=True)
        collect_forced_locked(engine, now, events)


def _build_statuses_locked(
    engine: PoolEngine, now: float, accts: list[AccountConfig]
) -> list[AccountRuntimeStatus]:
    usage = lease_usage(engine.leases_locked(), now)
    metas = {a.spec.id: engine.adapters[a.spec.id].metadata() for a in accts}
    labels = resolve_display_labels(accts, metas, engine.cfg.email_slugs)
    return [
        AccountRuntimeStatus(
            spec=a.spec,
            snapshot=engine.snapshots[a.spec.id],
            active_load=usage.load.get(a.spec.id, 0.0),
            active_leases=usage.by_account.get(a.spec.id, 0),
            cooldown_until=engine.snapshots.cooldown_until(a.spec.id),
            meta=metas[a.spec.id],
            display_label=labels[a.spec.id],
        )
        for a in accts
    ]


def build_account_statuses(engine: PoolEngine) -> list[AccountRuntimeStatus]:
    """Return per-account status, load, cooldown, metadata, and display labels."""
    now = engine.now()
    with engine.lock:
        return _build_statuses_locked(engine, now, list(engine.accounts.values()))


def visible_accounts_locked(
    engine: PoolEngine, client_name: str, client_key: str
) -> tuple[list[AccountConfig], VisibilityScope] | None:
    """Return visible accounts and scope, or None if `client_key` is wrong."""
    client = client_with_key(engine.clients, client_name, client_key)
    if client is None:
        return None
    all_accounts = list(engine.accounts.values())
    visible = [a for a in all_accounts if client.spec.may_see(a.spec)]
    scope = client.spec.visibility_scope(a.spec for a in all_accounts)
    return visible, scope


def build_scoped_account_statuses(
    engine: PoolEngine, client_name: str, client_key: str
) -> tuple[list[AccountRuntimeStatus], VisibilityScope] | None:
    """Verify `client_key` and return visible account statuses and visibility scope."""
    now = engine.now()
    with engine.lock:
        scoped = visible_accounts_locked(engine, client_name, client_key)
        if scoped is None:
            return None
        accts, scope = scoped
        return _build_statuses_locked(engine, now, accts), scope


def next_wake_time(engine: PoolEngine, now: float, probe_due: float | None) -> float:
    """Compute earliest future timestamp when the background loop needs to wake."""
    with engine.lock:
        checked_at = max(now, engine.now())
        earliest = now + engine.cfg.poll_interval_s
        if probe_due is not None:
            earliest = min(earliest, probe_due)
        ttl = engine.cfg.usage_ttl_s
        for aid, acct in engine.accounts.items():
            if not acct.spec.disabled:
                earliest = min(earliest, engine.snapshots.poll_due(aid, ttl))
        seen_refresh: set[str] = set()
        for key, held in engine.held.items():
            lease = held.lease
            if lease.expires_at > now:
                earliest = min(earliest, lease.expires_at)
            leave_by = engine.lease_core.records[key].leave_by_s
            if leave_by is not None:
                earliest = min(earliest, leave_by)
            if lease.account_id in seen_refresh:
                continue
            if (
                refresh := refresh_due_locked(
                    engine, held, checked_at, horizon=earliest, inclusive=False
                )
            ) is not None:
                seen_refresh.add(lease.account_id)
                if refresh > now:
                    earliest = min(earliest, refresh)
        engine.snapshots.check()
        hist_cfg = engine.cfg.history
        has_accounts = bool(engine.accounts)
    if hist_cfg.enabled and has_accounts:
        hist_due = engine.quota_history.next_due_at(now, hist_cfg)
        if hist_due is not None:
            earliest = min(
                earliest, hist_due if hist_due > now else now + hist_cfg.interval_s
            )
    return earliest


def refresh_due_locked(
    engine: PoolEngine,
    held: HeldLease,
    now: float,
    *,
    horizon: float | None = None,
    inclusive: bool = True,
) -> float | None:
    """Return when to refresh the account login for a lease, or None if never.

    When `horizon` is set, return None without querying account state if the
    in-memory expiry lower bound cannot meet it (`due > horizon` when
    `inclusive`, else `due >= horizon`).
    """
    due = proxy_token_due_locked(engine, held.lease.account_id)
    if due is None or (
        horizon is not None and (due > horizon if inclusive else due >= horizon)
    ):
        engine.snapshots.check()
        return None
    aid = held.lease.account_id
    snap = engine.snapshots.get(aid)
    if snap is None:
        engine.snapshots.check()
        return None
    if snap.shut_out or lease_use_locked(engine, held, now, snapshot=snap) is None:
        return None
    return max(due, engine.snapshots.login_due(aid))


def proxy_token_due_locked(engine: PoolEngine, aid: str) -> float | None:
    """Return when the token held for the proxy is due, or None if it never expires."""
    cached = engine.token_cache.get(aid)
    if cached is None:
        return 0.0
    if cached.expires_at is None:
        return None
    if cached.provider == "agy":
        margin = min(engine.cfg.refresh_margin_s, AGY_REFRESH_MARGIN_S)
        return cached.expires_at - margin
    return cached.expires_at - engine.cfg.refresh_margin_s


class AccountsDiff(NamedTuple):
    """Accounts of a new config, and the adapters it needs built."""

    accounts: dict[str, AccountConfig]
    built: dict[str, ProviderAdapter]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    updated: tuple[str, ...]


def diff_accounts(
    engine: PoolEngine, old: dict[str, AccountConfig], new_cfg: Config
) -> AccountsDiff:
    """Compare `old` with the accounts of `new_cfg` and build missing adapters."""
    new_map = {a.spec.id: a for a in new_cfg.accounts}
    added: list[str] = []
    updated: list[str] = []
    removed = tuple(aid for aid in old if aid not in new_map)
    built: dict[str, ProviderAdapter] = {}
    for aid, acct in new_map.items():
        prev = old.get(aid)
        if (
            prev is None
            or prev.spec.provider != acct.spec.provider
            or prev.home != acct.home
        ):
            built[aid] = make_adapter(
                acct, new_cfg, commands=engine.commands, clock=engine.clock
            )
            (added if prev is None else updated).append(aid)
        elif prev.spec != acct.spec:
            updated.append(aid)
    return AccountsDiff(new_map, built, tuple(added), removed, tuple(updated))


def install_config_locked(
    engine: PoolEngine, new_cfg: Config, diff: AccountsDiff
) -> None:
    """Atomically commit `new_cfg` and pre-built adapters under `engine.lock`."""
    new_map, built, _, removed, _ = diff
    for aid in removed:
        engine.adapters.pop(aid, None)
        engine.login_versions.pop(aid, None)
        engine.snapshots.pop(aid, None)
        engine.token_cache.pop(aid, None)
    for aid, acct in new_map.items():
        if aid in built:
            engine.adapters[aid] = built[aid]
            engine.snapshots[aid] = UsageSnapshot(aid, acct.spec.provider, "unknown")
            engine.token_cache.pop(aid, None)
            engine.new_login_locked(aid)
        else:
            engine.adapters[aid].update_config(new_cfg)
    engine.accounts = new_map
    engine.clients = new_cfg.clients
    engine.clients_by_name = {c.name: c for c in new_cfg.clients}
    engine.cfg = new_cfg


def _changed_clients(
    old: dict[str, ClientConfig], new: dict[str, ClientConfig]
) -> list[str]:
    return [
        name
        for name, was in old.items()
        if (now := new.get(name)) is None
        or now.key != was.key
        or (now.role == "usage" and was.role != "usage")
    ]


def prepare_config(engine: PoolEngine, new_cfg: Config) -> Commit[PoolReloadResult]:
    """Build what `new_cfg` needs; the returned commit puts it into effect."""
    with engine.lock:
        old_cfg = engine.cfg
        old_accounts = engine.accounts
        old_clients = engine.clients_by_name
    diff = diff_accounts(engine, old_accounts, new_cfg)

    def commit(done: ExitStack, notices: list[Notice]) -> PoolReloadResult:
        with engine.lock:
            now = engine.now()
            listeners = tuple(engine.config_listeners)
            install_config_locked(engine, new_cfg, diff)
            revoked = _changed_clients(old_clients, engine.clients_by_name)
            engine.client_epoch_floor = {
                name: (
                    engine.lease_core.last
                    if name in revoked or name not in old_clients
                    else engine.client_epoch_floor.get(name, 0)
                )
                for name in engine.clients_by_name
            }
            events: list[PoolEvent] = []
            done.callback(finish)
            notices.extend(
                partial(callback, old_cfg, new_cfg) for callback in listeners
            )
            notices.append(partial(dispatch_events, engine, events))
            revoked_switches = end_matching_locked(
                engine,
                lambda ls: ls.client_name in revoked,
                "client_revoked",
                now,
                events,
            )
            switches = collect_forced_locked(engine, now, events)
        return PoolReloadResult(*diff[2:], (*revoked_switches, *switches))

    def finish() -> None:
        try:
            wake_tunnels(engine)
            engine.reset_credits.on_config_changed(engine)
        finally:
            engine.wake_loop()
            engine.save_leases()

    return commit
