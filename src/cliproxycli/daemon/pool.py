"""Hot-reloading account pool engine with lease fencing and proxy resolution."""

from __future__ import annotations

import hmac
import logging
import sqlite3
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

from cliproxycli.config import (
    AccountConfig,
    ClientConfig,
    Config,
)
from cliproxycli.config_store import ConfigListener, ConfigStore
from cliproxycli.daemon import (
    pool_ops,
    pool_state,
    pool_switches,
)
from cliproxycli.daemon.account_state import AccountStates
from cliproxycli.daemon.events import EventLogger
from cliproxycli.daemon.lease_core import (
    LEASE_TABLE_FILENAME,
    HeldLease,
    LeaseCore,
    LeaseKey,
    LeaseTable,
    SavedSession,
)
from cliproxycli.daemon.loop import PoolLoop
from cliproxycli.daemon.pool_acquire import acquire_lease
from cliproxycli.daemon.pool_sync import (
    resolve_proxy_lease,
    sync_leases,
)
from cliproxycli.daemon.quota_history import QuotaHistoryStore
from cliproxycli.daemon.reset_credits import ResetCreditManager
from cliproxycli.daemon.types import (
    AccountRuntimeStatus,
    AcquireOutcome,
    CachedAccessToken,
    EventCallback,
    LeaseOpResult,
    LeaseReport,
    PoolEvent,
    PoolOptions,
    PoolReloadResult,
    SyncEntry,
    SyncItem,
    TunnelWaker,
)
from cliproxycli.model import (
    AcquireRequest,
    ForcedSwitchReason,
    Lease,
    PoolSnapshot,
    UsageSnapshot,
)
from cliproxycli.programs import ProgramError
from cliproxycli.providers.base import ProviderAdapter
from cliproxycli.proxy.limits import UpstreamObservation, cooldown_end
from cliproxycli.proxy.types import ProxyLeaseLookup
from cliproxycli.reset_credits import ConsumeResult
from cliproxycli.tokens import client_key_mark, load_signing_key, read_epoch_floor

_LOG = logging.getLogger("cliproxycli.daemon.pool")


class PoolEngine:
    """In-memory hot-reloading account pool, lease manager, and proxy resolver."""

    def __init__(
        self,
        config_source: Config | ConfigStore,
        *,
        options: PoolOptions | None = None,
    ) -> None:
        self._store = (
            config_source
            if isinstance(config_source, ConfigStore)
            else ConfigStore(None, config_source)
        )
        self.reload_lock = self._store.reload_lock
        self._prepare = partial(pool_state.prepare_config, self)
        with self._store.joining(self._prepare) as initial_cfg:
            self._build(initial_cfg, options or PoolOptions())

    def _build(self, initial_cfg: Config, options: PoolOptions) -> None:
        self.rng = options.rng
        self.commands = options.commands
        self.clock = options.clock
        self.started_at = options.clock()
        self.state_dir = initial_cfg.state_dir
        self.pool_id = pool_state.load_pool_id(self.state_dir)
        self.signing_key = (
            options.signing_key
            if options.signing_key is not None
            else load_signing_key(self.state_dir)
        )
        self._save_lock = threading.Lock()
        self.wake_lock = threading.Lock()
        self.lock = threading.Lock()
        self.cfg: Config = initial_cfg
        self._init_accounts()
        self.lease_core = LeaseCore(self.snapshots.program, self.clock)
        self._load_leases()
        self.clients: tuple[ClientConfig, ...] = ()
        self.clients_by_name: dict[str, ClientConfig] = {}
        self.client_epoch_floor: dict[str, int] = {}
        self.event_log = EventLogger(
            initial_cfg.state_dir, program=self.snapshots.program
        )
        self.quota_history = QuotaHistoryStore(initial_cfg.state_dir)
        self.reset_credits = ResetCreditManager(
            initial_cfg,
            clock=options.clock,
            send_override=options.claude_credit_sender,
        )
        self.tunnel_waker: TunnelWaker | None = None
        self.subscribers: list[EventCallback] = []
        self.config_listeners: list[ConfigListener] = []
        self._loop = PoolLoop(self)

        with self.changing() as events:
            diff = pool_state.diff_accounts(self, {}, initial_cfg)
            pool_state.install_config_locked(self, initial_cfg, diff)
            pool_switches.end_matching_locked(
                self,
                lambda ls: self.held[ls.key].client_mark
                not in (None, self._client_mark(ls)),
                "client_revoked",
                self.started_at,
                events,
            )
            pool_switches.collect_forced_locked(self, self.started_at, events)

    def _client_mark(self, lease: Lease) -> str:
        client = self.clients_by_name.get(lease.client_name)
        if client is None or client.role == "usage":
            return ""
        return client_key_mark(self.signing_key, client.key)

    def _load_leases(self) -> None:
        floor = read_epoch_floor(self.state_dir)
        path = self._lease_path = Path(self.state_dir) / LEASE_TABLE_FILENAME
        table: LeaseTable | None = None
        try:
            table = LeaseTable(path)
            with table.loading(self.clock()) as (saved, last):
                self.lease_core.start(
                    {key: session.record for key, session in saved.items()},
                    {
                        key: s.ended_at
                        for key, s in saved.items()
                        if s.ended_at is not None
                    },
                    max(last, floor),
                )
        except (sqlite3.Error, LookupError, TypeError, ValueError, ProgramError) as err:
            if table is not None:
                table.close()
            raise OSError(f"cannot read the saved leases in {path}: {err}") from err
        except BaseException:
            if table is not None:
                table.close()
            raise
        self.lease_table = table
        self.held = {key: s.held for key, s in saved.items() if s.held is not None}

    def _init_accounts(self) -> None:
        self.accounts: dict[str, AccountConfig] = {}
        self.adapters: dict[str, ProviderAdapter] = {}
        self.login_versions: dict[str, int] = {}
        self._login_version = 0
        self.snapshots = AccountStates(self.clock, lambda: self.cfg.max_age_s)
        self.token_cache: dict[str, CachedAccessToken] = {}

    @property
    def config(self) -> Config:
        """Current validated immutable `Config` snapshot."""
        with self.lock:
            return self.cfg

    @property
    def config_store(self) -> ConfigStore:
        """The `ConfigStore` that reloads this engine."""
        return self._store

    def now(self) -> float:
        """Current Unix timestamp from the configured clock."""
        return self.clock()

    def set_tunnel_waker(self, waker: TunnelWaker | None) -> None:
        """Set the proxy server that has the tunnels of the leases."""
        with self.lock:
            self.tunnel_waker = waker

    def wake_loop(self) -> None:
        """Wake the background pool loop thread."""
        self._loop.wake()

    def authenticate(self, bearer_key: str | None) -> ClientConfig | None:
        """Constant-time bearer key lookup returning the matching `ClientConfig`."""
        if not bearer_key or not bearer_key.isascii():
            return None
        given = bearer_key.encode("ascii")
        with self.lock:
            clients = self.clients
        matched: ClientConfig | None = None
        for client in clients:
            if hmac.compare_digest(given, client.key.encode("ascii")):
                matched = client
        return matched

    def reload(self, config: Config | None = None) -> PoolReloadResult:
        """Atomically reload config, update accounts/clients, and trigger switches.

        The new config takes effect in every pool and proxy of the store.
        """
        return self._store.reload_with(self._prepare, config)

    def acquire(
        self,
        client_name: str,
        lease_id: str,
        request: AcquireRequest,
        *,
        client_key: str | None = None,
    ) -> AcquireOutcome:
        """Select a healthy account via R6 and issue proxy placeholder credentials."""
        return acquire_lease(
            self, client_name, lease_id, request, client_key=client_key
        )

    def release(
        self,
        client_name: str,
        lease_id: str,
        lease_epoch: int,
        *,
        report: LeaseReport | None = None,
    ) -> LeaseOpResult:
        """Release an active lease if `lease_epoch` matches; fence stale epochs."""
        return pool_ops.release_lease(self, client_name, lease_id, lease_epoch, report)

    def report(
        self,
        client_name: str,
        lease_id: str,
        lease_epoch: int,
        data: LeaseReport,
    ) -> LeaseOpResult:
        """Absorb a runner report for an active lease, ignoring stale epochs."""
        return pool_ops.report_lease(self, client_name, lease_id, lease_epoch, data)

    def sync(self, client_name: str, items: Sequence[SyncItem]) -> list[SyncEntry]:
        """Renew the leases of signed `lease_token`s and evaluate their switches."""
        return sync_leases(self, client_name, items)

    def resolve_proxy_lease(
        self, client_name: str, lease_id: str, lease_epoch: int
    ) -> ProxyLeaseLookup:
        """Resolve a verified proxy credential or report post-restart recovery."""
        return resolve_proxy_lease(self, client_name, lease_id, lease_epoch)

    def observe_upstream_status(self, observation: UpstreamObservation) -> float | None:
        """Record a passive upstream 403/429/5xx cooldown observation from the proxy."""
        with self.lock:
            until = cooldown_end(observation, self.cfg.proxy.upstream_cooldown_s)
            aid = observation.account_id
            if until is None or aid not in self.snapshots:
                return None
            self.snapshots.cool_down(aid, observation.ticket, until)
            return self.snapshots.cooldown_until(aid)

    def refresh_account(self, account_id: str) -> UsageSnapshot:
        """Force a usage read, clear cooldown, and reload cached credentials."""
        return pool_ops.refresh_account(self, account_id)

    def consume_reset_credit(
        self,
        account_id: str,
        *,
        credit_id: str | None = None,
        client: ClientConfig | None = None,
    ) -> ConsumeResult:
        """Consume one reset credit for `account_id`."""
        return self.reset_credits.consume(
            self, account_id, credit_id=credit_id, client=client
        )

    def revoke_client(self, client_name: str) -> tuple[int, int]:
        """Revoke all active leases and immediately close proxy tunnels for a client."""
        return pool_switches.revoke_matching(
            self,
            lambda ls: ls.client_name == client_name,
            "client_revoked",
        )

    def revoke_lease(self, client_name: str, lease_id: str) -> tuple[int, int]:
        """Revoke one active lease and immediately close its proxy tunnels."""
        return pool_switches.revoke_matching(
            self,
            lambda ls: ls.client_name == client_name and ls.lease_id == lease_id,
            "client_revoked",
        )

    def revoke_account(self, account_id: str) -> tuple[int, int]:
        """Revoke active leases and close proxy tunnels for `account_id`."""
        return pool_switches.revoke_matching(
            self,
            lambda ls: ls.account_id == account_id,
            "account_disabled",
        )

    def snapshot(self) -> PoolSnapshot:
        """Return an immutable `PoolSnapshot` at current clock time."""
        with self.lock:
            return pool_switches.snapshot_locked(
                self, self.now(), include_cooldowns=True
            )

    def active_leases(self) -> list[Lease]:
        """Return all currently non-expired leases."""
        with self.lock:
            now = self.now()
            return [ls for ls in self.leases_locked() if ls.expires_at > now]

    def account_statuses(self) -> list[AccountRuntimeStatus]:
        """Return per-account status, load, cooldown, metadata, and display labels."""
        return pool_state.build_account_statuses(self)

    def subscribe(self, callback: EventCallback) -> None:
        """Register a callback to receive forced-switch and refresh events."""
        with self.lock:
            if callback not in self.subscribers:
                self.subscribers.append(callback)

    def unsubscribe(self, callback: EventCallback) -> None:
        """Unregister an event callback."""
        with self.lock:
            self.subscribers = [cb for cb in self.subscribers if cb != callback]

    def subscribe_config(self, callback: ConfigListener) -> Callable[[], None]:
        """Call `callback(old, new)` after each reload takes effect.

        Return an unsubscribe callback.
        """
        with self.lock:
            if callback not in self.config_listeners:
                self.config_listeners.append(callback)

        def _unsub() -> None:
            with self.lock:
                if callback in self.config_listeners:
                    self.config_listeners.remove(callback)

        return _unsub

    def start(self) -> None:
        """Start the background usage poll, refresh, and probe loop."""
        self._loop.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background pool loop."""
        self._loop.stop(timeout=timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Stop the background loop, detach `ConfigStore`, and save the leases."""
        self._loop.close(timeout=timeout)
        self.reset_credits.close()
        self._store.leave(self._prepare)
        with closing(self.lease_table):
            try:
                pool_switches.wake_tunnels(self)
            finally:
                try:
                    self.save_leases()
                except OSError:
                    _LOG.exception("the last lease changes are lost")
                pool_switches.flush_events(self)

    def tick(self) -> None:
        """Run one synchronous cycle of the poll, refresh, switch, and probe loop."""
        self._loop.tick()

    @contextmanager
    def changing(self, *, background: bool = False) -> Generator[list[PoolEvent]]:
        """Hold `lock` for a change to the leases, then close what it ended and save it.

        Send the events that the caller adds to the yielded list. If the save fails,
        raise `OSError`, or only log it for `background` work. The change stays in
        memory, and the next save writes it.
        """
        events: list[PoolEvent] = []
        try:
            with self.lock:
                yield events
        finally:
            pool_switches.wake_tunnels(self)
            try:
                self.save_leases()
            except OSError:
                if not background:
                    raise
                _LOG.warning("the leases are not saved yet", exc_info=True)
            finally:
                pool_switches.dispatch_events(self, events)

    def save_leases(self) -> None:
        """Save each lease change since the last save."""
        with self._save_lock:
            with self.lock:
                changed, self.lease_core.dirty = self.lease_core.dirty, set()
                if not changed:
                    return
                sessions = {key: self._saved_locked(key) for key in changed}
                last = self.lease_core.last
            try:
                self.lease_table.save(sessions, last)
            except sqlite3.Error as err:
                with self.lock:
                    self.lease_core.dirty |= changed
                raise OSError(
                    f"the leases were not saved in {self._lease_path}: {err}"
                ) from err

    def _saved_locked(self, key: LeaseKey) -> SavedSession | None:
        record, held = self.lease_core.records.get(key), self.held.get(key)
        if record is None:
            return None
        if held is not None:
            held = replace(held, client_mark=self._client_mark(held.lease))
        return SavedSession(record, self.lease_core.ended.get(key), held)

    def leases_locked(self) -> list[Lease]:
        """Return the lease of every session that holds one."""
        return [held.lease for held in self.held.values()]

    def update_lease_locked(self, held: HeldLease, lease: Lease) -> None:
        """Put `lease` in place of the older facts of the same lease."""
        if held.lease != lease:
            held.lease = lease
            self.lease_core.dirty.add(lease.key)

    def end_lease_locked(
        self, lease: Lease, reason: ForcedSwitchReason | None = None
    ) -> int | None:
        """End `lease` for good. `wake_tunnels` then makes its tunnels close."""
        log_id = self.lease_core.end(lease.key, lease.lease_epoch, reason)
        self.held.pop(lease.key, None)
        return log_id

    def account_read_locked(self, aid: str) -> pool_state.AccountRead:
        return pool_state.AccountRead(
            self.adapters[aid], self.login_versions[aid], self.snapshots.ticket()
        )

    def new_login_locked(self, aid: str) -> None:
        self._login_version += 1
        self.login_versions[aid] = self._login_version
