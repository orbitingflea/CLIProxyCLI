"""Background usage poll, proactive token refresh, and 5h hello-probe loop."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from functools import partial
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Literal, NamedTuple

from cliproxycli.config import Config
from cliproxycli.daemon.account_state import Look
from cliproxycli.daemon.pool_ops import (
    RefreshOutcome,
    apply_credential_refresh,
    is_credential_refresh_due,
    issue_credential_refresh,
    take_due_credentials,
)
from cliproxycli.daemon.pool_state import (
    AccountRead,
    next_wake_time,
    record_probe,
    store_poll_locked,
)
from cliproxycli.daemon.pool_switches import prune_and_check_switches
from cliproxycli.files import format_os_error
from cliproxycli.model import UsageSnapshot, resolve_quota_family
from cliproxycli.providers.base import OK, ProviderAdapter
from cliproxycli.providers.probes import (
    ProbeResult,
    ProbeScheduler,
    ProbeSetup,
    ProbeTarget,
)

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_logger = logging.getLogger("cliproxycli.daemon.loop")

_POLLS_AT_ONCE = 4
_REFRESHES_AT_ONCE = 4


type _WorkerKind = Literal["refresh", "poll"]


class _WorkerDone(NamedTuple):
    """A single-account background worker exited, with `error` if it crashed."""

    kind: _WorkerKind
    account_id: str
    error: Exception | None = None


type _TickNews = UsageSnapshot | RefreshOutcome | _WorkerDone


@dataclass(slots=True)
class _TickState:
    pending_polls: dict[str, AccountRead]
    in_flight: dict[_WorkerKind, set[str]] = field(
        default_factory=lambda: {"refresh": set(), "poll": set()}
    )
    failed_refreshes: set[str] = field(default_factory=set)
    refreshed_at: dict[str, float] = field(default_factory=dict)
    backoff_until: dict[str, tuple[int, float]] = field(default_factory=dict)
    news: SimpleQueue[_TickNews] = field(default_factory=SimpleQueue)
    errors: list[Exception] = field(default_factory=list)
    error_kinds: set[_WorkerKind] = field(default_factory=set)


class PoolLoop:
    """Low-CPU event-driven background loop for polling, refreshes, and probes."""

    def __init__(self, engine: PoolEngine) -> None:
        self._engine = engine
        self._stop = threading.Event()
        self._closing = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._scheduler: ProbeScheduler | None = None

    def start(self) -> None:
        """Start the loop or cancel a pending stop on its current worker."""
        with self._lock:
            self._stop.clear()
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run, name="cliproxycli-pool-loop", daemon=True
            )
            self._thread.start()

    def close(self, timeout: float) -> None:
        """Abandon pending polls before the engine closes its lease table."""
        self._closing.set()
        self.stop(timeout)

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background thread and wait up to `timeout` seconds."""
        with self._lock:
            thread = self._thread
            self._stop.set()
            self._wake.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def wake(self) -> None:
        """Wake the sleeping background loop immediately."""
        self._wake.set()

    def tick(self) -> None:
        """Execute one synchronous poll, refresh, switch-check, and probe pass."""
        self._tick()

    def _tick(self) -> float | None:
        prune_and_check_switches(self._engine)
        now = self._engine.now()
        did_work = self._poll_and_refresh(_poll_candidates(self._engine, now))
        if self._stop.is_set():
            return None
        now = self._engine.now()
        if did_work:
            prune_and_check_switches(self._engine)
        probe_due = self._step_probes(now)
        self._engine.quota_history.record(self._engine, now)
        return probe_due

    def _poll_and_refresh(self, polls: list[AccountRead]) -> bool:
        """Warm due credentials and poll due usage concurrently."""
        state = _TickState({read.adapter.account_id: read for read in polls})
        self._dispatch_work(state)
        did_work = bool(state.in_flight["refresh"] or state.in_flight["poll"])
        while (
            state.in_flight["refresh"] or state.in_flight["poll"]
        ) and not self._closing.is_set():
            try:
                batch = [state.news.get(timeout=0.1)]
            except Empty:
                if len(state.in_flight["refresh"]) < _REFRESHES_AT_ONCE:
                    self._dispatch_work(state)
                continue
            while not state.news.empty():
                batch.append(state.news.get())
            self._finish_batch(batch, state)
            self._dispatch_work(state)
        if state.errors:
            msg = (
                "usage polls failed"
                if "poll" in state.error_kinds
                else "credential refreshes failed"
            )
            raise ExceptionGroup(msg, state.errors)
        return did_work

    def _dispatch_work(self, state: _TickState) -> None:
        if self._stop.is_set():
            return
        now = self._engine.now()
        refresh_skip = state.failed_refreshes | {
            aid for aid, at in state.refreshed_at.items() if now <= at
        }
        free_refreshes = _REFRESHES_AT_ONCE - len(state.in_flight["refresh"])
        if free_refreshes > 0:
            reads = take_due_credentials(
                self._engine,
                now,
                free_refreshes,
                skip=(
                    state.in_flight["refresh"] | state.in_flight["poll"] | refresh_skip
                ),
                backoff_until=state.backoff_until,
            )
            for read in reads:
                state.in_flight["refresh"].add(read.adapter.account_id)
                self._spawn_worker("refresh", read, state.news)
        for aid in list(state.pending_polls):
            if len(state.in_flight["poll"]) >= _POLLS_AT_ONCE:
                break
            if aid in state.in_flight["refresh"]:
                continue
            if (
                len(state.in_flight["refresh"]) >= _REFRESHES_AT_ONCE
                and aid not in refresh_skip
                and is_credential_refresh_due(
                    self._engine, aid, now, backoff_until=state.backoff_until
                )
            ):
                continue
            read = state.pending_polls.pop(aid)
            state.in_flight["poll"].add(aid)
            self._spawn_worker("poll", read, state.news)

    def _finish_batch(self, batch: list[_TickNews], state: _TickState) -> None:
        saw_poll = False
        for item in batch:
            if isinstance(item, _WorkerDone):
                state.in_flight[item.kind].discard(item.account_id)
                if item.error is not None:
                    if item.kind == "refresh":
                        state.failed_refreshes.add(item.account_id)
                    state.error_kinds.add(item.kind)
                    state.errors.append(item.error)
            elif isinstance(item, RefreshOutcome):
                aid = item.read.adapter.account_id
                if item.cred == "needs_login":
                    state.pending_polls.pop(aid, None)
                if not self._stop.is_set():
                    apply_credential_refresh(self._engine, item)
                state.refreshed_at[aid] = self._engine.now()
            else:
                saw_poll = True
        if saw_poll and not self._stop.is_set():
            prune_and_check_switches(self._engine)

    def _spawn_worker(
        self,
        kind: _WorkerKind,
        read: AccountRead,
        news: SimpleQueue[_TickNews],
    ) -> None:
        aid = read.adapter.account_id

        def _run() -> None:
            err: Exception | None = None
            try:
                if kind == "refresh":
                    news.put(issue_credential_refresh(self._engine, read))
                else:
                    self._poll_account(read, news)
            except Exception as exc:
                _logger.exception("%s worker failed", kind)
                err = exc
            finally:
                news.put(_WorkerDone(kind, aid, err))

        name = (
            "cliproxycli-cred-refresh"
            if kind == "refresh"
            else "cliproxycli-usage-poll"
        )
        threading.Thread(target=_run, name=name, daemon=True).start()

    def _poll_account(self, due: AccountRead, news: SimpleQueue[_TickNews]) -> None:
        engine, read = self._engine, due.begin(self._engine)
        adapter = read.adapter
        snap = _safe_read(adapter)
        with engine.lock:
            if self._stop.is_set() or not read.current_locked(engine):
                return
            stored = store_poll_locked(engine, read, snap)
        news.put(stored)
        if adapter.provider == "claude" and stored.health in (
            "healthy",
            "rate_limited",
        ):
            engine.reset_credits.refresh_claude_account(engine, adapter.account_id)

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stop.is_set():
                    self._thread = None
                    return
                self._wake.clear()
            try:
                probe_due = self._tick()
            except Exception:
                _logger.exception("pool loop tick failed")
                timeout = 1.0
            else:
                if self._stop.is_set():
                    continue
                now = self._engine.now()
                target = next_wake_time(self._engine, now, probe_due)
                timeout = max(0.05, target - now)
            self._wake.wait(timeout=timeout)

    def _sync_scheduler(self, cfg: Config) -> ProbeScheduler | None:
        if cfg.probe_s <= 0.0:
            return None
        setup = ProbeSetup(interval_s=cfg.probe_s, jitter_s=cfg.probe_jitter_s)
        if self._scheduler is None:
            self._scheduler = ProbeScheduler(setup, _logger, "account")
        elif self._scheduler.setup != setup:
            self._scheduler.setup = setup
            self._scheduler.base.clear()
            self._scheduler.jitter.clear()
        return self._scheduler

    def _build_targets(self, cfg: Config) -> list[ProbeTarget]:
        targets: list[ProbeTarget] = []
        for read in _probe_candidates(self._engine):
            adapter = read.adapter
            aid, prov = adapter.account_id, adapter.provider
            if prov != "agy":
                model = cfg.codex_probe_model if prov == "codex" else None
                targets.append(
                    ProbeTarget(aid, partial(self._run_probe, read, model, ""))
                )
            else:
                for group, model in cfg.agy_probe_models.items():
                    if adapter.group_disabled(group):
                        continue
                    key = f"{aid}:{group}"
                    targets.append(
                        ProbeTarget(key, partial(self._run_probe, read, model, group))
                    )
        return targets

    def _run_probe(
        self,
        target: AccountRead,
        model: str | None,
        group: str,
    ) -> ProbeResult:
        read = target.begin(self._engine)
        adapter = read.adapter
        aid = adapter.account_id
        key = f"{aid}:{group}" if group else aid
        at = self._engine.now()
        outcome, snap, why = adapter.probe(model, group)
        family = (
            resolve_quota_family("agy", group or model)
            if adapter.provider == "agy"
            else None
        )
        look = Look("quota", family or "") if outcome == OK else None
        if not self._stop.is_set():
            record_probe(self._engine, read, snap, self._engine.now(), look)
        return ProbeResult(key, at, outcome, why, model)

    def _step_probes(self, now: float) -> float | None:
        cfg = self._engine.config
        sched = self._sync_scheduler(cfg)
        if sched is None:
            return None
        targets = self._build_targets(cfg)
        sched.step(targets, now)
        return sched.next_due(targets, now)


def _account_read_without_ticket_locked(engine: PoolEngine, aid: str) -> AccountRead:
    return AccountRead(engine.adapters[aid], engine.login_versions[aid], "")


def _poll_candidates(engine: PoolEngine, now: float) -> list[AccountRead]:
    with engine.lock:
        return [
            _account_read_without_ticket_locked(engine, aid)
            for aid, acct in engine.accounts.items()
            if not acct.spec.disabled
            and engine.snapshots.poll_due(aid, engine.cfg.usage_ttl_s) <= now
        ]


def _probe_candidates(engine: PoolEngine) -> list[AccountRead]:
    with engine.lock:
        return [
            _account_read_without_ticket_locked(engine, aid)
            for aid, acct in engine.accounts.items()
            if not acct.spec.disabled and not engine.snapshots[aid].shut_out
        ]


def _safe_read(adapter: ProviderAdapter) -> UsageSnapshot | None:
    try:
        return adapter.read_usage()
    except (OSError, ValueError, RuntimeError, LookupError) as err:
        _logger.warning(
            "account %s: usage poll failed (%s)",
            adapter.account_id,
            format_os_error(err),
        )
        return None
