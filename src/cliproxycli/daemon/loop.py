"""Background usage poll, proactive token refresh, and 5h hello-probe loop."""

from __future__ import annotations

import logging
import threading
from functools import partial
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, NamedTuple

from cliproxycli.config import Config
from cliproxycli.daemon.account_state import Look
from cliproxycli.daemon.pool_ops import refresh_due_credentials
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


class _Ended(NamedTuple):
    """A poll worker ended, by `error` if there is one."""

    error: Exception | None = None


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
        now = self._engine.now()
        prune_and_check_switches(self._engine)
        self._poll_accounts(_poll_candidates(self._engine, now))
        if self._stop.is_set():
            return
        now = self._engine.now()
        refresh_due_credentials(self._engine, now)
        prune_and_check_switches(self._engine)
        self._step_probes(now)
        self._engine.quota_history.record(self._engine, now)

    def _poll_accounts(self, due: list[AccountRead]) -> None:
        """Poll `due`, and check for switches once for all answers that are in."""
        todo: SimpleQueue[AccountRead | None] = SimpleQueue()
        news: SimpleQueue[UsageSnapshot | _Ended] = SimpleQueue()
        running = min(_POLLS_AT_ONCE, len(due))
        for read in (*due, *[None] * running):
            todo.put(read)
        # Daemon threads: a provider that hangs must not keep the process alive.
        for _ in range(running):
            threading.Thread(
                target=self._poll_worker,
                args=(todo, news),
                name="cliproxycli-usage-poll",
                daemon=True,
            ).start()
        errors: list[Exception] = []
        while running and not self._closing.is_set():
            try:
                batch = [news.get(timeout=0.1)]
            except Empty:
                continue
            while not news.empty():
                batch.append(news.get())
            ended = [item for item in batch if isinstance(item, _Ended)]
            running -= len(ended)
            errors += [item.error for item in ended if item.error is not None]
            if len(ended) < len(batch) and not self._stop.is_set():
                prune_and_check_switches(self._engine)
        if errors:
            raise ExceptionGroup("usage polls failed", errors)

    def _poll_worker(
        self,
        todo: SimpleQueue[AccountRead | None],
        news: SimpleQueue[UsageSnapshot | _Ended],
    ) -> None:
        end = _Ended()
        try:
            while not self._stop.is_set() and (read := todo.get()) is not None:
                self._poll_account(read, news)
        except Exception as err:
            _logger.exception("usage poll worker failed")
            end = _Ended(err)
        finally:
            news.put(end)

    def _poll_account(
        self, due: AccountRead, news: SimpleQueue[UsageSnapshot | _Ended]
    ) -> None:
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
                self.tick()
            except Exception:
                _logger.exception("pool loop tick failed")
                timeout = 1.0
            else:
                if self._stop.is_set():
                    continue
                now = self._engine.now()
                probe_due = self._earliest_probe_due(now)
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

    def _step_probes(self, now: float) -> None:
        cfg = self._engine.config
        sched = self._sync_scheduler(cfg)
        if sched is None:
            return
        sched.step(self._build_targets(cfg), now)

    def _earliest_probe_due(self, now: float) -> float | None:
        cfg = self._engine.config
        sched = self._sync_scheduler(cfg)
        if sched is None:
            return None
        return sched.next_due(self._build_targets(cfg), now)


def _poll_candidates(engine: PoolEngine, now: float) -> list[AccountRead]:
    with engine.lock:
        return [
            engine.account_read_locked(aid)
            for aid, acct in engine.accounts.items()
            if not acct.spec.disabled
            and engine.snapshots.poll_due(aid, engine.cfg.usage_ttl_s) <= now
        ]


def _probe_candidates(engine: PoolEngine) -> list[AccountRead]:
    with engine.lock:
        return [
            engine.account_read_locked(aid)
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
