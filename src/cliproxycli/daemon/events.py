"""Lightweight secret-free selection-decision and forced-switch JSONL event logging."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import stat
import threading
import types
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any, NamedTuple

from cliproxycli import model as m
from cliproxycli.daemon.account_state import PROGRAM
from cliproxycli.daemon.types import AcquireOutcome
from cliproxycli.programs import ProgramError, Resident

_logger = logging.getLogger("cliproxycli.daemon.events")

EVENT_LOG_FILE = "events.jsonl"
EVENT_LOG_MAX_BYTES = 1024 * 1024
EVENT_LOG_BACKUP_COUNT = 100
_MAX_PENDING_ROWS = 10_000


class SelectContext(NamedTuple):
    """Secret-free caller metadata for one `select` event record."""

    client_name: str
    lease_id: str


class _RowPayload(NamedTuple):
    """Unverified payload for one row tracked by the proven `eventlog` queue."""

    line: str
    log_id: int | None = None
    on_written: Callable[[int], None] | None = None


def build_selection_attempt(
    request: m.AcquireRequest,
    pool: m.PoolSnapshot,
    sel: m.SelectionResult,
    *,
    params: m.PolicyParams = m.DEFAULT_PARAMS,
    issue_failed_ids: Collection[str] = (),
) -> dict[str, Any]:
    """Build one secret-free selection attempt record with R6 candidate inputs."""
    client = pool.clients.get(request.client_name) if pool.clients is not None else None
    attempt: dict[str, Any] = {
        "provider": request.provider,
        "family": m.resolve_quota_family(request.provider, request.model),
        "account_id": sel.account_id,
        "reason": sel.reason,
        "no_account_reason": sel.no_account_reason,
        "retry_after_s": _round_opt(sel.retry_after_s, 1),
        "policy": _policy_inputs(params),
        "candidates": [
            _candidate_input(c, pool, issue_failed_ids) for c in sel.candidates
        ],
    }
    if client is not None and client.max_concurrent_leases is not None:
        attempt["client_active_leases"] = pool.active_leases_by_client.get(
            client.name, 0
        )
        attempt["client_max_concurrent_leases"] = client.max_concurrent_leases
    return attempt


def build_select_event(
    ts: float,
    ctx: SelectContext,
    request: m.AcquireRequest,
    outcome: AcquireOutcome,
    attempts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build one JSON-serializable `select` event record (zero secrets/emails)."""
    lease = outcome.lease if outcome.ok else None
    selected_prov = lease.provider if lease is not None else None
    return {
        "event": "select",
        "ts": round(ts, 3),
        "client": ctx.client_name,
        "lease_id": ctx.lease_id,
        "provider": selected_prov or request.provider,
        "requested_provider": request.provider,
        "alternate_providers": list(request.alternate_providers),
        "selected_provider": selected_prov,
        "routed": selected_prov is not None and selected_prov != request.provider,
        "lane": request.lane,
        "model": request.model,
        "account_id": lease.account_id if lease is not None else None,
        "lease_epoch": lease.lease_epoch if lease is not None else None,
        "reason": outcome.selection_reason,
        "no_account_reason": outcome.no_account_reason,
        "retry_after_s": _round_opt(outcome.retry_after_s, 1),
        "error": outcome.error,
        "current_account_id": request.current_account_id,
        "attempts": list(attempts),
    }


def build_forced_switch_event(
    ts: float, sw: m.ForcedSwitch, lease: m.Lease | None
) -> dict[str, Any]:
    """Build one JSON-serializable `forced_switch` event record."""
    return {
        "event": "forced_switch",
        "ts": round(ts, 3),
        "client": sw.client_name,
        "lease_id": sw.lease_id,
        "lease_epoch": sw.lease_epoch,
        "provider": lease.provider if lease is not None else None,
        "account_id": sw.account_id,
        "lane": lease.lane if lease is not None else None,
        "model": lease.model if lease is not None else None,
        "reason": sw.reason,
        "deadline_at": _round_opt(sw.deadline_at, 3),
    }


class EventLogger:
    """Thread-safe JSONL appender backed by the proven `eventlog` queue."""

    def __init__(
        self,
        state_dir: str | os.PathLike[str],
        *,
        max_bytes: int = EVENT_LOG_MAX_BYTES,
        backup_count: int = EVENT_LOG_BACKUP_COUNT,
        max_pending: int = _MAX_PENDING_ROWS,
        program: Resident | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._state_dir = os.fspath(state_dir)
        self._max_bytes = max_bytes
        self._backup_count = backup_count
        self._max_pending = max(0, max_pending)
        self._program = program
        self._qid: str | None = None
        self._rows: dict[int, _RowPayload] = {}

    def queue(self, record: Mapping[str, Any]) -> None:
        """Add one best-effort event record for the next `flush`, without file I/O."""
        try:
            line = json.dumps(record, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as err:
            _logger.warning("cliproxyclid: failed to serialize event log: %s", err)
            return
        with self._queue_lock:
            row_id = int(self._ask_queue_locked("eventlog_push", "best_effort"))
            self._rows[row_id] = _RowPayload(line)

    def queue_confirmed(
        self,
        record: Mapping[str, Any],
        log_id: int,
        on_written: Callable[[int], None],
        *,
        ready: bool = True,
    ) -> str:
        """Queue one proven record that survives eviction until disk write succeeds."""
        line = json.dumps(record, separators=(",", ":"), allow_nan=False)
        flag = "1" if ready else "0"
        with self._queue_lock:
            row_id = int(
                self._ask_queue_locked("eventlog_push", "confirmed", str(log_id), flag)
            )
            self._rows[row_id] = _RowPayload(line, log_id, on_written)
        return line

    def mark_ready(self, log_ids: Collection[int]) -> None:
        """Allow queued proven rows in `log_ids` to drain on the next flush."""
        if not log_ids:
            return
        words = tuple(str(lid) for lid in dict.fromkeys(log_ids))
        with self._queue_lock:
            if self._qid is None:
                return
            self._ask_queue_locked("eventlog_mark_ready", *words)

    def flush(self) -> bool:
        """Append ready records in recording order; confirm proven rows on success."""
        with self._lock:
            batch = self._begin_flush()
            if not batch:
                return True
            try:
                blob = ("\n".join(row.line for row in batch) + "\n").encode()
                _append(self._state_dir, self._max_bytes, self._backup_count, blob)
            except OSError as err:
                _logger.warning(
                    "cliproxyclid: failed to append %s: %s", EVENT_LOG_FILE, err
                )
                self._abort_flush()
                return False
            except BaseException:
                self._abort_flush()
                raise
            self._commit_flush()
            _confirm_written(batch)
            return True

    def write(self, record: Mapping[str, Any]) -> None:
        """Queue one event record and flush; never raises on I/O errors."""
        self.queue(record)
        self.flush()

    def _begin_flush(self) -> list[_RowPayload]:
        with self._queue_lock:
            if self._qid is None or not self._rows:
                return []
            reply = self._ask_queue_locked("eventlog_take_ready")
            if reply == "none":
                raise ProgramError("eventlog queue already has an in-flight batch")
            head, batch_csv, evicted_csv = _split_take_reply(reply)
            if head != "some":
                raise ProgramError(f"unexpected eventlog_take_ready reply: {reply}")
            for row_id in _parse_ids(evicted_csv):
                self._rows.pop(row_id, None)
            batch_ids = _parse_ids(batch_csv)
            if not batch_ids:
                return []
            try:
                return [self._rows[row_id] for row_id in batch_ids]
            except BaseException:
                self._abort_flush_locked()
                raise

    def _commit_flush(self) -> None:
        with self._queue_lock:
            reply = self._ask_queue_locked("eventlog_commit_flush")
            head, _, ids_csv = reply.partition("\t")
            if head != "some":
                raise ProgramError(f"unexpected eventlog_commit_flush reply: {reply}")
            for row_id in _parse_ids(ids_csv):
                self._rows.pop(row_id, None)

    def _abort_flush(self) -> None:
        with self._queue_lock:
            self._abort_flush_locked()

    def _abort_flush_locked(self) -> None:
        reply = self._ask_queue_locked("eventlog_fail_flush")
        head, _, ids_csv = reply.partition("\t")
        if head != "some":
            raise ProgramError(f"unexpected eventlog_fail_flush reply: {reply}")
        for row_id in _parse_ids(ids_csv):
            self._rows.pop(row_id, None)

    def _ask_queue_locked(self, verb: str, *words: str) -> str:
        if self._program is None:
            self._program = PROGRAM.start()
        if self._qid is None:
            self._qid = self._program.ask(
                f"eventlog_open\t0.0\t0.0\t{self._max_pending}"
            )
        return self._program.ask("\t".join((verb, "0.0", "0.0", self._qid, *words)))


def _parse_ids(text: str) -> list[int]:
    return [int(part) for part in text.split(",")] if text else []


def _split_take_reply(reply: str) -> tuple[str, str, str]:
    parts = reply.split("\t")
    if len(parts) != 3:
        raise ProgramError(f"unexpected eventlog_take_ready reply: {reply}")
    return parts[0], parts[1], parts[2]


def _callback_key(cb: Callable[[int], None]) -> object:
    if isinstance(cb, types.MethodType):
        return (id(cb.__self__), id(cb.__func__))
    if (
        isinstance(cb, (types.BuiltinMethodType, types.MethodWrapperType))
        and cb.__self__ is not None
    ):
        return (id(cb.__self__), cb.__name__)
    return id(cb)


def _confirm_written(batch: Sequence[_RowPayload]) -> None:
    grouped: dict[object, tuple[Callable[[int], None], int]] = {}
    for row in batch:
        if row.on_written is None or row.log_id is None:
            continue
        key = _callback_key(row.on_written)
        prev = grouped.get(key)
        if prev is None or row.log_id > prev[1]:
            grouped[key] = (row.on_written, row.log_id)
    for on_written, up_to in grouped.values():
        try:
            on_written(up_to)
        except Exception:
            _logger.exception("cliproxyclid: event log confirmation callback failed")


@contextmanager
def _locked_log(
    path: str, extra_flags: int = 0
) -> Generator[tuple[int, int], None, None]:
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags | extra_flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not os.path.samestat(info, os.lstat(path)):
            raise OSError("not the active regular event log")
        os.fchmod(fd, 0o600)
        yield fd, info.st_size
    finally:
        os.close(fd)


def _rotate(path: str, backup_count: int) -> None:
    if backup_count <= 0:
        os.unlink(path)
        return
    limit = backup_count
    for idx in range(1, backup_count + 1):
        slot = f"{path}.{idx}"
        try:
            info = os.lstat(slot)
        except FileNotFoundError:
            limit = idx
            break
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"refusing to rotate non-regular backup {slot}")
    for idx in range(limit - 1, 0, -1):
        os.replace(f"{path}.{idx}", f"{path}.{idx + 1}")
    os.replace(path, f"{path}.1")


def _append(state_dir: str, max_bytes: int, backup_count: int, blob: bytes) -> None:
    os.makedirs(state_dir, mode=0o700, exist_ok=True)
    path = os.path.join(state_dir, EVENT_LOG_FILE)
    with ExitStack() as stack:
        fd, size = stack.enter_context(_locked_log(path))
        if size >= max_bytes:
            _rotate(path, backup_count)
            fd, size = stack.enter_context(_locked_log(path, os.O_EXCL))
        if os.write(fd, blob) != len(blob):
            os.ftruncate(fd, size)
            raise OSError("short event log write")


def _candidate_input(
    candidate: m.Candidate, pool: m.PoolSnapshot, issue_failed_ids: Collection[str]
) -> dict[str, Any]:
    spec = candidate.spec
    snap = pool.snapshots.get(spec.id)
    failed = candidate.status == "excluded" and spec.id in issue_failed_ids
    entry: dict[str, Any] = {
        "id": spec.id,
        "backup": spec.backup,
        "health": candidate.health,
        "status": "issue_failed" if failed else candidate.status,
        "load": round(pool.active_load.get(spec.id, 0.0), 4),
        "active_leases": pool.active_leases_by_account.get(spec.id, 0),
        "weight_5h": round(spec.eff_w5, 4),
        "weight_7d": round(spec.weight_7d, 4),
        "has_five_hour": spec.has_five_hour,
        "has_seven_day": spec.has_seven_day,
    }
    if spec.max_concurrent_leases is not None:
        entry["max_concurrent_leases"] = spec.max_concurrent_leases
    now = pool.now
    if candidate.five_hour:
        entry["h5"] = round(candidate.h5, 4)
        entry["tau5_h"] = _hours_until(candidate.five_hour.reset_at, now)
    if candidate.seven_day:
        entry["h7"] = round(candidate.h7, 4)
        entry["tau7_h"] = _hours_until(candidate.seven_day.reset_at, now)
    if snap and spec.provider == "claude" and spec.has_seven_day:
        weeks = {
            name: w.seven_day
            for name, w in sorted(snap.families.items())
            if name and w.seven_day
        }
        if weeks and (total := snap.windows.seven_day):
            entry["h7_total"] = round(
                candidate.floor_7d.headroom(total, now, m.SEVEN_DAY_S), 4
            )
        for family, week in weeks.items():
            entry[f"h7_{family}"] = round(
                candidate.floor_7d.headroom(week, now, m.SEVEN_DAY_S), 4
            )
            entry[f"tau7_{family}_h"] = _hours_until(week.reset_at, now)
    if candidate.limited_until is not None and candidate.limited_until > now:
        entry["limited_for_s"] = round(candidate.limited_until - now, 1)
    return entry


def _hours_until(reset_at: float | None, now: float) -> float | None:
    return _round_opt(m.hours_until(reset_at, now), 2)


def _policy_inputs(params: m.PolicyParams) -> dict[str, float]:
    return {
        "alpha_long": params.alpha_long,
        "alpha_short": params.alpha_short,
        "alpha_call": params.alpha_call,
        "beta": params.beta,
        "theta5_long": params.theta5_long,
        "theta7_long": params.theta7_long,
        "theta5_short": params.theta5_short,
        "min_weight5_ratio_long": params.min_weight5_ratio_long,
        "min_weight5_ratio_short": params.min_weight5_ratio_short,
        "min_tau7_hours": params.min_tau7_hours,
        "alternate_route_prob": params.alternate_route_prob,
    }


def _round_opt(val: float | None, ndigits: int) -> float | None:
    return round(val, ndigits) if val is not None else None
