"""Long-lived NDJSON `watch` runner bridging SSE events and runner commands."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from time import monotonic as _monotonic
from typing import Any, Literal, NamedTuple, TextIO

from cliproxycli.hook.container import safe_id
from cliproxycli.hook.http_client import HttpClient, HttpError, SseStream
from cliproxycli.hook.lease_record import (
    LeaseRecord,
    opt_finite_float,
    opt_nonneg_int,
    opt_str,
)
from cliproxycli.hook.lease_store import LeaseOwner, load_lease_record
from cliproxycli.hook.state import (
    HookConfig,
    HookError,
    ensure_linux,
    write_json_line,
)

RestartMarker = tuple[int, dict[str | None, float | None]]


def _compute_renew_delay(
    expires_at: float | None,
    max_interval_s: float,
    *,
    now: float,
    lease_ttl_s: float | None = None,
) -> float:
    cap = (
        min(max_interval_s, max(0.2, lease_ttl_s * 0.5))
        if lease_ttl_s is not None and lease_ttl_s > 0
        else max_interval_s
    )
    if expires_at is None:
        return cap
    return min(cap, max(0.2, (expires_at - now) * 0.5))


def _is_stricter_deadline(cand: float | None, ref: float | None) -> bool:
    return ref is not None and (cand is None or cand < ref)


def has_pending_grace(
    emitted: Mapping[str, RestartMarker], lid: str, epoch: int
) -> bool:
    """Return whether `(lid, epoch)` has an open daemon grace deadline."""
    prev = emitted.get(lid)
    if prev is None or prev[0] != epoch:
        return False
    return bool(prev[1]) and None not in prev[1].values()


def next_restart_notice(
    emitted: dict[str, RestartMarker],
    lid: str,
    epoch: int,
    reason: Any,
    deadline_at: Any,
) -> dict[str, Any] | None:
    """Record a new or stricter restart notice."""
    norm_reason = opt_str(reason)
    norm_deadline = opt_finite_float(deadline_at)
    prev = emitted.get(lid)
    if prev is not None and prev[0] > epoch:
        return None
    if prev is None or prev[0] < epoch:
        emitted[lid] = (epoch, {norm_reason: norm_deadline})
    else:
        seen = prev[1]
        if norm_reason in seen and not _is_stricter_deadline(
            norm_deadline, seen[norm_reason]
        ):
            return None
        seen[norm_reason] = norm_deadline
        if any(_is_stricter_deadline(d, norm_deadline) for d in seen.values()):
            return None
    return {
        "event": "restart_required",
        "lease_id": lid,
        "lease_epoch": epoch,
        "reason": norm_reason,
        "deadline_at": norm_deadline,
    }


def _as_valid_lease_id(val: Any) -> str | None:
    lid = opt_str(val)
    return lid if lid is not None and safe_id(lid) == lid else None


@dataclass(slots=True)
class TrackedLease(LeaseOwner):
    model: str | None = None
    cwd: str | None = None
    lease_expires_at: float | None = None
    lease_ttl_s: float | None = None
    next_renew_at: float | None = 0.0


class _Restart(NamedTuple):
    entry: TrackedLease
    reason: str | None
    deadline: float | None = None
    action: Literal["pause", "retire"] = "pause"


_MAX_BACKOFF_S = 5.0
_AUTH_ERROR_CODES = frozenset({401, 403})


class WatchRunner:
    """Single-process NDJSON stdin/stdout <-> `cliproxyclid` SSE/HTTP bridge."""

    def __init__(
        self,
        cfg: HookConfig,
        *,
        out_stream: TextIO | None = None,
        initial_backoff_s: float = 0.2,
        renew_interval_s: float = 300.0,
    ) -> None:
        self._cfg = cfg
        self._client = HttpClient(
            cfg.server_url, key=cfg.client_key, timeout_s=cfg.timeout_s
        )
        self._out = sys.stdout if out_stream is None else out_stream
        self._init_backoff = initial_backoff_s
        self._renew_interval = renew_interval_s
        self._lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._stop = threading.Event()
        self._renew_wake = threading.Event()
        self._tracked: dict[str, TrackedLease] = {}
        self._emitted_restarts: dict[str, RestartMarker] = {}
        self._stream: SseStream | None = None
        self._thread: threading.Thread | None = None
        self._renew_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background SSE reader, reconnect, and lease-renewal loops."""
        ensure_linux()
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._sse_loop, name="cliproxycli-hook-sse", daemon=True
            )
            self._thread.start()
            if self._renew_interval > 0:
                self._renew_thread = threading.Thread(
                    target=self._renew_loop, name="cliproxycli-hook-renew", daemon=True
                )
                self._renew_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the SSE and renewal loops and unblock any active socket."""
        with self._lock:
            self._tracked.clear()
            self._stop.set()
            self._renew_wake.set()
            stream, self._stream = self._stream, None
            thread, self._thread = self._thread, None
            renew_thread, self._renew_thread = self._renew_thread, None
        if stream is not None:
            stream.close()
        for thr in (thread, renew_thread):
            if thr is not None and thr.is_alive():
                thr.join(timeout=timeout)

    def run(self, in_stream: TextIO | None = None) -> int:
        """Run until `in_stream` EOF or `stop()`, processing NDJSON commands."""
        reader = sys.stdin if in_stream is None else in_stream
        self.start()
        try:
            while not self._stop.is_set() and (line := reader.readline()):
                if not (text := line.strip()):
                    continue
                try:
                    obj = json.loads(text)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    self.handle_command(obj)
        finally:
            self.stop()
        return 0

    def handle_command(self, obj: dict[str, Any]) -> None:
        """Dispatch one runner NDJSON command (`track`, `untrack`, `report`)."""
        cmd = obj.get("cmd")
        if cmd == "track":
            _, restarts = self.track(obj)
            self._emit_restarts(restarts)
        elif cmd == "untrack":
            self._cmd_untrack(obj)
        elif cmd == "report":
            self._cmd_report(obj)

    def track(self, obj: dict[str, Any]) -> tuple[TrackedLease | None, list[_Restart]]:
        lid = _as_valid_lease_id(obj.get("lease_id"))
        epoch = opt_nonneg_int(obj.get("lease_epoch"))
        if lid is None or epoch is None:
            return None, []
        rec = LeaseRecord.from_dict(load_lease_record(self._cfg.containers_root, lid))
        if rec.lease_epoch is not None and rec.lease_epoch > epoch:
            return None, []
        if rec.lease_epoch != epoch:
            rec = LeaseRecord()
        obj_token = opt_str(obj.get("lease_token"))
        if obj_token and rec.lease_token and obj_token != rec.lease_token:
            return None, []
        token = obj_token or rec.lease_token
        if not token:
            return None, []
        lease_exp = (
            opt_finite_float(obj["expires_at"]) if "expires_at" in obj else rec.expiry
        )
        entry = TrackedLease(
            lease_id=lid,
            lease_epoch=epoch,
            lease_token=token,
            model=opt_str(obj.get("model")) or rec.model,
            cwd=opt_str(obj.get("cwd")) or rec.cwd,
            lease_expires_at=lease_exp,
            lease_ttl_s=rec.lease_ttl_s,
            next_renew_at=_monotonic()
            + _compute_renew_delay(
                lease_exp,
                self._renew_interval,
                now=time.time(),
                lease_ttl_s=rec.lease_ttl_s,
            ),
        )
        with self._lock:
            prev = self._tracked.get(lid)
            if prev is not None and epoch < prev.lease_epoch:
                return None, []
            self._tracked[lid] = entry
        self._renew_wake.set()
        return entry, self._sync_entries([entry])

    def _active_locked(self, entry: TrackedLease, *, renewing: bool = False) -> bool:
        return (
            not self._stop.is_set()
            and self._tracked.get(entry.lease_id) is entry
            and (not renewing or entry.next_renew_at is not None)
        )

    def _is_active(self, entry: TrackedLease, *, renewing: bool = False) -> bool:
        with self._lock:
            return self._active_locked(entry, renewing=renewing)

    def _cmd_untrack(self, obj: dict[str, Any]) -> None:
        lid = _as_valid_lease_id(obj.get("lease_id"))
        if lid is None:
            return
        epoch = opt_nonneg_int(obj.get("lease_epoch"))
        with self._lock:
            cur = self._tracked.get(lid)
            if cur is None or (epoch is not None and epoch < cur.lease_epoch):
                return
            del self._tracked[lid]

    def _post_json(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            return self._client.request_json("POST", path, body)
        except (OSError, ValueError):
            return 0, {}

    def _cmd_report(self, obj: dict[str, Any]) -> None:
        lid = _as_valid_lease_id(obj.get("lease_id"))
        if lid is None or opt_nonneg_int(obj.get("lease_epoch")) is None:
            return
        body = {k: v for k, v in obj.items() if k != "cmd"}
        status, resp = self._post_json(f"/v1/leases/{lid}/report", body)
        if status in _AUTH_ERROR_CODES:
            self._emit_restarts(self._revoked())
            return
        switches = resp.get("forced_switches") if status == 200 else None
        for sw in switches if isinstance(switches, list) else ():
            if isinstance(sw, dict):
                self._emit_restart_from_dict(sw)

    def _sync_all_tracked(self) -> None:
        with self._lock:
            entries = [
                e
                for e in self._tracked.values()
                if e.next_renew_at is not None
                or has_pending_grace(self._emitted_restarts, e.lease_id, e.lease_epoch)
            ]
        self._emit_restarts(self._sync_entries(entries))

    def _schedule_renew(
        self, entry: TrackedLease, expiry: float | None, delay: float
    ) -> None:
        wait = _compute_renew_delay(
            expiry, delay, now=time.time(), lease_ttl_s=entry.lease_ttl_s
        )
        mono = _monotonic()
        with self._lock:
            if not self._active_locked(entry, renewing=True):
                return
            entry.lease_expires_at = expiry
            entry.next_renew_at = mono + wait
        self._renew_wake.set()

    def _sync_entries(self, entries: list[TrackedLease]) -> list[_Restart]:
        if not entries:
            return []
        fields = ("lease_token", "model", "cwd")
        items = [
            {k: v for k in fields if (v := getattr(e, k)) is not None} for e in entries
        ]
        status, resp = self._post_json("/v1/leases/sync", {"leases": items})
        if status in _AUTH_ERROR_CODES:
            return self._revoked()
        results = resp.get("results") if status == 200 else None
        return self._apply_results(
            entries, results if isinstance(results, list) else []
        )

    def _apply_results(
        self, entries: list[TrackedLease], results: list[Any]
    ) -> list[_Restart]:
        pending = {(e.lease_id, e.lease_epoch): e for e in entries}
        restarts: list[_Restart] = []
        for idx, res in enumerate(results):
            if not isinstance(res, dict):
                continue
            lid = opt_str(res.get("lease_id"))
            epoch = opt_nonneg_int(res.get("lease_epoch"))
            if lid is None or epoch is None:
                if len(results) != len(entries):
                    continue
                lid, epoch = entries[idx].lease_id, entries[idx].lease_epoch
            entry = pending.get((lid, epoch))
            if entry is None:
                continue
            st = res.get("status")
            if st == "ok":
                expiry = opt_finite_float(res.get("expires_at"))
                try:
                    expiry = entry.renew(
                        self._cfg.containers_root,
                        expiry,
                        still_valid=lambda e=entry: self._is_active(e, renewing=True),
                    )
                    self._schedule_renew(entry, expiry, self._renew_interval)
                except HookError:
                    restarts.append(_Restart(entry, "lease_stale", action="retire"))
                except OSError:
                    continue
            elif st in ("stale", "invalid", "restart_required"):
                terminal = st != "restart_required"
                reason = opt_str(res.get("reason")) or (
                    f"lease_{st}" if terminal else None
                )
                restarts.append(
                    _Restart(
                        entry,
                        reason,
                        opt_finite_float(res.get("deadline_at")),
                        "retire" if terminal else "pause",
                    )
                )
            else:
                continue
            del pending[lid, epoch]
        delay = min(_MAX_BACKOFF_S, max(self._renew_interval, 0.2))
        now = time.time()
        for entry in pending.values():
            exp = entry.lease_expires_at
            self._schedule_renew(entry, exp if exp and exp > now else None, delay)
        return restarts

    def _renew_loop(self) -> None:
        while not self._stop.is_set():
            self._renew_wake.clear()
            now = _monotonic()
            with self._lock:
                renewing = [
                    (e, e.next_renew_at)
                    for e in self._tracked.values()
                    if e.next_renew_at is not None
                ]
            if due := [e for e, ts in renewing if ts <= now]:
                self._emit_restarts(self._sync_entries(due))
                continue
            wait_s = min((ts - now for _, ts in renewing), default=self._renew_interval)
            self._renew_wake.wait(max(0.05, wait_s))

    def _dispatch_sse_event(self, ev_name: str, data: dict[str, Any]) -> bool:
        if ev_name == "connected":
            self._sync_all_tracked()
            return True
        if ev_name == "restart_required":
            self._emit_restart_from_dict(data)
        return False

    def _sse_loop(self) -> None:
        backoff = self._init_backoff
        while not self._stop.is_set():
            stream: SseStream | None = None
            try:
                stream = self._client.open_sse("/v1/leases/events")
                with self._lock:
                    if self._stop.is_set():
                        return
                    self._stream = stream
                stream.connect()
                for ev_name, data in stream.events():
                    if self._stop.is_set():
                        break
                    if self._dispatch_sse_event(ev_name, data):
                        backoff = self._init_backoff
            except HttpError as err:
                if err.status in _AUTH_ERROR_CODES:
                    self._emit_restarts(self._revoked())
            except (OSError, ValueError):
                pass
            finally:
                if stream is not None:
                    stream.close()
                with self._lock:
                    if self._stream is stream:
                        self._stream = None
            if self._stop.wait(backoff):
                return
            backoff = min(backoff * 2.0, _MAX_BACKOFF_S)

    def _event_entry(self, data: dict[str, Any]) -> TrackedLease | None:
        lid = opt_str(data.get("lease_id"))
        epoch = opt_nonneg_int(data.get("lease_epoch"))
        with self._lock:
            entry = self._tracked.get(lid) if lid else None
        return entry if entry and entry.lease_epoch == epoch else None

    def _revoked(self) -> list[_Restart]:
        with self._lock:
            return [_Restart(e, "client_revoked") for e in self._tracked.values()]

    def _emit_restart_from_dict(self, data: dict[str, Any]) -> None:
        if entry := self._event_entry(data):
            self._emit_restarts(
                [_Restart(entry, data.get("reason"), data.get("deadline_at"))]
            )

    def _emit_restarts(self, restarts: list[_Restart]) -> None:
        for entry, reason, deadline, action in restarts:
            lid = entry.lease_id
            with self._out_lock:
                with self._lock:
                    if self._tracked.get(lid) is not entry:
                        continue
                    if action == "retire" or reason == "client_revoked":
                        del self._tracked[lid]
                    elif action == "pause":
                        entry.next_renew_at = None
                    notice = next_restart_notice(
                        self._emitted_restarts, lid, entry.lease_epoch, reason, deadline
                    )
                if notice is not None:
                    write_json_line(self._out, notice)
