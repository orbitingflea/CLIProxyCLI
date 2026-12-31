"""Continuous resumable multi-hour fuzz campaign driver."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Future,
    ProcessPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from e2e.wire_fuzz_daemon import run_daemon_invariants
from e2e.wire_fuzz_exec import execute_wire_case
from e2e.wire_fuzz_spec import (
    CASE_TIMEOUT_S,
    WireFuzzSpec,
    curated_aa_specs,
    curated_smoke_specs,
    random_spec,
)
from e2e.wire_fuzz_tracker import LiveTracker

_StopSignal = tuple[int, float]
_JobItem = tuple[str, dict[str, Any] | None, int | None]


def worker_run_case(
    spec_dict: dict[str, Any],
    ca_dir_s: str,
    bin_dir: str | None,
    is_aa: bool,
) -> dict[str, Any]:
    """Run one wire diff or A-vs-A case in a worker process."""
    spec = WireFuzzSpec.from_dict(spec_dict)
    return execute_wire_case(spec, Path(ca_dir_s), bin_dir=bin_dir, is_aa=is_aa)


def worker_run_daemon(ca_dir_s: str, bin_dir: str | None) -> dict[str, Any]:
    """Run daemon invariant + Codex daemon-refresh A=B check in a worker."""
    return run_daemon_invariants(Path(ca_dir_s), bin_dir=bin_dir)


def crash_result(
    case_id: str,
    spec_dict: dict[str, Any] | None,
    exc: BaseException,
    *,
    is_aa: bool = False,
) -> dict[str, Any]:
    """Build structured failure record when a worker raises an exception."""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    kind = (
        "daemon" if spec_dict is None else ("aa_self_check" if is_aa else "wire_diff")
    )
    return {
        "case_id": case_id,
        "kind": kind,
        "spec": spec_dict,
        "passed": False,
        "elapsed_s": 0.0,
        "findings": [
            {
                "category": "worker_exception",
                "endpoint": case_id,
                "detail": f"{type(exc).__name__}: {exc}\n{tb[-600:]}",
                "allowlisted": None,
            }
        ],
        "active_count": 1,
        "allowlisted_count": 0,
    }


def _run_layer1_wave(seed: int, cases: int = 36) -> bool:
    repo_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_root / 'src'}:{repo_root / 'tests'}",
        "CLIPROXYCLI_FUZZ_SEED": str(seed),
        "CLIPROXYCLI_FUZZ_CASES": str(cases),
    }
    cmd = [sys.executable, "-m", "pytest", "-q", "tests/test_diff_fuzz.py"]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    status = "PASS" if proc.returncode == 0 else "FAIL"
    tail = ""
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip().splitlines()
        if msg:
            tail = f" err={msg[-1][:120]}"
    print(
        f"[{status}] layer1_wave_s{seed} (cases={cases}, rc={proc.returncode}){tail}",
        flush=True,
    )
    return proc.returncode == 0


@dataclass(frozen=True)
class CampaignConfig:
    """Parameters for continuous resumable multi-hour fuzz campaigns."""

    seed: int
    duration_s: float
    workers: int
    providers: tuple[str, ...]
    bin_dir: str | None
    run_daemon: bool
    layer1_interval_s: float
    wave_s: float = 0.0
    signal_grace_s: float = 15.0
    is_aa: bool = False


class JobStream:
    """Deterministic resumable job generator (curated + daemon + random)."""

    def __init__(
        self,
        cfg: CampaignConfig,
        *,
        completed_ids: set[str] | None = None,
        completed_random_indices: set[int] | None = None,
        start_idx: int = 0,
    ) -> None:
        done = completed_ids or set()
        self._done_ids = set(done)
        self._done_rand = set(completed_random_indices or ())
        self._cfg = cfg
        self._rng = random.Random(cfg.seed)
        curated = (
            curated_aa_specs(cfg.seed, cfg.providers)
            if cfg.is_aa
            else curated_smoke_specs(cfg.seed, cfg.providers)
        )
        self._queue: list[_JobItem] = [
            (s.case_id, s.to_dict(), None) for s in curated if s.case_id not in done
        ]
        if (not cfg.is_aa) and cfg.run_daemon and "daemon_invariants" not in done:
            self._queue.append(("daemon_invariants", None, None))
        self._idx = 0
        while self._idx < start_idx:
            random_spec(
                self._rng,
                cfg.seed,
                self._idx,
                cfg.providers,
            )
            self._idx += 1

    def next_job(self) -> _JobItem:
        """Yield next uncompleted `(case_id, spec_dict_or_none, random_idx)`."""
        if self._queue:
            return self._queue.pop(0)
        while True:
            idx = self._idx
            spec = random_spec(
                self._rng,
                self._cfg.seed,
                idx,
                self._cfg.providers,
            )
            self._idx += 1
            cid = f"aa_{spec.case_id}" if self._cfg.is_aa else spec.case_id
            if idx in self._done_rand or cid in self._done_ids:
                continue
            sdoc = spec.to_dict()
            sdoc["case_id"] = cid
            return cid, sdoc, idx


def _submit_job(
    pool: ProcessPoolExecutor,
    job: _JobItem,
    ca_dir: Path,
    cfg: CampaignConfig,
) -> Future[dict[str, Any]]:
    _, sdoc, _ = job
    if sdoc is None:
        return pool.submit(worker_run_daemon, str(ca_dir), cfg.bin_dir)
    return pool.submit(worker_run_case, sdoc, str(ca_dir), cfg.bin_dir, cfg.is_aa)


def _init_worker(scratch: str | None = None) -> None:
    if os.getpid() != os.getpgrp():
        os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if scratch is not None:
        os.environ["TMPDIR"] = scratch
        tempfile.tempdir = scratch
    parent = multiprocessing.parent_process()
    if parent is not None:

        def stop_on_parent_exit() -> None:
            parent.join()
            os.killpg(os.getpgrp(), signal.SIGKILL)

        threading.Thread(target=stop_on_parent_exit, daemon=True).start()


def _shutdown_pool(pool: ProcessPoolExecutor, force_kill: bool) -> None:
    if force_kill:
        workers = dict(getattr(pool, "_processes", {}) or {})
        for pid, proc in workers.items():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
            if proc.is_alive():
                proc.kill()
    pool.shutdown(wait=True, cancel_futures=True)


def _record_case(
    tracker: LiveTracker,
    job: _JobItem,
    future: Future[dict[str, Any]],
    is_aa: bool,
    stop_signals: Sequence[_StopSignal],
) -> None:
    cid, spec, idx = job
    try:
        result = future.result()
    except Exception as exc:
        if stop_signals and isinstance(exc, (BrokenProcessPool, CancelledError)):
            return
        result = crash_result(cid, spec, exc, is_aa=is_aa)
    tracker.record_case(result, random_idx=idx)


def _record_wave(
    tracker: LiveTracker,
    seed: int,
    future: Future[bool],
    stop_signals: Sequence[_StopSignal],
) -> None:
    try:
        ok = future.result()
    except Exception as exc:
        if stop_signals and isinstance(exc, (BrokenProcessPool, CancelledError)):
            return
        ok = False
    tracker.record_layer1_wave(seed, ok)


class _WorkerPool:
    """Worker processes where each job has `CASE_TIMEOUT_S` from its own start.

    A late job keeps its worker, so the processes are replaced once the others end.
    """

    def __init__(self, workers: int, scratch: str) -> None:
        self.running: dict[Future[Any], tuple[_JobItem | None, float]] = {}
        self._workers = workers
        self._scratch = scratch
        self._start()

    def _start(self) -> None:
        self._stalled = False
        self.executor = ProcessPoolExecutor(
            max_workers=self._workers,
            initializer=partial(_init_worker, self._scratch),
        )

    def make_room(self) -> bool:
        """Return whether a worker is free, replacing stalled workers if possible."""
        if self._stalled and not self.running:
            self.close()
            self._start()
        return not self._stalled and len(self.running) < self._workers

    def track(self, job: _JobItem | None, future: Future[Any]) -> None:
        """Start the time limit of a submitted case, or of a Layer 1 wave (`None`)."""
        self.running[future] = (job, time.monotonic() + CASE_TIMEOUT_S)

    def collect(
        self, stop_by: float | None
    ) -> list[tuple[_JobItem | None, Future[Any]]]:
        """Wait briefly, then return finished jobs and a timeout for each late one."""
        end = min(e for _, e in self.running.values()) if stop_by is None else stop_by
        done, _ = wait(
            list(self.running),
            timeout=max(0.0, min(0.2, end - time.monotonic())),
            return_when=FIRST_COMPLETED,
        )
        ended = [(self.running.pop(f)[0], f) for f in done]
        if stop_by is not None:
            return ended
        now = time.monotonic()
        for future in [f for f, (_, e) in self.running.items() if now >= e]:
            self._stalled = True
            late: Future[Any] = Future()
            late.set_exception(TimeoutError(f"worker exceeded {CASE_TIMEOUT_S:g} s"))
            ended.append((self.running.pop(future)[0], late))
        return ended

    def close(self) -> None:
        """Stop the workers, killing any that still hold a job."""
        broken = getattr(self.executor, "_broken", False)
        _shutdown_pool(self.executor, bool(self.running or self._stalled or broken))


def _drive_pool(
    cfg: CampaignConfig,
    ca_dir: Path,
    tracker: LiveTracker,
    submit_by: float,
    stop_signals: list[_StopSignal],
) -> None:
    stream = JobStream(
        cfg,
        completed_ids=tracker.completed_case_ids,
        completed_random_indices=tracker.completed_random_indices,
        start_idx=tracker.next_random_idx,
    )
    interval = (
        cfg.layer1_interval_s
        if not cfg.is_aa and cfg.layer1_interval_s > 0
        else float("inf")
    )
    seed = cfg.seed + tracker.layer1_waves["total"] * 1009
    with tempfile.TemporaryDirectory(prefix="wf-") as scratch:
        pool = _WorkerPool(max(1, cfg.workers), scratch)
        try:
            while len(stop_signals) < 2:
                while (
                    not stop_signals
                    and time.monotonic() < submit_by
                    and pool.make_room()
                ):
                    try:
                        count, elapsed = tracker.last_layer1
                        cases = sum(job is not None for job, _ in pool.running.values())
                        if (
                            cases == len(pool.running)
                            and tracker.total + cases > count
                            and tracker.elapsed_s() >= elapsed + interval
                        ):
                            seed += 1009
                            pool.track(
                                None, pool.executor.submit(_run_layer1_wave, seed)
                            )
                        else:
                            job = stream.next_job()
                            pool.track(
                                job, _submit_job(pool.executor, job, ca_dir, cfg)
                            )
                    except (BrokenProcessPool, EOFError, OSError):
                        if stop_signals:
                            break
                        raise
                if not pool.running:
                    break
                stop_by = stop_signals[0][1] if stop_signals else None
                for ended, result in pool.collect(stop_by):
                    if ended is None:
                        _record_wave(tracker, seed, result, stop_signals)
                    else:
                        _record_case(tracker, ended, result, cfg.is_aa, stop_signals)
                if stop_by is not None and time.monotonic() >= stop_by:
                    break
        finally:
            pool.close()


def run_continuous_campaign(
    cfg: CampaignConfig, ca_dir: Path, tracker: LiveTracker
) -> dict[str, Any]:
    """Run resumable parallel fuzzing safely across SIGTERM/SIGKILL/waves."""
    rem_total = max(0.0, cfg.duration_s - tracker.elapsed_s())
    if rem_total <= 0.0:
        tracker.stop_reason = "duration_complete"
        tracker.flush_status()
        return tracker.status_doc()
    wave_budget = min(rem_total, cfg.wave_s) if cfg.wave_s > 0 else rem_total
    is_partial_wave = cfg.wave_s > 0 and cfg.wave_s < rem_total
    submit_by = time.monotonic() + wave_budget
    stop_signals: list[_StopSignal] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_signals.append((signum, time.monotonic() + cfg.signal_grace_s))

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    try:
        _drive_pool(cfg, ca_dir, tracker, submit_by, stop_signals)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    if stop_signals:
        tracker.stop_reason = f"signal:{stop_signals[0][0]}"
    elif is_partial_wave and tracker.elapsed_s() < cfg.duration_s:
        tracker.stop_reason = "wave_complete"
    else:
        tracker.stop_reason = "duration_complete"
    tracker.flush_status()
    return tracker.status_doc()
