"""Unit tests for crash-safe WAL resume, SIGTERM handling, and wave budgets."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from _wire_fuzz_fakes import fake_case, fixed_fuzz_tempdirs, simulated_campaign
from e2e import wire_fuzz as fuzz_cli
from e2e import wire_fuzz_campaign as camp
from e2e.wire_fuzz_recheck_policy import (
    DEFAULT_TIMEOUT_GRACE_S,
    DEFAULT_UTC_MIDNIGHT_BUFFER_S,
)
from e2e.wire_fuzz_spec import CASE_TIMEOUT_S
from e2e.wire_fuzz_tracker import LiveTracker, TrackerConfig


def test_wal_resume_recovers_truncated_sigkill_tail(tmp_path: Path) -> None:
    t1 = LiveTracker(
        tmp_path,
        TrackerConfig("campaign", seed=42, target_duration_s=100.0),
    )
    t1.record_case(fake_case("smoke_cx_host_oneshot"))
    t1.record_case(
        fake_case("fuzz_s42_i00000_cx_host_oneshot_fresh", passed=False),
        random_idx=0,
    )
    t1.record_case(
        fake_case("fuzz_s42_i00003_cl_sandbox_oneshot"),
        random_idx=3,
    )
    t1.record_layer1_wave(1051, True)
    t1.record_layer1_wave(2060, False)

    wal = tmp_path / "progress.jsonl"
    valid_size = wal.stat().st_size
    with open(wal, "ab") as fh:
        fh.write(b'{"record_type":"case","case_id":"partial_sigkill')
    (tmp_path / "status.json").write_text("{corrupt", encoding="utf-8")

    t2 = LiveTracker(
        tmp_path,
        TrackerConfig("campaign", seed=42, target_duration_s=100.0, resume=True),
    )
    assert wal.stat().st_size == valid_size
    assert t2.truncated_tail_bytes > 0
    assert t2.total == 3
    assert t2.passed == 2
    assert t2.failed == 1
    assert t2.next_random_idx == 1
    assert t2.completed_random_indices == {0, 3}
    assert "smoke_cx_host_oneshot" in t2.completed_case_ids
    assert "fuzz_s42_i00000_cx_host_oneshot_fresh" in t2.reproducers
    assert "body_diff|POST chatgpt.com/backend-api/codex/responses" in t2.clusters
    assert t2.layer1_waves == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "last_seed": 2060,
    }
    doc = t2.status_doc()
    assert doc["next_random_idx"] == 1
    assert doc["total"] == 3


@pytest.mark.parametrize("status", ["intact", None, "{corrupt"])
def test_resume_checks_campaign_identity_in_progress(
    tmp_path: Path, status: str | None
) -> None:
    cfg = TrackerConfig("campaign", 42, providers=("codex",))
    tracker = LiveTracker(tmp_path, cfg)
    tracker.record_layer1_wave(51, True)
    tracker.record_case(fake_case("done"), random_idx=0)
    path = tmp_path / "status.json"
    if status is None:
        path.unlink()
    elif status != "intact":
        path.write_text(status)
    resume = replace(cfg, resume=True)
    for other in (
        replace(resume, seed=1),
        replace(resume, suite="aa_campaign"),
        replace(resume, providers=("agy",)),
    ):
        with pytest.raises(ValueError, match="checkpoint mismatch"):
            LiveTracker(tmp_path, other)
    assert LiveTracker(tmp_path, resume).next_random_idx == 1


def test_suite_record_case_infers_random_idx_from_case_id(tmp_path: Path) -> None:
    cfg = TrackerConfig("fuzz", 42)
    tracker = LiveTracker(tmp_path, cfg)
    tracker.record_case(fake_case("fuzz_s42_i00000_cx_host_oneshot_fresh"))
    tracker.record_case(fake_case("fuzz_s42_i00002_cl_sandbox_oneshot"))
    assert tracker.completed_random_indices == {0, 2}
    assert tracker.next_random_idx == 1
    assert tracker.status_doc()["next_random_idx"] == 1
    resumed = LiveTracker(tmp_path, replace(cfg, resume=True))
    assert resumed.completed_random_indices == {0, 2}
    assert resumed.next_random_idx == 1


def test_job_stream_fast_forward_matches_uninterrupted_rng() -> None:
    cfg = camp.CampaignConfig(
        seed=12345,
        duration_s=60.0,
        workers=2,
        providers=("claude", "codex", "agy"),
        bin_dir=None,
        run_daemon=True,
        layer1_interval_s=0.0,
    )
    full = camp.JobStream(cfg)
    seen: list[tuple[str, dict[str, Any] | None, int | None]] = []
    completed: set[str] = set()
    while True:
        job = full.next_job()
        seen.append(job)
        if job[2] is not None and job[2] >= 4:
            break
        completed.add(job[0])
    expected_next = [full.next_job() for _ in range(5)]

    resumed = camp.JobStream(cfg, completed_ids=completed, start_idx=4)
    assert resumed.next_job() == seen[-1]
    got_next = [resumed.next_job() for _ in range(5)]
    assert got_next == expected_next


def test_case_finishes_after_wave_deadline(tmp_path: Path) -> None:
    cfg = camp.CampaignConfig(1, 1, 1, ("codex",), None, False, 0)
    with simulated_campaign(90):
        tracker = LiveTracker(tmp_path, TrackerConfig("campaign", 1))
        assert camp.run_continuous_campaign(cfg, tmp_path, tracker)["passed"] == 1


@pytest.mark.parametrize("workers", [1, 3])
def test_stalled_case_frees_its_worker_during_the_campaign(
    tmp_path: Path, workers: int
) -> None:
    cfg = camp.CampaignConfig(436, 1200, workers, ("codex",), None, False, 0)

    def seconds(n: int) -> float:
        return float("inf") if n == 0 else 60.0

    with simulated_campaign(seconds) as sim:
        tracker = LiveTracker(tmp_path, TrackerConfig("campaign", 436))
        status = camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert status["failed"] == 1
    assert status["total"] == len(sim.jobs)
    assert status["passed"] >= workers * (1200 - 2 * CASE_TIMEOUT_S) / 60
    assert len(sim.pools) == 2


def test_no_case_outlives_the_deadline_by_more_than_its_time_limit(
    tmp_path: Path,
) -> None:
    cfg = camp.CampaignConfig(439, 600, 2, ("codex",), None, False, 0)
    with simulated_campaign(float("inf")) as sim:
        tracker = LiveTracker(tmp_path, TrackerConfig("campaign", 439))
        camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert sim.now <= cfg.duration_s + CASE_TIMEOUT_S
    assert CASE_TIMEOUT_S < DEFAULT_TIMEOUT_GRACE_S <= DEFAULT_UTC_MIDNIGHT_BUFFER_S


@pytest.mark.parametrize(
    ("case_s", "reason"), [(30, "wave_complete"), (400, "duration_complete")]
)
def test_stop_reason_uses_time_after_the_last_case(
    tmp_path: Path, case_s: float, reason: str
) -> None:
    cfg = camp.CampaignConfig(437, 200, 1, ("codex",), None, False, 0, wave_s=100)
    with simulated_campaign(case_s):
        tracker = LiveTracker(
            tmp_path, TrackerConfig("campaign", 437, target_duration_s=200)
        )
        status = camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert status["stop_reason"] == reason
    assert (status["remaining_s"] == 0) == (reason == "duration_complete")


def test_wave_resume_and_sigterm_graceful_stop(tmp_path: Path) -> None:
    cfg = camp.CampaignConfig(77, 350, 1, ("codex",), None, False, 0, wave_s=120)
    track = TrackerConfig("campaign", seed=77, target_duration_s=350)
    with simulated_campaign():
        t1 = LiveTracker(tmp_path, track)
        st1 = camp.run_continuous_campaign(cfg, tmp_path, t1)
    assert st1["stop_reason"] == "wave_complete"
    assert st1["total"] == 4
    first_ids = set(t1.completed_case_ids)

    def stop() -> None:
        if sim.now == 0:
            os.kill(os.getpid(), signal.SIGTERM)

    with simulated_campaign(10, on_wait=stop) as sim:
        t2 = LiveTracker(tmp_path, replace(track, resume=True))
        assert t2.total == st1["total"]
        st2 = camp.run_continuous_campaign(cfg, tmp_path, t2)
    assert st2["stop_reason"] == f"signal:{int(signal.SIGTERM)}"
    assert st2["total"] >= st1["total"] + 1
    assert first_ids.issubset(t2.completed_case_ids)
    disk_status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert disk_status["stop_reason"] == f"signal:{int(signal.SIGTERM)}"
    assert disk_status["total"] == st2["total"]


def test_out_of_order_sigkill_resume_replays_missing_lower_indices(
    tmp_path: Path,
) -> None:
    cfg = camp.CampaignConfig(
        seed=3210,
        duration_s=60.0,
        workers=3,
        providers=("claude", "codex", "agy"),
        bin_dir=None,
        run_daemon=True,
        layer1_interval_s=0.0,
    )
    ref = camp.JobStream(cfg)
    prefix_jobs: list[tuple[str, dict[str, Any] | None, int | None]] = []
    rand_jobs: dict[int, tuple[str, dict[str, Any] | None, int | None]] = {}
    while len(rand_jobs) < 7:
        job = ref.next_job()
        if job[2] is None:
            prefix_jobs.append(job)
        else:
            rand_jobs[job[2]] = job

    t1 = LiveTracker(
        tmp_path,
        TrackerConfig("campaign", seed=3210, target_duration_s=60.0),
    )
    for cid, sdoc, _ in prefix_jobs:
        if sdoc is None:
            t1.record_case(
                {
                    "case_id": cid,
                    "kind": "daemon",
                    "spec": None,
                    "passed": True,
                    "elapsed_s": 0.1,
                    "findings": [],
                    "active_count": 0,
                    "allowlisted_count": 0,
                }
            )
        else:
            t1.record_case(fake_case(cid))
    for idx in (4, 0, 2):
        t1.record_case(fake_case(rand_jobs[idx][0]), random_idx=idx)

    t2 = LiveTracker(
        tmp_path,
        TrackerConfig("campaign", seed=3210, target_duration_s=60.0, resume=True),
    )
    assert t2.next_random_idx == 1
    assert t2.completed_random_indices == {0, 2, 4}

    resumed = camp.JobStream(
        cfg,
        completed_ids=t2.completed_case_ids,
        completed_random_indices=t2.completed_random_indices,
        start_idx=t2.next_random_idx,
    )
    got = [resumed.next_job() for _ in range(4)]
    assert got == [rand_jobs[1], rand_jobs[3], rand_jobs[5], rand_jobs[6]]

    t2.record_case(fake_case(rand_jobs[1][0]), random_idx=1)
    assert t2.next_random_idx == 3
    t2.record_case(fake_case(rand_jobs[3][0]), random_idx=3)
    assert t2.next_random_idx == 5


def _run_cli_campaign_with_layer1(
    tmp_path: Path, tag: str, layer1_ok: bool
) -> tuple[int, Path]:
    out_dir = tmp_path / f"out-{tag}"
    ca_dir = tmp_path / f"ca-{tag}"
    argv = [
        "--duration-s",
        "250",
        "--layer1-interval-s",
        "1e-9",
        "--workers",
        "1",
        "--providers",
        "codex",
        "--no-daemon",
        "--seed",
        "318",
    ]
    with (
        fixed_fuzz_tempdirs(out_dir, ca_dir),
        simulated_campaign(),
        mock.patch.object(camp, "_run_layer1_wave", return_value=layer1_ok),
    ):
        rc = fuzz_cli.main(argv)
    return rc, out_dir


def test_campaign_layer1_wave_failure_exits_nonzero_and_keeps_temp_out_dir(
    tmp_path: Path,
) -> None:
    rc_fail, out_fail = _run_cli_campaign_with_layer1(tmp_path, "fail", False)
    assert rc_fail == 1
    assert out_fail.exists()
    summary = json.loads((out_fail / "summary.json").read_text(encoding="utf-8"))
    assert summary["passed"] >= summary["layer1_waves"]["total"]
    assert summary["failed"] == 0
    assert summary["layer1_waves"]["failed"] >= 1

    rc_ok, out_ok = _run_cli_campaign_with_layer1(tmp_path, "ok", True)
    assert rc_ok == 0
    assert not out_ok.exists()


def test_issue_125_init_worker_isolates_session_and_resets_signals() -> None:
    calls: list[tuple[int, Any]] = []
    with (
        mock.patch.object(camp.os, "getpid", return_value=200),
        mock.patch.object(camp.os, "getpgrp", return_value=100),
        mock.patch.object(camp.os, "setsid") as setsid_mock,
        mock.patch.object(
            camp.signal,
            "signal",
            side_effect=lambda sig, h: calls.append((int(sig), h)),
        ),
    ):
        camp._init_worker()
    setsid_mock.assert_called_once_with()
    assert (int(signal.SIGTERM), signal.SIG_DFL) in calls
    assert (int(signal.SIGINT), signal.SIG_DFL) in calls


_HANG_S = 120.0

_PG_PROBE_SCRIPT = """
import os, pathlib, signal, subprocess, sys, tempfile
from unittest import mock
from e2e import wire_fuzz_campaign as camp
from e2e.wire_fuzz_tracker import LiveTracker, TrackerConfig


def _probe_worker(
    case_id: str, spec_dict: dict, ready_dir: str, sleep_s: float
) -> dict:
    child_code = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGINT, lambda *_: sys.exit(1)); "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text("
        "f'{os.getpid()}:{os.getpgrp()}', encoding='utf-8'); "
        "time.sleep(float(sys.argv[2]))"
    )
    marker = pathlib.Path(ready_dir) / f"{os.getpid()}.ready"
    case = pathlib.Path(tempfile.mkdtemp(prefix="cpxfuzz-probe-"))
    marker.with_suffix(".scratch").write_text(str(case.resolve().parent))
    case.rmdir()
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(marker), str(sleep_s)], check=False
    )
    ok = proc.returncode == 0
    return {"case_id": case_id, "spec": spec_dict, "passed": ok}


def _probe_layer1(seed: int) -> bool:
    return _probe_worker("pytest", {}, sys.argv[2], float(sys.argv[3]))["passed"]


def main() -> int:
    out_dir = pathlib.Path(sys.argv[1])
    ready_dir = sys.argv[2]
    sleep_s = float(sys.argv[3])
    cfg = camp.CampaignConfig(
        seed=125,
        duration_s=3000.0,
        workers=2,
        providers=("codex",),
        bin_dir=None,
        run_daemon=False,
        layer1_interval_s=0.01 if sleep_s > 1 else 0,
        signal_grace_s=60.0 if sleep_s < 1 else 0.25,
        wave_s=float(sys.argv[4]),
    )
    tracker = LiveTracker(
        out_dir,
        TrackerConfig("campaign", seed=125, target_duration_s=3000.0),
    )

    def _submit(pool, job, ca_dir, c):
        del ca_dir, c
        cid, sdoc, _ = job
        return pool.submit(_probe_worker, cid, sdoc, ready_dir, sleep_s)

    tracker.prior_elapsed_s = 1.0
    if cfg.wave_s:
        ready = pathlib.Path(ready_dir)
        camp.time = mock.Mock(
            monotonic=lambda: 1e3 if len(list(ready.glob("*.ready"))) == 2 else 0.0
        )
    with (
        mock.patch.object(camp, "_submit_job", _submit),
        mock.patch.object(camp, "_run_layer1_wave", _probe_layer1),
    ):
        camp.run_continuous_campaign(cfg, out_dir, tracker)
    return 0 if tracker.total_failed() == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
"""


def _pid_exited(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    if not Path("/proc/self/stat").is_file():
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return True
    rparen = stat.rfind(")")
    return rparen != -1 and stat[rparen + 1 :].lstrip()[:1] in {"Z", "X"}


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL, None])
def test_campaign_stops_isolated_worker_groups(
    tmp_path: Path, sig: signal.Signals | None
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = tmp_path / "pg_probe.py"
    script.write_text(_PG_PROBE_SCRIPT, encoding="utf-8")
    out_dir = tmp_path / "out"
    ready_dir = tmp_path / "workers"
    ready_dir.mkdir()
    env = {
        **os.environ,
        "TMPDIR": str(ready_dir),
        "PYTHONPATH": f"{tmp_path}:{repo_root / 'src'}:{repo_root / 'tests'}",
    }
    sleep_s = "0.15" if sig == signal.SIGINT else "600.0"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(script),
            str(out_dir),
            str(ready_dir),
            sleep_s,
            "3" if sig is None else "0",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + _HANG_S
        while len(list(ready_dir.glob("*.ready"))) < 2:
            assert time.monotonic() < deadline, "workers did not start in time"
            assert proc.poll() is None, f"campaign exited early: {proc.communicate()}"
            time.sleep(0.01)
        if sig is not None:
            os.killpg(proc.pid, sig)
        _, stderr = proc.communicate(timeout=_HANG_S)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=_HANG_S)

    if sig == signal.SIGKILL:
        assert proc.returncode == -sig
    else:
        assert proc.returncode == int(sig is None), stderr
        status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
        reason = f"signal:{int(sig)}" if sig else "wave_complete"
        assert status["stop_reason"] == reason
        assert status["failed"] == int(sig is None)
        assert status["layer1_waves"]["failed"] == int(sig is None)
        assert (out_dir / "failures").exists() == (sig is None)
        if sig == signal.SIGINT:
            assert status["passed"] >= 2
    _assert_workers_gone(ready_dir, proc.pid)
    scratch = Path(next(ready_dir.glob("*.scratch")).read_text())
    if sig == signal.SIGKILL:
        scratch.rmdir()
    else:
        assert not scratch.exists()
    assert scratch.parent == ready_dir


def _assert_workers_gone(ready_dir: Path, parent_pid: int) -> None:
    for marker in ready_dir.glob("*.ready"):
        worker_pid = int(marker.stem)
        child_pid_s, child_pgid_s = marker.read_text(encoding="utf-8").split(":", 1)
        assert int(child_pgid_s) == worker_pid
        assert int(child_pgid_s) != parent_pid
        for pid in (worker_pid, int(child_pid_s)):
            wait_end = time.monotonic() + _HANG_S
            while time.monotonic() < wait_end:
                if _pid_exited(pid):
                    break
                time.sleep(0.01)
            else:
                pytest.fail(f"pid {pid} still alive after shutdown")


def test_failed_layer1_during_pid_stop(tmp_path: Path) -> None:
    def stop_and_fail(*args: Any) -> bool:
        os.kill(os.getpid(), signal.SIGTERM)
        return False

    cfg = camp.CampaignConfig(1, 500, 1, ("codex",), None, False, 1)
    with (
        simulated_campaign(),
        mock.patch.object(camp, "_run_layer1_wave", stop_and_fail),
    ):
        tracker = LiveTracker(tmp_path, TrackerConfig("campaign", 1))
        doc = camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert doc["layer1_waves"]["failed"] == 1
