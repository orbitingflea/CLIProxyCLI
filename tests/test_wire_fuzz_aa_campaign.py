"""Unit tests for resumable continuous A-vs-A fuzz campaigns."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from _wire_fuzz_fakes import simulated_campaign
from e2e import wire_fuzz as fuzz_cli
from e2e import wire_fuzz_campaign as camp
from e2e import wire_fuzz_spec as spec_mod
from e2e.wire_fuzz_tracker import LiveTracker, TrackerConfig


def test_aa_job_stream_uses_curated_aa_skips_daemon_and_resumes() -> None:
    provs = ("claude", "codex", "agy")
    cfg = camp.CampaignConfig(
        seed=909,
        duration_s=60.0,
        workers=2,
        providers=provs,
        bin_dir=None,
        run_daemon=True,
        layer1_interval_s=10.0,
        is_aa=True,
    )
    expected_curated = [s.case_id for s in spec_mod.curated_aa_specs(909, provs)]
    ref = camp.JobStream(cfg)
    curated_jobs = [ref.next_job() for _ in expected_curated]
    assert [j[0] for j in curated_jobs] == expected_curated
    assert all(j[1] is not None and j[2] is None for j in curated_jobs)
    assert "daemon_invariants" not in [j[0] for j in curated_jobs]

    rand_jobs = [ref.next_job() for _ in range(5)]
    assert [j[2] for j in rand_jobs] == [0, 1, 2, 3, 4]
    assert all(j[0].startswith("aa_fuzz_s909_i") for j in rand_jobs)
    assert all(j[1] is not None and j[1]["case_id"] == j[0] for j in rand_jobs)
    resumed = camp.JobStream(
        cfg,
        completed_ids={j[0] for j in curated_jobs} | {rand_jobs[0][0], rand_jobs[2][0]},
        completed_random_indices={0, 2},
        start_idx=1,
    )
    assert [resumed.next_job() for _ in range(3)] == [
        rand_jobs[1],
        rand_jobs[3],
        rand_jobs[4],
    ]


def test_cli_aa_campaign_wave_resume_disables_daemon_and_layer1(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "aa-out"
    l1_spy = mock.MagicMock(return_value=True)
    base_argv = [
        "--duration-s",
        "350",
        "--wave-s",
        "120",
        "--layer1-interval-s",
        "0.01",
        "--workers",
        "1",
        "--providers",
        "codex",
        "--seed",
        "515",
        "--out-dir",
        str(out_dir),
    ]
    with (
        mock.patch.object(fuzz_cli, "init_ca_dir"),
        simulated_campaign() as sim,
        mock.patch.object(camp, "_run_layer1_wave", l1_spy),
    ):
        rc1 = fuzz_cli.main(["--suite", "aa", *base_argv])
        assert rc1 == 0
        st1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert st1["suite"] == "aa_campaign"
        assert st1["stop_reason"] == "wave_complete"
        assert st1["total"] == 4

        rc2 = fuzz_cli.main(["--check-aa", "--resume", *base_argv])
        assert rc2 == 0
        st2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    assert st2["suite"] == "aa_campaign"
    assert st2["total"] == 8
    assert st2["layer1_waves"]["total"] == 0
    assert l1_spy.call_count == 0
    assert all(fn is camp.worker_run_case and is_aa for fn, _, _, _, is_aa in sim.jobs)
    all_ids = [job[1]["case_id"] for job in sim.jobs]
    assert len(all_ids) == len(set(all_ids)) == st2["total"]
    assert all(cid.startswith("aa_") for cid in all_ids)
    wal_lines = [
        json.loads(ln)
        for ln in (out_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(wal_lines) == st2["total"]
    assert all(rec["kind"] == "aa_self_check" for rec in wal_lines)


def test_aa_campaign_worker_crash_writes_aa_replayable_reproducer(
    tmp_path: Path,
) -> None:
    cfg = camp.CampaignConfig(
        seed=88,
        duration_s=50,
        workers=1,
        providers=("codex",),
        bin_dir=None,
        run_daemon=False,
        layer1_interval_s=0.0,
        is_aa=True,
    )
    with simulated_campaign(outcome=mock.Mock(side_effect=RuntimeError("boom"))):
        tracker = LiveTracker(
            tmp_path,
            TrackerConfig("aa_campaign", seed=88, target_duration_s=50),
        )
        st = camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert st["failed"] >= 1
    repro_path = Path(next(iter(st["reproducers"].values())))
    repro_doc = json.loads(repro_path.read_text(encoding="utf-8"))
    assert repro_doc["kind"] == "aa_self_check"
    specs, run_daemon, is_aa = fuzz_cli._load_replay(repro_path)
    assert len(specs) == 1
    assert not run_daemon
    assert is_aa is True


def test_replay_rejects_only_a_direct_mode_scenario(tmp_path: Path) -> None:
    spec = spec_mod.curated_smoke_specs(1, ("codex",))[0]
    repro = tmp_path / "repro.json"

    def _replay(kind: str, proxy_mode: bool) -> list[spec_mod.WireFuzzSpec]:
        doc = {"kind": kind, "spec": {**spec.to_dict(), "proxy_mode": proxy_mode}}
        repro.write_text(json.dumps(doc), encoding="utf-8")
        return fuzz_cli._load_replay(repro)[0]

    assert _replay("wire_diff", True) == [spec]
    assert _replay("aa_self_check", False) == [spec]
    with pytest.raises(ValueError, match="direct mode"):
        _replay("wire_diff", False)
