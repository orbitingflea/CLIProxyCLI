"""Recheck runner edge cases: mismatch handling, relative paths, signals, and jitter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from _wire_fuzz_fakes import write_exec, write_recheck_result
from e2e.wire_fuzz_campaign import CampaignConfig
from e2e.wire_fuzz_recheck import RunHooks, main, run_recheck
from e2e.wire_fuzz_recheck_exec import (
    _SIGTERM_GRACE_S,
    build_exec_provider_cmd,
    build_wire_fuzz_cmd,
    execute_provider_recheck,
    probe_versions_via_runner,
    prune_passing_runs,
    run_provider_via_runner,
)
from e2e.wire_fuzz_recheck_io import RecheckConfig, load_state
from e2e.wire_fuzz_recheck_policy import ProbeResult


def _make_fake_repo(tmp_path: Path, wire_fuzz_body: str) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests" / "e2e").mkdir(parents=True)
    (repo / "tests" / "e2e" / "wire_fuzz.py").write_text(
        wire_fuzz_body, encoding="utf-8"
    )
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "agy", 'echo "1.5.30"')
    return repo, bin_dir


def test_version_mismatch_and_nonzero_runner_exit_not_pruned(
    tmp_path: Path,
) -> None:
    clock = [1_797_219_000.0]

    def probe(p: str) -> ProbeResult:
        return ProbeResult(p, True, "1.5.31", (), "1.5.31")

    def stale_exec(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del seed
        return write_recheck_result(
            run_dir, ProbeResult(p, True, "1.5.30", (), "1.5.30")
        )

    state_dir = tmp_path / "state"
    cfg = RecheckConfig(providers=("agy",), state_dir=state_dir, keep_passing_runs=0)
    rc, rep = run_recheck(
        cfg,
        hooks=RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=stale_exec),
    )
    assert rc == 1
    assert rep["providers"]["agy"]["outcome"] == "version_mismatch"
    st = load_state(state_dir / "state.json")["agy"]
    assert st.last_passed_version is None
    assert st.last_attempt_status == "version_mismatch"
    runs_dir = state_dir / "runs"
    dirs = [d for d in runs_dir.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    saved = json.loads((dirs[0] / "provider_result.json").read_text(encoding="utf-8"))
    assert saved["passed"] is False
    assert saved["outcome"] == "version_mismatch"
    assert prune_passing_runs(runs_dir, keep=0) == []
    assert dirs[0].is_dir()

    # Nonzero runner exit after disk result wrote passed=True also persists.
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    run_dir = fake_repo / ".runs" / "r_exit"
    runner = write_exec(
        tmp_path / "bad_exit_runner.sh",
        f'mkdir -p "{run_dir}"\n'
        f'printf \'{{"provider":"agy","passed":true,"reproducers":[]}}\' '
        f'> "{run_dir}/provider_result.json"\n'
        "exit 7",
    )
    runner_cfg = RecheckConfig(
        providers=("agy",),
        python_bin=sys.executable,
        runner_cmd=(str(runner),),
    )
    res = run_provider_via_runner(
        "agy", run_dir, runner_cfg, seed=1, repo_root=fake_repo
    )
    assert res["passed"] is False
    persisted = json.loads(
        (run_dir / "provider_result.json").read_text(encoding="utf-8")
    )
    assert persisted["passed"] is False
    assert prune_passing_runs(fake_repo / ".runs", keep=0) == []
    assert run_dir.is_dir()


def test_execute_provider_recheck_resolves_relative_run_dir_from_other_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, bin_dir = _make_fake_repo(
        tmp_path,
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "fdir = out / 'failures'\n"
        "fdir.mkdir(exist_ok=True)\n"
        "repro = fdir / 'case1.json'\n"
        "repro.write_text('{\"case_id\":\"case1\"}', encoding='utf-8')\n"
        "summary = {'total': 2, 'passed': 1, 'failed': 1, "
        "'stop_reason': 'duration_complete', 'reproducers': {'case1': str(repro)}}\n"
        "(out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
        "sys.exit(1)\n",
    )
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    cfg = RecheckConfig(
        providers=("agy",),
        duration_s=60.0,
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
    )
    res = execute_provider_recheck("agy", Path("rel_run"), cfg, seed=7, repo_root=repo)
    assert res["passed"] is False
    assert res["wire_fuzz"]["total"] == 2
    assert res["wire_fuzz"]["failed_cases"] == 1
    assert len(res["reproducers"]) == 1
    assert (
        Path(res["reproducers"][0]).resolve().parent
        == (other_cwd / "rel_run" / "wire_fuzz" / "failures").resolve()
    )


def test_interrupted_campaign_and_missing_summary_fail_closed_while_smoke_passes(
    tmp_path: Path,
) -> None:
    # Aborted campaign exits 0 with stop_reason='signal:15' and failed=0 -> must fail.
    repo_sig, bin_dir = _make_fake_repo(
        tmp_path / "sig",
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "summary = {'total': 4, 'passed': 4, 'failed': 0, 'stop_reason': 'signal:15'}\n"
        "(out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
        "sys.exit(0)\n",
    )
    cfg_sig = RecheckConfig(
        providers=("agy",),
        duration_s=600.0,
        state_dir=tmp_path / "state_sig",
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        allow_utc_midnight=True,
    )
    rc_sig, rep_sig = run_recheck(cfg_sig, hooks=RunHooks(repo_root=repo_sig))
    assert rc_sig == 1
    assert rep_sig["providers"]["agy"]["outcome"] == "failed"
    assert "signal:15" in (rep_sig["providers"]["agy"]["error"] or "")
    assert (
        load_state(tmp_path / "state_sig" / "state.json")["agy"].last_passed_version
        is None
    )

    # Exit 0 without summary.json -> must fail.
    repo_nosum, bin_dir2 = _make_fake_repo(
        tmp_path / "nosum", "import sys; sys.exit(0)\n"
    )
    cfg_nosum = RecheckConfig(
        providers=("agy",),
        duration_s=600.0,
        bin_dir=str(bin_dir2),
        python_bin=sys.executable,
    )
    res_nosum = execute_provider_recheck(
        "agy", tmp_path / "run_nosum", cfg_nosum, seed=1, repo_root=repo_nosum
    )
    assert res_nosum["passed"] is False
    assert res_nosum["wire_fuzz"]["passed"] is False

    # Smoke suite (duration_s == 0) omits stop_reason in summary.json -> passes cleanly.
    repo_smoke, bin_dir3 = _make_fake_repo(
        tmp_path / "smoke",
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "summary = {'suite': 'smoke', 'total': 3, 'passed': 3, 'failed': 0}\n"
        "(out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
        "sys.exit(0)\n",
    )
    cfg_smoke = RecheckConfig(
        providers=("agy",),
        duration_s=0.0,
        bin_dir=str(bin_dir3),
        python_bin=sys.executable,
    )
    res_smoke = execute_provider_recheck(
        "agy", tmp_path / "run_smoke", cfg_smoke, seed=1, repo_root=repo_smoke
    )
    assert res_smoke["passed"] is True
    assert res_smoke["wire_fuzz"]["passed"] is True


def test_sigterm_grace_exceeds_campaign_signal_grace() -> None:
    campaign_cfg = CampaignConfig(
        seed=1,
        duration_s=600.0,
        workers=2,
        providers=("agy",),
        bin_dir=None,
        run_daemon=False,
        layer1_interval_s=0.0,
    )
    assert campaign_cfg.signal_grace_s < _SIGTERM_GRACE_S


def test_probe_via_runner_expands_provider_placeholder(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "codex", 'echo "codex-cli 0.177.4"')
    write_exec(bin_dir / "agy", 'echo "1.5.30"')
    seen_tags = tmp_path / "tags.log"
    wrapper = write_exec(
        tmp_path / "tag_runner.sh",
        f'tag="$2"\nprintf "%s\\n" "$tag" >> "{seen_tags}"\nshift 3\nexec "$@"',
    )
    cfg = RecheckConfig(
        providers=("codex", "agy"),
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        runner_cmd=(str(wrapper), "--tag", "{provider}", "--"),
        probe_via_runner=True,
    )
    probes = probe_versions_via_runner(cfg, repo_root)
    assert probes["codex"].ok and probes["codex"].version == "0.177.4"
    assert probes["agy"].ok and probes["agy"].version == "1.5.30"
    assert seen_tags.read_text(encoding="utf-8").splitlines() == ["codex", "agy"]


def test_pass_start_anchor_prevents_daily_drift_while_midnight_guard_stays_live(
    tmp_path: Path,
) -> None:
    day1_0330 = 1_797_219_000.0  # 2026-12-14T03:30:00Z
    clock = [day1_0330]
    probe_delay = [5.0]
    versions = {"claude": "2.1.346", "codex": "0.177.4"}
    executed: list[tuple[str, str]] = []

    def probe(p: str) -> ProbeResult:
        clock[0] += probe_delay[0]
        return ProbeResult(p, True, versions[p], (), versions[p])

    def executor(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del seed
        executed.append((p, versions[p]))
        clock[0] += 600.0
        return write_recheck_result(
            run_dir, ProbeResult(p, True, versions[p], (), versions[p])
        )

    cfg = RecheckConfig(
        providers=("claude", "codex"),
        state_dir=tmp_path / "state",
        duration_s=600.0,
        cooldown_s=86400.0,
    )
    hooks = RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=executor)
    rc1, _ = run_recheck(cfg, hooks=hooks)
    assert rc1 == 0
    assert executed == [("claude", "2.1.346"), ("codex", "0.177.4")]

    # Next day at exact 03:30:00Z with faster probe: only codex upgraded -> must run!
    clock[0] = day1_0330 + 86400.0
    probe_delay[0] = 1.0
    versions["codex"] = "0.178.0"
    rc2, rep2 = run_recheck(cfg, hooks=hooks)
    assert rc2 == 0
    assert rep2["providers"]["claude"]["action"] == "skip_unchanged"
    assert rep2["providers"]["codex"]["outcome"] == "passed"
    assert executed[-1] == ("codex", "0.178.0")

    # Live UTC midnight guard still defers a second provider pushed near 00:00Z.
    utc_2342 = (int(day1_0330 // 86400) + 1) * 86400.0 - 1080.0
    clock[0] = utc_2342
    probe_delay[0] = 0.0
    cfg_mid = RecheckConfig(
        providers=("claude", "codex"),
        state_dir=tmp_path / "state_mid",
        duration_s=600.0,
        utc_midnight_buffer_s=120.0,
        allow_utc_midnight=False,
    )
    rc_mid, rep_mid = run_recheck(cfg_mid, hooks=hooks)
    assert rc_mid == 0
    assert rep_mid["providers"]["claude"]["outcome"] == "passed"
    assert rep_mid["providers"]["codex"]["action"] == "skip_utc_midnight"
    st_mid = load_state(tmp_path / "state_mid" / "state.json")
    assert "codex" not in st_mid


def test_worker_modes_ignore_env_config_and_propagate_python_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "agy", 'echo "1.5.30"')
    # Env points to a missing/broken TOML path; worker modes must ignore it.
    monkeypatch.setenv("CLIPROXYCLI_RECHECK_CONFIG", str(tmp_path / "missing.toml"))

    rc = main(["--print-versions", "--providers", "agy", "--bin-dir", str(bin_dir)])
    assert rc == 0
    assert '"version":"1.5.30"' in capsys.readouterr().out

    # Runner subprocesses also strip CLIPROXYCLI_RECHECK_CONFIG from inherited env.
    pass_runner = write_exec(tmp_path / "exec_runner.sh", 'exec "$@"')
    cfg = RecheckConfig(
        providers=("agy",),
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        runner_cmd=(str(pass_runner),),
        probe_via_runner=True,
    )
    probes = probe_versions_via_runner(cfg, repo_root)
    assert probes["agy"].ok and probes["agy"].version == "1.5.30"

    wire_cmd = build_wire_fuzz_cmd("agy", str(tmp_path / "out"), cfg, seed=1)
    assert wire_cmd[0] == sys.executable
    assert "--python-bin" not in wire_cmd

    exec_cmd = build_exec_provider_cmd(
        "agy", tmp_path / "run", cfg, seed=1, repo_root=repo_root
    )
    assert "--python-bin" in exec_cmd
    assert exec_cmd[exec_cmd.index("--python-bin") + 1] == sys.executable


def test_missing_or_failed_executed_probe_fails_closed(tmp_path: Path) -> None:
    clock = [1_797_219_000.0]

    def probe(p: str) -> ProbeResult:
        return ProbeResult(p, True, "1.5.31", (), "1.5.31")

    for name, payload in [
        ("missing_probe", {"provider": "agy", "passed": True, "reproducers": []}),
        (
            "failed_probe",
            {
                "provider": "agy",
                "passed": True,
                "executed_probe": {
                    "provider": "agy",
                    "ok": False,
                    "error": "agy binary not found",
                },
                "reproducers": [],
            },
        ),
    ]:

        def _exec(
            p: str, run_dir: Path, seed: int, doc: dict[str, Any] = payload
        ) -> dict[str, Any]:
            del p, seed
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "provider_result.json").write_text(
                json.dumps(doc), encoding="utf-8"
            )
            return dict(doc)

        state_dir = tmp_path / name
        cfg = RecheckConfig(providers=("agy",), state_dir=state_dir)
        rc, rep = run_recheck(
            cfg,
            hooks=RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=_exec),
        )
        assert rc == 1
        assert rep["providers"]["agy"]["outcome"] == "error"
        st = load_state(state_dir / "state.json")["agy"]
        assert st.last_passed_version is None
        assert st.last_passed_fingerprint is None
        assert st.last_attempt_status == "error"
        assert prune_passing_runs(state_dir / "runs", keep=0) == []


def test_daily_cron_startup_jitter_does_not_skip_next_day_recheck(
    tmp_path: Path,
) -> None:
    day1_0330 = 1_797_219_000.0  # 2026-12-14T03:30:00Z
    clock = [day1_0330 + 0.85]  # Cold startup + lock acquisition took 850ms.
    versions = {"claude": "2.1.346", "codex": "0.177.4"}
    fail_once = {"codex": True}
    executed: list[tuple[str, str]] = []

    def probe(p: str) -> ProbeResult:
        return ProbeResult(p, True, versions[p], (), versions[p])

    def executor(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del seed
        executed.append((p, versions[p]))
        clock[0] += 600.0
        return write_recheck_result(
            run_dir,
            ProbeResult(p, True, versions[p], (), versions[p]),
            passed=not fail_once.pop(p, False),
        )

    cfg = RecheckConfig(
        providers=("claude", "codex"),
        state_dir=tmp_path / "state",
        duration_s=600.0,
        cooldown_s=86400.0,
    )
    hooks = RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=executor)

    # Day 1: claude passes v1, codex fails v1.
    rc1, rep1 = run_recheck(cfg, hooks=hooks)
    assert rc1 == 1
    assert rep1["providers"]["claude"]["outcome"] == "passed"
    assert rep1["providers"]["codex"]["outcome"] == "failed"

    # Day 2 at same 03:30Z wall-clock time with faster warm startup (120ms):
    # elapsed is 86399.27s (< 86400s). Upgraded claude and failed codex must both run.
    clock[0] = day1_0330 + 86400.0 + 0.12
    versions["claude"] = "2.1.347"
    rc2, rep2 = run_recheck(cfg, hooks=hooks)
    assert rc2 == 0
    assert rep2["providers"]["claude"]["action"] == "run"
    assert rep2["providers"]["codex"]["action"] == "run"
    assert rep2["providers"]["claude"]["outcome"] == "passed"
    assert rep2["providers"]["codex"]["outcome"] == "passed"
    assert executed == [
        ("claude", "2.1.346"),
        ("codex", "0.177.4"),
        ("claude", "2.1.347"),
        ("codex", "0.177.4"),
    ]
