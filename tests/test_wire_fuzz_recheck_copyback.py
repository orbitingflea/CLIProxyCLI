"""Regression tests for remapping copied-back remote runner paths (#277)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from _wire_fuzz_fakes import write_exec
from e2e.wire_fuzz_recheck import RunHooks, run_recheck
from e2e.wire_fuzz_recheck_exec import RESULT_MARKER, run_provider_via_runner
from e2e.wire_fuzz_recheck_io import RecheckConfig, load_state


def _make_remote_checkout(root: Path, wire_fuzz_body: str) -> tuple[Path, Path]:
    repo = root / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests" / "e2e").mkdir(parents=True)
    (repo / "tests" / "e2e" / "wire_fuzz.py").write_text(
        wire_fuzz_body, encoding="utf-8"
    )
    real_e2e = Path(__file__).resolve().parent / "e2e"
    for fname in (
        "__init__.py",
        "wire_fuzz_recheck.py",
        "wire_fuzz_recheck_exec.py",
        "wire_fuzz_recheck_io.py",
        "wire_fuzz_recheck_policy.py",
        "wire_fuzz_spec.py",
    ):
        shutil.copy2(real_e2e / fname, repo / "tests" / "e2e" / fname)
    bin_dir = root / "bin"
    write_exec(bin_dir / "agy", 'echo "1.5.30"')
    write_exec(bin_dir / "claude", 'echo "2.1.346 (Claude Code)"')
    return repo, bin_dir


def test_runner_copyback_from_remote_checkout_remaps_reproducer_paths(
    tmp_path: Path,
) -> None:
    remote_repo, bin_dir = _make_remote_checkout(
        tmp_path / "remote",
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "fdir = out / 'failures'\n"
        "fdir.mkdir(parents=True, exist_ok=True)\n"
        "repro = fdir / 'case_diff.json'\n"
        "repro.write_text('{\"case_id\":\"case_diff\"}', encoding='utf-8')\n"
        "summary = {'total': 2, 'passed': 1, 'failed': 1, "
        "'stop_reason': 'duration_complete', "
        "'reproducers': {'case_diff': str(repro)}}\n"
        "(out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
        "sys.exit(1)\n",
    )
    (remote_repo / "tests" / "test_claude_reset_credits_fuzz.py").write_text(
        "def test_ok() -> None:\n    assert True\n", encoding="utf-8"
    )

    local_repo = tmp_path / "local" / "repo"
    local_repo.mkdir(parents=True)
    runs_dir = local_repo / ".runs"
    state_dir = tmp_path / "state"
    runner = write_exec(
        tmp_path / "copyback_runner.sh",
        'out_dir="$2"\n'
        "shift 3\n"
        f'cd "{remote_repo}"\n'
        '"$@"\n'
        "rc=$?\n"
        f'mkdir -p "{local_repo}/$out_dir"\n'
        f'cp -R "{remote_repo}/$out_dir/." "{local_repo}/$out_dir/"\n'
        f'rm -rf "{remote_repo}/$out_dir"\n'
        "exit $rc",
    )
    cfg = RecheckConfig(
        providers=("claude",),
        duration_s=60.0,
        state_dir=state_dir,
        runs_dir=runs_dir,
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        runner_cmd=(str(runner), "--pull", "{out_dir}", "--"),
        allow_utc_midnight=True,
    )
    rc, rep = run_recheck(cfg, hooks=RunHooks(repo_root=local_repo))
    assert rc == 1
    assert rep["providers"]["claude"]["outcome"] == "failed"

    local_runs = [d for d in runs_dir.iterdir() if d.is_dir()]
    assert len(local_runs) == 1
    local_run = local_runs[0].resolve()
    expected_repro = local_run / "wire_fuzz" / "failures" / "case_diff.json"
    assert expected_repro.is_file()

    run_res = rep["providers"]["claude"]["run_result"]
    assert run_res["reproducers"] == [str(expected_repro)]
    assert run_res["run_dir"] == str(local_run)
    assert run_res["wire_fuzz"]["summary_path"] == str(
        local_run / "wire_fuzz" / "summary.json"
    )
    assert run_res["wire_fuzz"]["log"] == str(local_run / "wire_fuzz.log")
    assert run_res["credits_fuzz"]["log"] == str(local_run / "credits_fuzz.log")

    st = load_state(state_dir / "state.json")["claude"]
    assert st.last_reproducers == (str(expected_repro),)

    saved_res = json.loads(
        (local_run / "provider_result.json").read_text(encoding="utf-8")
    )
    assert saved_res["reproducers"] == [str(expected_repro)]
    assert saved_res["run_dir"] == str(local_run)

    saved_rep = json.loads((state_dir / "last_report.json").read_text(encoding="utf-8"))
    assert saved_rep["providers"]["claude"]["run_result"]["reproducers"] == [
        str(expected_repro)
    ]


def test_runner_copyback_fallback_marker_and_missing_remote_run_dir(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    local_run = repo / ".runs" / "marker_copy"
    copied_repro = local_run / "wire_fuzz" / "failures" / "case_m.json"
    copied_repro.parent.mkdir(parents=True)
    copied_repro.write_text('{"case_id":"case_m"}', encoding="utf-8")
    payload = json.dumps(
        {
            "provider": "agy",
            "passed": False,
            "reproducers": ["/other/remote/wire_fuzz/failures/case_m.json"],
        },
        separators=(",", ":"),
    )
    runner = write_exec(
        tmp_path / "marker_runner.sh",
        f"printf '%s\\n' '{RESULT_MARKER}{payload}'\nexit 1",
    )
    cfg = RecheckConfig(
        providers=("agy",),
        python_bin=sys.executable,
        runner_cmd=(str(runner),),
    )
    res = run_provider_via_runner("agy", local_run, cfg, seed=1, repo_root=repo)
    assert res["reproducers"] == [str(copied_repro.resolve())]


def test_runner_preserves_uncopied_remote_paths_and_rejects_symlink_escape(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    remote_run = "/remote/tmp/cliproxycli-recheck-agy-xyz"
    remote_repro = f"{remote_run}/wire_fuzz/failures/case_remote.json"
    payload = json.dumps(
        {
            "provider": "agy",
            "passed": False,
            "run_dir": remote_run,
            "reproducers": [remote_repro],
        },
        separators=(",", ":"),
    )
    stdout_runner = write_exec(
        tmp_path / "stdout_only.sh",
        f"printf '%s\\n' '{RESULT_MARKER}{payload}'\nexit 1",
    )
    cfg = RecheckConfig(
        providers=("agy",),
        python_bin=sys.executable,
        runner_cmd=(str(stdout_runner),),
    )
    res = run_provider_via_runner(
        "agy", tmp_path / "out_uncopied", cfg, seed=1, repo_root=repo
    )
    assert res["reproducers"] == [remote_repro]
    assert res["run_dir"] == remote_run

    # Symlink inside local failures/ pointing outside local_run must not be accepted.
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    escape_run = repo / ".runs" / "escape"
    escape_repro = escape_run / "wire_fuzz" / "failures" / "case_remote.json"
    escape_repro.parent.mkdir(parents=True)
    escape_repro.symlink_to(outside)
    (escape_run / "provider_result.json").write_text(payload, encoding="utf-8")
    noop_runner = write_exec(tmp_path / "noop.sh", "exit 1")
    esc_cfg = RecheckConfig(
        providers=("agy",),
        python_bin=sys.executable,
        runner_cmd=(str(noop_runner),),
    )
    esc_res = run_provider_via_runner(
        "agy", escape_run, esc_cfg, seed=1, repo_root=repo
    )
    assert esc_res["reproducers"] == [remote_repro]
