"""End-to-end orchestration, external runner, pruning, and alert tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from _wire_fuzz_fakes import write_exec, write_recheck_result
from e2e.wire_fuzz_recheck import RunHooks, main, run_recheck
from e2e.wire_fuzz_recheck_exec import (
    RESULT_MARKER,
    build_exec_provider_cmd,
    build_wire_fuzz_cmd,
    execute_provider_recheck,
    expand_runner_cmd,
    prune_passing_runs,
    run_provider_via_runner,
)
from e2e.wire_fuzz_recheck_io import RecheckConfig, load_state
from e2e.wire_fuzz_recheck_policy import ProbeResult


def test_command_builders_and_placeholder_expansion(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    cfg = RecheckConfig(
        duration_s=600.0,
        workers=8,
        bin_dir="/opt/bins",
        python_bin="py",
        runner_cmd=("wrap", "--tag", "{provider}", "--pull", "{out_dir}", "--"),
    )
    wf_cmd = build_wire_fuzz_cmd("claude", "/tmp/out", cfg, seed=20261214)
    assert wf_cmd == [
        "py",
        "tests/e2e/wire_fuzz.py",
        "--providers",
        "claude",
        "--seed",
        "20261214",
        "--out-dir",
        "/tmp/out",
        "--duration-s",
        "600.0",
        "--workers",
        "8",
        "--bin-dir",
        "/opt/bins",
    ]
    smoke_cmd = build_wire_fuzz_cmd(
        "codex",
        "/tmp/out",
        RecheckConfig(duration_s=0.0, no_daemon=True, python_bin="py"),
        seed=1,
    )
    assert (
        "--suite" in smoke_cmd and "smoke" in smoke_cmd and "--no-daemon" in smoke_cmd
    )

    # In-repo run dir renders as clean repo-relative path for {out_dir}.
    rel_run = repo_root / ".runs" / "r1"
    exec_cmd = build_exec_provider_cmd(
        "claude", rel_run, cfg, seed=20261214, repo_root=repo_root
    )
    assert exec_cmd[:6] == ["wrap", "--tag", "claude", "--pull", ".runs/r1", "--"]
    assert "--out-dir" in exec_cmd and ".runs/r1" in exec_cmd

    # Out-of-repo run dir without {out_dir} omits --out-dir so remote uses temp dir.
    simple_cfg = RecheckConfig(runner_cmd=("ssh", "fuzz-box", "--"))
    remote_cmd = build_exec_provider_cmd(
        "agy",
        tmp_path / "external_runs" / "r1",
        simple_cfg,
        seed=7,
        repo_root=repo_root,
    )
    assert remote_cmd[:3] == ["ssh", "fuzz-box", "--"]
    assert "--out-dir" not in remote_cmd

    with pytest.raises(ValueError, match="unsupported runner_cmd placeholder"):
        expand_runner_cmd(["wrap", "{unknown}"], provider="claude", out_dir="x")


def test_run_recheck_per_cli_24h_cap_unchanged_skip_and_next_day_recheck(
    tmp_path: Path,
) -> None:
    clock = [1_797_219_000.0]  # 2026-12-14T03:30:00Z
    versions = {"claude": "2.1.346", "codex": "0.177.4"}
    executed: list[tuple[str, str, int]] = []

    def probe(p: str) -> ProbeResult:
        v = versions[p]
        return ProbeResult(p, True, v, (), v)

    def executor(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        executed.append((p, versions[p], seed))
        clock[0] += 600.0  # Simulate 10-minute fuzz run.
        return write_recheck_result(run_dir, probe(p))

    cfg = RecheckConfig(
        providers=("claude", "codex"),
        state_dir=tmp_path / "state",
        duration_s=600.0,
        cooldown_s=86400.0,
    )
    hooks = RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=executor)

    rc, rep1 = run_recheck(cfg, hooks=hooks)
    assert rc == 0 and rep1["ok"]
    assert [x[:2] for x in executed] == [("claude", "2.1.346"), ("codex", "0.177.4")]

    clock[0] += 3600.0
    rc, rep2 = run_recheck(cfg, hooks=hooks)
    assert rc == 0
    assert rep2["providers"]["claude"]["action"] == "skip_unchanged"
    assert rep2["providers"]["codex"]["action"] == "skip_unchanged"
    assert len(executed) == 2

    # Upgrade claude 2 hours later -> rate-limited by 24h cap!
    versions["claude"] = "2.1.347"
    clock[0] += 7200.0
    rc, rep3 = run_recheck(cfg, hooks=hooks)
    assert rc == 0
    assert rep3["providers"]["claude"]["action"] == "skip_rate_limited"
    assert rep3["providers"]["codex"]["action"] == "skip_unchanged"
    assert len(executed) == 2

    # Next day at exact 03:30:00Z (24h after claude's initial start) -> claude runs,
    # codex stays skipped because its version did not change!
    clock[0] = 1_797_219_000.0 + 86400.0
    rc, rep4 = run_recheck(cfg, hooks=hooks)
    assert rc == 0
    assert rep4["providers"]["claude"]["outcome"] == "passed"
    assert rep4["providers"]["codex"]["action"] == "skip_unchanged"
    assert len(executed) == 3 and executed[-1][:2] == ("claude", "2.1.347")

    st = load_state(tmp_path / "state" / "state.json")
    assert st["claude"].last_passed_version == "2.1.347"
    assert st["codex"].last_passed_version == "0.177.4"


def test_failure_preserves_reproducers_triggers_alert_and_respects_cooldown(
    tmp_path: Path,
) -> None:
    clock = [1_797_219_000.0]
    alert_out = tmp_path / "alert_payload.json"
    alert_env = tmp_path / "alert_env.txt"
    alert_script = write_exec(
        tmp_path / "alert.sh",
        f'cat > "{alert_out}"\n'
        f'printf "%s|%s|%s" "$CLIPROXYCLI_RECHECK_STATUS" '
        f'"$CLIPROXYCLI_RECHECK_FAILED_PROVIDERS" '
        f'"$CLIPROXYCLI_RECHECK_REPORT" > "{alert_env}"',
    )
    ver = ["2.1.346"]

    def probe(p: str) -> ProbeResult:
        return ProbeResult(p, True, ver[0], (), ver[0])

    def pass_exec(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del seed
        return write_recheck_result(run_dir, probe(p))

    def fail_exec(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del seed
        repro = run_dir / "wire_fuzz" / "failures" / "case_bad.json"
        repro.parent.mkdir(parents=True, exist_ok=True)
        repro.write_text('{"case_id":"case_bad"}', encoding="utf-8")
        return write_recheck_result(
            run_dir,
            probe(p),
            passed=False,
            reproducers=[str(repro)],
            wire_fuzz={"passed": False, "returncode": 1},
        )

    cfg = RecheckConfig(
        providers=("claude",),
        state_dir=tmp_path / "state",
        alert_cmd=(str(alert_script),),
        keep_passing_runs=1,
    )
    rc, _ = run_recheck(
        cfg,
        hooks=RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=pass_exec),
    )
    assert rc == 0 and not alert_out.exists()

    # Next day upgrade fails -> alert fires, reproducer kept, last_passed stays 2.1.346.
    clock[0] += 86400.0
    ver[0] = "2.1.347"
    rc, rep = run_recheck(
        cfg,
        hooks=RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=fail_exec),
    )
    assert rc == 1 and not rep["ok"]
    assert alert_out.is_file()
    alert_doc = json.loads(alert_out.read_text(encoding="utf-8"))
    assert alert_doc["failed_providers"] == ["claude"]
    assert alert_env.read_text(encoding="utf-8").startswith("failed|claude|")

    st = load_state(tmp_path / "state" / "state.json")["claude"]
    assert st.last_passed_version == "2.1.346"
    assert st.last_attempt_status == "failed"
    assert len(st.last_reproducers) == 1 and Path(st.last_reproducers[0]).is_file()

    # Retrying 1 hour later is still rate-limited.
    clock[0] += 3600.0
    rc_rl, rep_rl = run_recheck(
        cfg,
        hooks=RunHooks(now_fn=lambda: clock[0], probe_fn=probe, executor_fn=fail_exec),
    )
    assert rc_rl == 0
    assert rep_rl["providers"]["claude"]["action"] == "skip_rate_limited"


def test_remote_version_mismatch_does_not_falsify_pass(tmp_path: Path) -> None:
    clock = [1_797_219_000.0]

    def probe(p: str) -> ProbeResult:
        return ProbeResult(p, True, "2.1.347", (("bun", "1.4.5"),), "2.1.347+bun=1.4.5")

    # Companion tool mismatch (bun differs on both sides) fails closed.
    def bun_mismatch_exec(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del run_dir, seed
        return {
            "provider": p,
            "passed": True,
            "executed_probe": ProbeResult(
                p, True, "2.1.347", (("bun", "1.4.4"),), "2.1.347+bun=1.4.4"
            ).to_dict(),
            "reproducers": [],
        }

    cfg2 = RecheckConfig(providers=("claude",), state_dir=tmp_path / "state_bun")
    rc2, rep2 = run_recheck(
        cfg2,
        hooks=RunHooks(
            now_fn=lambda: clock[0], probe_fn=probe, executor_fn=bun_mismatch_exec
        ),
    )
    assert rc2 == 1
    assert rep2["providers"]["claude"]["outcome"] == "version_mismatch"

    # Matching primary version when runner lacks optional bun passes cleanly with note.
    def no_bun_remote_exec(p: str, run_dir: Path, seed: int) -> dict[str, Any]:
        del run_dir, seed
        return {
            "provider": p,
            "passed": True,
            "executed_probe": ProbeResult(p, True, "2.1.347", (), "2.1.347").to_dict(),
            "reproducers": [],
        }

    cfg3 = RecheckConfig(providers=("claude",), state_dir=tmp_path / "state_nobun")
    rc3, rep3 = run_recheck(
        cfg3,
        hooks=RunHooks(
            now_fn=lambda: clock[0], probe_fn=probe, executor_fn=no_bun_remote_exec
        ),
    )
    assert rc3 == 0
    assert rep3["providers"]["claude"]["outcome"] == "passed"
    assert rep3["providers"]["claude"]["error"] is None
    assert "bun" in (rep3["providers"]["claude"].get("note") or "")
    st3 = load_state(tmp_path / "state_nobun" / "state.json")["claude"]
    assert st3.last_passed_fingerprint == "2.1.347+bun=1.4.5"
    assert st3.last_error is None


def test_prune_passing_runs_keeps_newest_and_never_deletes_failures(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    for idx, (name, passed) in enumerate(
        [
            ("20261210T033000Z-claude-1", True),
            ("20261211T033000Z-claude-2", False),
            ("20261212T033000Z-claude-3", True),
            ("20261213T033000Z-claude-4", True),
        ]
    ):
        d = runs_dir / name
        d.mkdir(parents=True)
        (d / "provider_result.json").write_text(
            json.dumps({"passed": passed}), encoding="utf-8"
        )
        os.utime(d, (1000 + idx * 10, 1000 + idx * 10))

    removed = prune_passing_runs(runs_dir, keep=1)
    assert len(removed) == 2
    assert (runs_dir / "20261211T033000Z-claude-2").is_dir()
    assert (runs_dir / "20261213T033000Z-claude-4").is_dir()
    assert not (runs_dir / "20261210T033000Z-claude-1").exists()
    assert not (runs_dir / "20261212T033000Z-claude-3").exists()


def test_runner_cmd_stdout_marker_fallback_and_probe_via_runner(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "agy", 'echo "1.5.30"')

    # Fake runner that simulates remote stdout-only marker return without disk pull.
    fake_runner = write_exec(
        tmp_path / "fake_runner.sh",
        'case "$*" in\n'
        '  *--print-versions*) exec "$@" ;;\n'
        "  *--exec-provider*)\n"
        f'    echo "{RESULT_MARKER}{{\\"provider\\":\\"agy\\",\\"passed\\":true,'
        '\\"executed_probe\\":{\\"provider\\":\\"agy\\",\\"ok\\":true,'
        '\\"version\\":\\"1.5.30\\",\\"fingerprint\\":\\"1.5.30\\"},'
        '\\"reproducers\\":[]}"\n'
        "    exit 0 ;;\n"
        "esac\nexit 1",
    )
    cfg = RecheckConfig(
        providers=("agy",),
        state_dir=tmp_path / "state",
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        runner_cmd=(str(fake_runner),),
        probe_via_runner=True,
        allow_utc_midnight=True,
    )
    rc, rep = run_recheck(cfg, hooks=RunHooks(repo_root=repo_root))
    assert rc == 0 and rep["ok"]
    assert rep["providers"]["agy"]["outcome"] == "passed"
    assert (
        load_state(tmp_path / "state" / "state.json")["agy"].last_passed_version
        == "1.5.30"
    )

    # Also exercise runner failure when runner crashes without marker.
    crash_runner = write_exec(tmp_path / "crash.sh", 'echo "boom" >&2; exit 42')
    crash_cfg = RecheckConfig(
        providers=("agy",),
        state_dir=tmp_path / "state2",
        python_bin=sys.executable,
        runner_cmd=(str(crash_runner),),
    )
    res = run_provider_via_runner(
        "agy", tmp_path / "state2" / "r1", crash_cfg, seed=1, repo_root=repo_root
    )
    assert res["passed"] is False and "exited 42" in res["runner_error"]


def test_cli_dry_run_quiet_and_config_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "codex", 'echo "codex-cli 0.177.4"')
    state_dir = tmp_path / "state"
    cfg_file = tmp_path / "recheck.toml"
    cfg_file.write_text(
        f'providers = ["codex"]\n'
        f'state_dir = "{state_dir}"\n'
        f'bin_dir = "{bin_dir}"\n'
        "allow_utc_midnight = true\n",
        encoding="utf-8",
    )

    rc = main(["--config", str(cfg_file), "--dry-run", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["providers"]["codex"]["action"] == "run"
    assert not (state_dir / "state.json").exists()

    # --quiet suppresses stdout when exit code is 0.
    rc2 = main(["--config", str(cfg_file), "--dry-run", "--quiet"])
    assert rc2 == 0
    assert capsys.readouterr().out == ""

    # Invalid TOML key returns exit code 2.
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("nope = 1\n", encoding="utf-8")
    assert main(["--config", str(bad_cfg)]) == 2


def test_execute_provider_recheck_runs_wire_fuzz_and_claude_credits_fuzz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / "src").mkdir(parents=True)
    (fake_repo / "tests" / "e2e").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    bin_dir = Path("bin")
    write_exec(bin_dir / "claude", 'echo "2.1.346 (Claude Code)"')
    write_exec(bin_dir / "bun", 'echo "1.4.5"')

    # Fake wire_fuzz.py writes summary.json and optionally a failure reproducer.
    (fake_repo / "tests" / "e2e" / "wire_fuzz.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "bins = Path(sys.argv[sys.argv.index('--bin-dir') + 1])\n"
        f"assert bins.resolve() == Path({str(bin_dir.resolve())!r})\n"
        "fail = '--no-daemon' in sys.argv\n"
        "repros = {}\n"
        "if fail:\n"
        "    fdir = out / 'failures'\n"
        "    fdir.mkdir(exist_ok=True)\n"
        "    r = fdir / 'case_diff.json'\n"
        "    r.write_text('{\"case_id\":\"case_diff\"}', encoding='utf-8')\n"
        "    repros['case_diff'] = str(r)\n"
        "summary = {'total': 5, 'passed': 4 if fail else 5, "
        "'failed': 1 if fail else 0, "
        "'stop_reason': 'duration_complete', 'reproducers': repros}\n"
        "summary['coverage_matrix'] = {\n"
        "    'cat2_host_cli/proxy/claude/host/oneshot/fresh': {'passed': 2},\n"
        "    'daemon': {'passed': 1}}\n"
        "(out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')\n"
        "sys.exit(1 if fail else 0)\n",
        encoding="utf-8",
    )
    (fake_repo / "tests" / "test_claude_reset_credits_fuzz.py").write_text(
        "import shutil\n"
        "def test_ok() -> None:\n"
        f"    assert shutil.which('bun') == {str((bin_dir / 'bun').resolve())!r}\n",
        encoding="utf-8",
    )

    pass_cfg = RecheckConfig(
        providers=("claude",),
        duration_s=600.0,
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
    )
    res_ok = execute_provider_recheck(
        "claude", tmp_path / "run_ok", pass_cfg, seed=20261214, repo_root=fake_repo
    )
    assert res_ok["passed"] is True
    assert res_ok["wire_fuzz"]["passed_cases"] == 5
    assert (
        res_ok["credits_fuzz"] is not None and res_ok["credits_fuzz"]["passed"] is True
    )
    assert res_ok["executed_probe"]["fingerprint"] == "2.1.346+bun=1.4.5"

    fail_cfg = RecheckConfig(
        providers=("claude",),
        duration_s=600.0,
        bin_dir=str(bin_dir),
        python_bin=sys.executable,
        no_daemon=True,
    )
    res_fail = execute_provider_recheck(
        "claude", tmp_path / "run_fail", fail_cfg, seed=20261214, repo_root=fake_repo
    )
    assert res_fail["passed"] is False
    assert res_fail["wire_fuzz"]["failed_cases"] == 1
    assert len(res_fail["reproducers"]) == 1
    assert Path(res_fail["reproducers"][0]).name == "case_diff.json"
