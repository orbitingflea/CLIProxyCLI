"""Check that runner and campaign evidence belongs to the requested recheck."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from e2e.wire_fuzz_recheck import main, run_recheck
from e2e.wire_fuzz_recheck_exec import (
    RESULT_MARKER,
    execute_provider_recheck,
    run_provider_via_runner,
)
from e2e.wire_fuzz_recheck_io import RecheckConfig, load_state


@pytest.fixture
def agy(tmp_path: Path) -> Path:
    binary = tmp_path / "agy"
    binary.write_text("#!/bin/sh\necho 1.0.0\n")
    binary.chmod(0o755)
    return binary


def test_bad_placeholder_is_config_error_before_state_changes(
    tmp_path: Path, agy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "--runner-cmd",
            "wrap ${HOME}",
            "--providers",
            "agy",
            "--bin-dir",
            str(tmp_path),
            "--state-dir",
            str(tmp_path),
            "--allow-utc-midnight",
        ]
    )
    assert rc == 2
    assert "config error" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [agy]


@pytest.mark.parametrize(
    "extras", [{"bun": None}, {"bun": 1}, {"bun": ""}, {"bun": " "}, {"": "1.4.5"}]
)
def test_runner_reports_bad_probe_without_losing_other_providers(
    tmp_path: Path, extras: dict[str, object]
) -> None:
    runner = tmp_path / "runner.py"
    probes = {
        "agy": {"ok": True},
        "claude": dict(provider="claude", ok=True, version="2.1.0", extras=extras),
        "codex": {"provider": "codex", "ok": True, "version": "1.0.0"},
    }
    runner.write_text(f"print({RESULT_MARKER + json.dumps(dict(probes=probes))!r})")
    cfg = RecheckConfig(
        providers=tuple(probes),
        state_dir=tmp_path,
        runner_cmd=(sys.executable, str(runner)),
        probe_via_runner=True,
        allow_utc_midnight=True,
    )
    rc, report = run_recheck(cfg, dry_run=True)
    assert rc == 1
    assert report["providers"]["agy"]["action"] == "probe_error"
    assert report["providers"]["claude"]["action"] == "probe_error"
    assert report["providers"]["codex"]["action"] == "run"


@pytest.mark.parametrize(
    "version,probe_bun,exec_bun",
    [
        ("2.0.0", "1.4.5", "1.4.5"),
        ("2.1.0", "1.4.5", "1.4.4"),
        ("2.1.0", "1.4.5", None),
        ("2.1.0", None, "1.4.5"),
    ],
)
def test_runner_must_execute_the_versions_it_probed(
    tmp_path: Path, version: str, probe_bun: str | None, exec_bun: str | None
) -> None:
    runner = tmp_path / "runner.py"
    probe = dict(
        provider="claude",
        ok=True,
        version="2.1.0",
        extras={"bun": probe_bun} if probe_bun else {},
    )
    executed = dict(
        probe,
        version=version,
        extras={"bun": exec_bun} if exec_bun else {},
    )
    result = dict(passed=True, executed_probe=executed)
    runner.write_text(
        "import sys\n"
        "if '--print-versions' in sys.argv:\n"
        f"    print({RESULT_MARKER + json.dumps({'probes': {'claude': probe}})!r})\n"
        "else:\n"
        f"    print({RESULT_MARKER + json.dumps(result)!r})\n"
    )
    cfg = RecheckConfig(
        providers=("claude",),
        state_dir=tmp_path,
        runner_cmd=(sys.executable, str(runner)),
        probe_via_runner=True,
        allow_utc_midnight=True,
    )
    rc, report = run_recheck(cfg)
    assert rc == 1
    assert report["providers"]["claude"]["outcome"] == "version_mismatch"
    assert load_state(tmp_path / "state.json")["claude"].last_passed_fingerprint is None


@pytest.mark.parametrize("relative", [True, False])
def test_runner_finds_result_outside_repo_and_localizes_copied_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: bool
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(tmp_path)
    runner = repo / "runner.py"
    runner.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1])\n"
        "assert out == Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "(out / 'wire_fuzz.log').touch()\n"
        "(out / 'runner.log').touch()\n"
        "bad = '/r/bad\\0/../runner.log'\n"
        "result = dict(passed=True, run_dir='/r', reproducers=[bad],\n"
        "              wire_fuzz=dict(log='/r/\\0', summary_path=bad))\n"
        "(out / 'provider_result.json').write_text(json.dumps(result))\n"
    )
    cfg = RecheckConfig(runner_cmd=(sys.executable, str(runner), "{out_dir}"))
    run = Path("run") if relative else tmp_path / "run"
    result = run_provider_via_runner("agy", run, cfg, seed=1, repo_root=repo)
    assert result["passed"]
    assert result["wire_fuzz"]["log"] == str(tmp_path / "run" / "wire_fuzz.log")
    assert result["wire_fuzz"]["summary_path"] == "/r/bad\0/../runner.log"
    assert result["reproducers"] == ["/r/bad\0/../runner.log"]


@pytest.mark.parametrize(
    "provider,duration,worker_budget",
    [("agy", 600, 600 + 15 + 25), ("claude", 1, 300 + 30 + 25 + 180 + 25)],
)
def test_runner_allows_worker_to_finish_timeout_handling(
    tmp_path: Path, provider: str, duration: int, worker_budget: int
) -> None:
    cfg = RecheckConfig(runner_cmd=("true",), duration_s=duration, timeout_grace_s=0)
    with patch.object(
        subprocess.Popen,
        "communicate",
        autospec=True,
        side_effect=subprocess.Popen.communicate,
    ) as communicate:
        run_provider_via_runner(provider, tmp_path, cfg, seed=1, repo_root=tmp_path)
    assert communicate.call_args.kwargs["timeout"] > worker_budget


@pytest.mark.parametrize(
    "no_daemon,counts,passed",
    [
        (False, {}, False),
        (False, {"proxy": 1}, False),
        (False, {"daemon": 1}, False),
        (False, {"proxy": 1, "daemon": 1}, True),
        (True, {"proxy": 1}, True),
        (True, {"proxy": True}, False),
    ],
)
def test_timed_campaign_requires_requested_coverage(
    agy: Path,
    no_daemon: bool,
    counts: dict[str, int],
    passed: bool,
) -> None:
    matrix = {
        (
            "daemon"
            if key == "daemon"
            else f"cat2_host_cli/{key}/agy/host/oneshot/fresh"
        ): {"passed": count, "failed": 0}
        for key, count in counts.items()
    }
    repo = agy.parent
    wire = repo / "tests/e2e/wire_fuzz.py"
    wire.parent.mkdir(parents=True)
    wire.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\n"
        "out.mkdir()\n"
        f"matrix = {matrix!r}\n"
        "summary = dict(total=len(matrix), passed=len(matrix), failed=0,\n"
        "               stop_reason='duration_complete', coverage_matrix=matrix)\n"
        "(out / 'summary.json').write_text(json.dumps(summary))\n"
    )
    cfg = RecheckConfig(bin_dir=str(repo), no_daemon=no_daemon)
    result = execute_provider_recheck("agy", repo / "run", cfg, seed=1, repo_root=repo)
    assert result["executed_probe"]["binary_path"] == str(agy)
    assert result["passed"] is passed


def test_non_utf8_subprocess_output_does_not_abort_recheck_or_probe(
    tmp_path: Path,
) -> None:
    runner = tmp_path / "binary_runner.py"
    probe = dict(provider="agy", ok=True, version="1.5.30")
    result = dict(passed=False, executed_probe=probe, reproducers=[])
    runner.write_text(
        "import sys\n"
        "sys.stdout.buffer.write(b'noise\\xffline\\n')\n"
        "sys.stderr.buffer.write(b'err\\xffline\\n')\n"
        "if '--print-versions' in sys.argv:\n"
        f"    line = {RESULT_MARKER + json.dumps({'probes': {'agy': probe}})!r}\n"
        "else:\n"
        f"    line = {RESULT_MARKER + json.dumps(result)!r}\n"
        "sys.stdout.buffer.write((line + '\\n').encode('utf-8'))\n"
    )
    cfg = RecheckConfig(
        providers=("agy",),
        state_dir=tmp_path / "state",
        runner_cmd=(sys.executable, str(runner)),
        probe_via_runner=True,
        allow_utc_midnight=True,
    )
    rc, report = run_recheck(cfg)
    assert rc == 1
    assert report["providers"]["agy"]["outcome"] == "failed"
    assert (tmp_path / "state" / "last_report.json").is_file()
    log_files = list((tmp_path / "state" / "runs").glob("*/runner.log"))
    assert len(log_files) == 1
    assert "\ufffd" in log_files[0].read_text(encoding="utf-8")
