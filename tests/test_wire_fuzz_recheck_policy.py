"""Unit tests for version probing, 24h rate-limit policy, TOML config, and state."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from _wire_fuzz_fakes import write_exec
from e2e.wire_fuzz_recheck import RunHooks, run_recheck
from e2e.wire_fuzz_recheck_io import (
    RecheckConfig,
    acquire_recheck_lock,
    default_state_dir,
    load_state,
    load_toml_config,
    save_state,
    validate_config,
)
from e2e.wire_fuzz_recheck_policy import (
    DEFAULT_COOLDOWN_JITTER_S,
    DEFAULT_COOLDOWN_S,
    ProbeResult,
    ProviderState,
    RunOutcome,
    apply_run_outcome,
    build_fingerprint,
    crosses_utc_midnight,
    decide_provider_action,
    effective_cooldown_s,
    mark_attempt_started,
    parse_version_output,
    probe_provider_version,
)


def test_parse_version_output_handles_all_cli_formats_and_edge_cases() -> None:
    assert parse_version_output("2.1.346 (Claude Code)\n") == "2.1.346"
    assert parse_version_output("codex-cli 0.177.4\n") == "0.177.4"
    assert parse_version_output("1.5.30\n") == "1.5.30"
    assert parse_version_output("1.4.5\n") == "1.4.5"
    assert parse_version_output("tool v2.0.0-rc.1+build7\n") == "2.0.0-rc.1+build7"
    assert parse_version_output("custom-nightly-build\n") == "custom-nightly-build"
    assert parse_version_output("   \n\t\n") is None


def test_probe_provider_version_tracks_claude_bun_and_disables_telemetry(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    marker = tmp_path / "claude_telemetry_env.txt"
    write_exec(
        bin_dir / "claude",
        f'printf "%s" "${{DISABLE_TELEMETRY:-unset}}" > "{marker}"\n'
        'echo "2.1.346 (Claude Code)"',
    )
    write_exec(bin_dir / "bun", 'echo "1.4.5"')
    write_exec(bin_dir / "codex", 'echo "codex-cli 0.177.4"')
    write_exec(bin_dir / "agy", 'echo "1.5.30"')

    cl = probe_provider_version("claude", bin_dir=str(bin_dir))
    assert cl.ok
    assert cl.version == "2.1.346"
    assert cl.extras == (("bun", "1.4.5"),)
    assert cl.fingerprint == "2.1.346+bun=1.4.5"
    assert marker.read_text(encoding="utf-8") == "1"

    cx = probe_provider_version("codex", bin_dir=str(bin_dir))
    assert cx.ok and cx.version == "0.177.4" and cx.fingerprint == "0.177.4"

    ag = probe_provider_version("agy", bin_dir=str(bin_dir))
    assert ag.ok and ag.version == "1.5.30" and ag.fingerprint == "1.5.30"


def test_probe_provider_version_reports_missing_and_failing_binaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "codex", 'echo "boom" >&2; exit 2')
    monkeypatch.setenv("PATH", str(bin_dir))

    bad_cx = probe_provider_version("codex", bin_dir=str(bin_dir))
    assert not bad_cx.ok and bad_cx.error is not None and "exited 2" in bad_cx.error

    missing_ag = probe_provider_version("agy", bin_dir=str(bin_dir))
    assert not missing_ag.ok and "not found" in (missing_ag.error or "")


def test_decide_provider_action_covers_unchanged_rate_limit_midnight_and_force(
    tmp_path: Path,
) -> None:
    # 2026-12-14T03:30:00Z
    day1_0330 = 1_797_219_000.0
    p_v1 = ProbeResult(
        "claude", True, "2.1.346", (("bun", "1.4.5"),), "2.1.346+bun=1.4.5"
    )
    p_v2 = ProbeResult(
        "claude", True, "2.1.347", (("bun", "1.4.5"),), "2.1.347+bun=1.4.5"
    )
    p_bun2 = ProbeResult(
        "claude", True, "2.1.346", (("bun", "1.4.6"),), "2.1.346+bun=1.4.6"
    )

    d0 = decide_provider_action(p_v1, None, DEFAULT_COOLDOWN_S, now_ts=day1_0330)
    assert d0.action == "run" and "initial" in d0.reason

    st_v1 = ProviderState(
        provider="claude",
        last_passed_version="2.1.346",
        last_passed_fingerprint="2.1.346+bun=1.4.5",
        last_passed_at=day1_0330 + 605.0,
        last_attempt_at=day1_0330,
        last_attempt_status="passed",
    )
    d_same = decide_provider_action(
        p_v1, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + 1000.0
    )
    assert d_same.action == "skip_unchanged"

    # Version change within 24h is rate-limited.
    d_rl = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + 7200.0
    )
    assert d_rl.action == "skip_rate_limited"
    assert d_rl.retry_after_s == pytest.approx(DEFAULT_COOLDOWN_S - 7200.0)

    # Bun upgrade alone changes Claude's fingerprint and runs once 24h elapses.
    d_bun = decide_provider_action(
        p_bun2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + DEFAULT_COOLDOWN_S
    )
    assert d_bun.action == "run" and "1.4.6" in d_bun.reason

    # Exact 24h after start_at runs immediately (10-min runtime caused zero drift).
    d_day2 = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + DEFAULT_COOLDOWN_S
    )
    assert d_day2.action == "run"

    # UTC midnight rollover guard defers a 10-min run starting at 23:52:00Z.
    utc_2352 = (int(day1_0330 // 86400) + 1) * 86400.0 - 480.0
    assert crosses_utc_midnight(utc_2352, 600.0, 120.0)
    hooks_mid = RunHooks(now_fn=lambda: utc_2352, probe_fn=lambda _: p_v2)
    _, rep_mid = run_recheck(
        RecheckConfig(
            providers=("claude",),
            state_dir=tmp_path / "mid",
            duration_s=600.0,
            utc_midnight_buffer_s=120.0,
        ),
        dry_run=True,
        hooks=hooks_mid,
    )
    assert rep_mid["providers"]["claude"]["action"] == "skip_utc_midnight"

    _, rep_allow = run_recheck(
        RecheckConfig(
            providers=("claude",),
            state_dir=tmp_path / "mid",
            duration_s=600.0,
            allow_utc_midnight=True,
        ),
        dry_run=True,
        hooks=hooks_mid,
    )
    assert rep_allow["providers"]["claude"]["action"] == "run"

    assert (
        decide_provider_action(
            p_v1, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + 60.0, force=True
        ).action
        == "run"
    )

    bad = ProbeResult("claude", False, error="missing")
    assert (
        decide_provider_action(bad, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330).action
        == "probe_error"
    )


def test_decide_provider_action_tolerates_bounded_daily_cron_jitter() -> None:
    day1_0330 = 1_797_219_000.85
    p_v2 = ProbeResult("claude", True, "2.1.347", (), "2.1.347")
    st_v1 = ProviderState(
        provider="claude",
        last_passed_version="2.1.346",
        last_passed_fingerprint="2.1.346",
        last_passed_at=day1_0330 + 605.0,
        last_attempt_at=day1_0330,
        last_attempt_status="passed",
    )

    # 730ms faster startup on the next day's same wall-clock run must not skip.
    d_ms = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + DEFAULT_COOLDOWN_S - 0.73
    )
    assert d_ms.action == "run"

    # Typical systemd/cron timer jitter (60s) must not skip a daily run.
    d_timer = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + DEFAULT_COOLDOWN_S - 60.0
    )
    assert d_timer.action == "run"

    # Runs clearly earlier than the jitter window stay rate-limited with nominal retry.
    d_early = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 + DEFAULT_COOLDOWN_S - 180.0
    )
    assert d_early.action == "skip_rate_limited"
    assert d_early.retry_after_s == pytest.approx(180.0)

    # Short cooldowns scale jitter down so cooldown remains effective.
    assert (
        decide_provider_action(p_v2, st_v1, 60.0, now_ts=day1_0330 + 50.0).action
        == "skip_rate_limited"
    )
    assert (
        decide_provider_action(p_v2, st_v1, 60.0, now_ts=day1_0330 + 59.5).action
        == "run"
    )

    # Backward clock step fails closed into cooldown; --force still recovers.
    d_back = decide_provider_action(
        p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 - 600.0
    )
    assert d_back.action == "skip_rate_limited"
    assert "clock moved backward" in d_back.reason
    assert d_back.retry_after_s == pytest.approx(DEFAULT_COOLDOWN_S + 600.0)
    assert (
        decide_provider_action(
            p_v2, st_v1, DEFAULT_COOLDOWN_S, now_ts=day1_0330 - 600.0, force=True
        ).action
        == "run"
    )
    assert (
        decide_provider_action(p_v2, st_v1, 0.0, now_ts=day1_0330 - 1.0).action
        == "skip_rate_limited"
    )
    assert decide_provider_action(p_v2, st_v1, 0.0, now_ts=day1_0330).action == "run"

    assert effective_cooldown_s(DEFAULT_COOLDOWN_S) == pytest.approx(
        DEFAULT_COOLDOWN_S - DEFAULT_COOLDOWN_JITTER_S
    )


def test_state_reducers_preserve_last_passed_on_failure_and_crash(
    tmp_path: Path,
) -> None:
    p1 = ProbeResult("codex", True, "0.177.4", (), build_fingerprint("0.177.4"))
    p2 = ProbeResult("codex", True, "0.178.0", (), build_fingerprint("0.178.0"))
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"

    st_pass = apply_run_outcome(
        None,
        p1,
        RunOutcome(
            started_at=1000.0,
            finished_at=1600.0,
            run_dir=run1,
            status="passed",
        ),
    )
    assert st_pass.last_passed_fingerprint == "0.177.4"
    assert st_pass.last_attempt_at == 1000.0

    # Mark in-flight before launching second run (crash-safe rate limit).
    st_running = mark_attempt_started(st_pass, p2, started_at=90000.0, run_dir=run2)
    assert st_running.last_attempt_status == "running"
    assert st_running.last_attempt_at == 90000.0
    assert st_running.last_passed_fingerprint == "0.177.4"

    # Failure records reproducers and cooldown without overwriting last_passed.
    st_fail = apply_run_outcome(
        st_running,
        p2,
        RunOutcome(
            started_at=90000.0,
            finished_at=90500.0,
            run_dir=run2,
            status="failed",
            reproducers=(str(run2 / "wire_fuzz/failures/case1.json"),),
            error="wire_fuzz rc=1",
        ),
    )
    assert st_fail.last_passed_fingerprint == "0.177.4"
    assert st_fail.last_attempt_status == "failed"
    assert st_fail.last_reproducers == (str(run2 / "wire_fuzz/failures/case1.json"),)


def test_state_persistence_is_atomic_0600_fail_closed_and_locked(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "state.json"
    assert load_state(state_path) == {}

    st = ProviderState(
        provider="agy",
        last_passed_version="1.5.30",
        last_passed_fingerprint="1.5.30",
        last_passed_at=1700.0,
        last_attempt_at=1100.0,
        last_attempt_status="passed",
    )
    save_state(state_path, {"agy": st})
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    assert load_state(state_path) == {"agy": st}

    # Fail closed on unsupported schema version or malformed JSON.
    state_path.write_text(
        json.dumps({"schema_version": 99, "providers": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_state(state_path)

    # Exclusive lock rejects overlapping runners.
    lock_path = tmp_path / "recheck.lock"
    with (
        acquire_recheck_lock(lock_path),
        pytest.raises(RuntimeError, match="holds lock"),
        acquire_recheck_lock(lock_path),
    ):
        pass


def test_toml_config_validation_and_portable_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    assert default_state_dir() == (
        tmp_path / "xdg" / "cliproxycli" / "wire-fuzz-recheck"
    )

    cfg_file = tmp_path / "recheck.toml"
    cfg_file.write_text(
        'providers = ["claude", "codex"]\n'
        "duration_s = 600\n"
        "cooldown_s = 86400\n"
        "workers = 8\n"
        'runner_cmd = ["ssh", "fuzz-box", "--"]\n'
        "probe_via_runner = true\n"
        'alert_cmd = ["notify-send", "wire-fuzz"]\n',
        encoding="utf-8",
    )
    raw = load_toml_config(cfg_file)
    cfg = validate_config(raw)
    assert cfg.providers == ("claude", "codex")
    assert cfg.duration_s == 600.0
    assert cfg.cooldown_s == 86400.0
    assert cfg.workers == 8
    assert cfg.runner_cmd == ("ssh", "fuzz-box", "--")
    assert cfg.effective_python_bin == "python3"
    assert cfg.probe_via_runner is True

    # Unknown keys fail closed.
    bad_file = tmp_path / "bad.toml"
    bad_file.write_text("bogus_key = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config key"):
        validate_config(load_toml_config(bad_file))

    # Invalid types & contradictory options fail closed.
    with pytest.raises(ValueError, match="duration_s"):
        validate_config({"duration_s": -1})
    with pytest.raises(ValueError, match="workers"):
        validate_config({"workers": True})
    with pytest.raises(ValueError, match="probe_via_runner requires runner_cmd"):
        validate_config({"probe_via_runner": True})
    with pytest.raises(ValueError, match="\\{out_dir\\}"):
        validate_config(
            {
                "runner_cmd": ["wrap", "--pull", "{out_dir}", "--"],
                "probe_via_runner": True,
            }
        )


def test_recheck_script_stays_stdlib_only_under_python_s(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    write_exec(bin_dir / "agy", 'echo "1.5.30"')
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            str(repo_root / "tests/e2e/wire_fuzz_recheck.py"),
            "--print-versions",
            "--providers",
            "agy",
            "--bin-dir",
            str(bin_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"version":"1.5.30"' in proc.stdout
