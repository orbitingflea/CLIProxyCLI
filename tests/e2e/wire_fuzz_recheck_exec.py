"""Subprocess, external runner, artifact pruning, and alert helpers for rechecks."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from e2e.wire_fuzz_recheck_io import (
    RecheckConfig,
    localize_runner_result,
    runner_placeholders,
    write_atomic_json,
)
from e2e.wire_fuzz_recheck_policy import ProbeResult, probe_provider_version

RESULT_MARKER = "CLIPROXYCLI_RECHECK_RESULT:"
_ALERT_TIMEOUT_S = 60.0
_PROBE_RUNNER_TIMEOUT_S = 120.0
_CREDITS_TIMEOUT_S = 180.0
_SIGTERM_GRACE_S = 25.0


def _runner_subprocess_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "CLIPROXYCLI_RECHECK_CONFIG"}


def default_utc_seed(now_ts: float) -> int:
    """Return deterministic UTC `YYYYMMDD` integer seed for `now_ts`."""
    return int(time.strftime("%Y%m%d", time.gmtime(now_ts)))


def expand_runner_cmd(
    runner_cmd: Sequence[str],
    *,
    provider: str | None = None,
    out_dir: str | None = None,
) -> list[str]:
    """Expand `{provider}` and `{out_dir}` placeholders in `runner_cmd`."""
    runner_placeholders(runner_cmd)
    return [
        tok.replace("{provider}", provider or "").replace("{out_dir}", out_dir or "")
        for tok in runner_cmd
    ]


def build_wire_fuzz_cmd(
    provider: str,
    wire_out_dir: str,
    cfg: RecheckConfig,
    *,
    seed: int,
) -> list[str]:
    """Build argv for `tests/e2e/wire_fuzz.py` targeting one provider."""
    py = cfg.python_bin or sys.executable
    cmd = [
        py,
        "tests/e2e/wire_fuzz.py",
        "--providers",
        provider,
        "--seed",
        str(seed),
        "--out-dir",
        wire_out_dir,
    ]
    if cfg.duration_s > 0.0:
        cmd.extend(["--duration-s", str(cfg.duration_s)])
    else:
        cmd.extend(["--suite", "smoke"])
    if cfg.workers is not None:
        cmd.extend(["--workers", str(cfg.workers)])
    if cfg.bin_dir:
        cmd.extend(["--bin-dir", cfg.bin_dir])
    if cfg.no_daemon:
        cmd.append("--no-daemon")
    return cmd


def _runner_path_arg(path: Path, repo_root: Path) -> tuple[str, bool]:
    path = path.resolve()
    try:
        rel = path.relative_to(repo_root.resolve())
        return rel.as_posix(), True
    except ValueError:
        return str(path), False


def build_exec_provider_cmd(
    provider: str,
    run_dir: Path,
    cfg: RecheckConfig,
    *,
    seed: int,
    repo_root: Path,
) -> list[str]:
    """Build external runner command invoking `--exec-provider` for one provider."""
    out_arg, in_repo = _runner_path_arg(run_dir, repo_root)
    needs_out_dir = in_repo or any("{out_dir}" in tok for tok in cfg.runner_cmd)
    prefix = expand_runner_cmd(
        cfg.runner_cmd,
        provider=provider,
        out_dir=out_arg if needs_out_dir else None,
    )
    cmd = [
        *prefix,
        cfg.effective_python_bin,
        "tests/e2e/wire_fuzz_recheck.py",
        "--exec-provider",
        provider,
        "--duration-s",
        str(cfg.duration_s),
        "--seed",
        str(seed),
        "--timeout-grace-s",
        str(cfg.timeout_grace_s),
    ]
    if needs_out_dir:
        cmd.extend(["--out-dir", out_arg])
    if cfg.workers is not None:
        cmd.extend(["--workers", str(cfg.workers)])
    if cfg.bin_dir:
        cmd.extend(["--bin-dir", cfg.bin_dir])
    if cfg.python_bin:
        cmd.extend(["--python-bin", cfg.python_bin])
    if cfg.no_daemon:
        cmd.append("--no-daemon")
    if cfg.skip_credits_fuzz:
        cmd.append("--skip-credits-fuzz")
    return cmd


def _collect_reproducers(
    wire_out_dir: Path, summary: Mapping[str, Any] | None
) -> list[str]:
    found: set[str] = set()
    if isinstance(summary, Mapping):
        raw_repros = summary.get("reproducers")
        if isinstance(raw_repros, Mapping):
            for val in raw_repros.values():
                if isinstance(val, str) and val:
                    found.add(val)
    failures_dir = wire_out_dir / "failures"
    if failures_dir.is_dir():
        for item in sorted(failures_dir.glob("*.json")):
            found.add(str(item))
    return sorted(found)


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _run_logged_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
) -> tuple[int, str, bool]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timed_out = False
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except OSError as err:
        combined = f"failed to launch {cmd[0]!r}: {err}\n"
        log_path.write_text(combined, encoding="utf-8")
        return 127, combined.strip(), False
    try:
        out_s, err_s = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
        combined = (out_s or "") + (("\n--- stderr ---\n" + err_s) if err_s else "")
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = 124
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            out_s, err_s = proc.communicate(timeout=_SIGTERM_GRACE_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            out_s, err_s = proc.communicate()
        combined = (
            f"{out_s or ''}\n--- timeout after {timeout_s:.1f}s ---\n" f"{err_s or ''}"
        )
    log_path.write_text(combined, encoding="utf-8")
    tail = "\n".join(combined.strip().splitlines()[-12:])
    return rc, tail, timed_out


def _run_claude_credits_fuzz(
    py_bin: str, run_dir: Path, cfg: RecheckConfig, repo_root: Path
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'tests'}"
    if cfg.bin_dir:
        env["PATH"] = f"{cfg.bin_dir}:{env.get('PATH', '')}"
    rc, tail, timed_out = _run_logged_subprocess(
        [py_bin, "-m", "pytest", "-q", "tests/test_claude_reset_credits_fuzz.py"],
        cwd=repo_root,
        log_path=run_dir / "credits_fuzz.log",
        timeout_s=_CREDITS_TIMEOUT_S,
        env=env,
    )
    return {
        "passed": rc == 0,
        "returncode": rc,
        "timed_out": timed_out,
        "log": str(run_dir / "credits_fuzz.log"),
        "tail": tail,
    }


def _wire_timeout(cfg: RecheckConfig) -> float:
    return max(300.0, cfg.duration_s + cfg.timeout_grace_s)


def _missing_coverage(provider: str, cfg: RecheckConfig, matrix: object) -> list[str]:
    required = {"proxy"}
    if not cfg.no_daemon:
        required.add("daemon")
    if isinstance(matrix, dict):
        for key, counts in matrix.items():
            passed = counts.get("passed") if isinstance(counts, dict) else None
            if type(passed) is not int or passed <= 0:
                continue
            match key.split("/"):
                case ["daemon"]:
                    required.discard("daemon")
                case [_, "proxy", name, *_] if name == provider:
                    required.discard("proxy")
    return sorted(required)


def execute_provider_recheck(
    provider: str,
    run_dir: Path,
    cfg: RecheckConfig,
    *,
    seed: int,
    repo_root: Path,
) -> dict[str, Any]:
    """Run offline `wire_fuzz` (plus Claude reset-credits fuzz) in the current env."""
    t0 = time.monotonic()
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    wire_out_dir = run_dir / "wire_fuzz"
    if cfg.bin_dir:
        cfg = replace(cfg, bin_dir=str(Path(cfg.bin_dir).resolve()))
    exec_probe = probe_provider_version(provider, bin_dir=cfg.bin_dir)
    py_bin = cfg.python_bin or sys.executable
    wire_cmd = build_wire_fuzz_cmd(provider, str(wire_out_dir), cfg, seed=seed)
    wire_rc, wire_tail, wire_timed_out = _run_logged_subprocess(
        wire_cmd,
        cwd=repo_root,
        log_path=run_dir / "wire_fuzz.log",
        timeout_s=_wire_timeout(cfg),
    )
    summary = _read_json_file(wire_out_dir / "summary.json")
    reproducers = _collect_reproducers(wire_out_dir, summary)
    summary_total = int(summary.get("total", 0)) if summary else 0
    summary_failed = int(summary.get("failed", 0)) if summary else 0
    l1_waves = summary.get("layer1_waves") if summary else None
    l1_failed = int(l1_waves.get("failed", 0)) if isinstance(l1_waves, dict) else 0
    stop_reason = summary.get("stop_reason") if summary else None
    completed = (
        stop_reason == "duration_complete"
        if cfg.duration_s > 0.0
        else stop_reason in (None, "suite_complete")
    )
    missing = (
        _missing_coverage(provider, cfg, summary.get("coverage_matrix"))
        if cfg.duration_s > 0.0 and summary
        else []
    )
    wire_passed = (
        wire_rc == 0
        and not wire_timed_out
        and summary is not None
        and summary_total > 0
        and completed
        and not missing
        and summary_failed == 0
        and l1_failed == 0
    )

    credits_doc = (
        _run_claude_credits_fuzz(py_bin, run_dir, cfg, repo_root)
        if provider == "claude" and not cfg.skip_credits_fuzz
        else None
    )
    credits_passed = True if credits_doc is None else bool(credits_doc["passed"])
    result: dict[str, Any] = {
        "provider": provider,
        "passed": wire_passed and credits_passed,
        "seed": seed,
        "duration_s": cfg.duration_s,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "executed_probe": exec_probe.to_dict(),
        "run_dir": str(run_dir),
        "wire_fuzz": {
            "passed": wire_passed,
            "returncode": wire_rc,
            "timed_out": wire_timed_out,
            "total": summary_total if summary else None,
            "missing_coverage": missing,
            "passed_cases": int(summary.get("passed", 0)) if summary else None,
            "failed_cases": summary_failed if summary else None,
            "stop_reason": stop_reason,
            "summary_path": str(wire_out_dir / "summary.json") if summary else None,
            "log": str(run_dir / "wire_fuzz.log"),
            "tail": wire_tail,
        },
        "credits_fuzz": credits_doc,
        "reproducers": reproducers,
    }
    write_atomic_json(run_dir / "provider_result.json", result)
    return result


def parse_marker_result(stdout: str) -> dict[str, Any] | None:
    """Extract the last `RESULT_MARKER` JSON payload emitted on stdout."""
    parsed: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            raw = line[len(RESULT_MARKER) :].strip()
            try:
                doc = json.loads(raw)
            except ValueError:
                continue
            if isinstance(doc, dict):
                parsed = doc
    return parsed


def run_provider_via_runner(
    provider: str,
    run_dir: Path,
    cfg: RecheckConfig,
    *,
    seed: int,
    repo_root: Path,
) -> dict[str, Any]:
    """Invoke `--exec-provider` through `cfg.runner_cmd` and collect its result."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_exec_provider_cmd(
        provider, run_dir, cfg, seed=seed, repo_root=repo_root
    )
    timeout_s = _PROBE_RUNNER_TIMEOUT_S + _wire_timeout(cfg) + _SIGTERM_GRACE_S
    if provider == "claude" and not cfg.skip_credits_fuzz:
        timeout_s += _CREDITS_TIMEOUT_S + _SIGTERM_GRACE_S
    rc, tail, timed_out = _run_logged_subprocess(
        cmd,
        cwd=repo_root,
        log_path=run_dir / "runner.log",
        timeout_s=timeout_s,
        env=_runner_subprocess_env(),
    )
    res = _read_json_file(run_dir / "provider_result.json")
    from_disk = res is not None
    if res is None:
        log_text = (run_dir / "runner.log").read_text(
            encoding="utf-8", errors="replace"
        )
        res = parse_marker_result(log_text)
    if res is not None:
        changed = localize_runner_result(res, run_dir, from_disk=from_disk)
        if rc != 0 and res.get("passed"):
            res["passed"] = False
            res["runner_error"] = f"runner exited {rc}"
            changed = True
        if not from_disk or changed:
            write_atomic_json(run_dir / "provider_result.json", res)
        return res
    fallback: dict[str, Any] = {
        "provider": provider,
        "passed": False,
        "seed": seed,
        "duration_s": cfg.duration_s,
        "run_dir": str(run_dir),
        "runner_error": (
            f"runner timed out after {timeout_s:.1f}s"
            if timed_out
            else f"runner exited {rc} without structured result"
        ),
        "runner_returncode": rc,
        "runner_log": str(run_dir / "runner.log"),
        "tail": tail,
        "reproducers": [],
    }
    write_atomic_json(run_dir / "provider_result.json", fallback)
    return fallback


def _run_probe_batch(
    batch: Sequence[str],
    cfg: RecheckConfig,
    repo_root: Path,
    *,
    provider_arg: str | None,
) -> dict[str, ProbeResult]:
    prefix = expand_runner_cmd(cfg.runner_cmd, provider=provider_arg)
    cmd = [
        *prefix,
        cfg.effective_python_bin,
        "tests/e2e/wire_fuzz_recheck.py",
        "--print-versions",
        "--providers",
        ",".join(batch),
    ]
    if cfg.bin_dir:
        cmd.extend(["--bin-dir", cfg.bin_dir])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=_runner_subprocess_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_PROBE_RUNNER_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        msg = f"runner version probe failed: {type(err).__name__}"
        return {p: ProbeResult(provider=p, ok=False, error=msg) for p in batch}
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        msg = f"runner version probe exited {proc.returncode}: " + (
            lines[-1][:160] if lines else "no output"
        )
        return {p: ProbeResult(provider=p, ok=False, error=msg) for p in batch}
    parsed = parse_marker_result(proc.stdout)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("probes"), dict):
        msg = "runner version probe returned invalid JSON"
        return {p: ProbeResult(provider=p, ok=False, error=msg) for p in batch}
    return {p: ProbeResult.from_dict(p, parsed["probes"].get(p)) for p in batch}


def probe_versions_via_runner(
    cfg: RecheckConfig, repo_root: Path
) -> dict[str, ProbeResult]:
    """Probe CLI versions inside `cfg.runner_cmd` using `--print-versions`."""
    per_provider = any("{provider}" in tok for tok in cfg.runner_cmd)
    if not per_provider:
        return _run_probe_batch(cfg.providers, cfg, repo_root, provider_arg=None)
    out: dict[str, ProbeResult] = {}
    for prov in cfg.providers:
        out.update(_run_probe_batch((prov,), cfg, repo_root, provider_arg=prov))
    return out


def prune_passing_runs(runs_dir: Path, keep: int) -> list[str]:
    """Delete oldest passing run directories above `keep`; never delete failures."""
    if not runs_dir.is_dir():
        return []
    passing: list[tuple[float, str, Path]] = []
    for entry in runs_dir.iterdir():
        if not entry.is_dir():
            continue
        res = _read_json_file(entry / "provider_result.json")
        if (
            res is not None
            and res.get("passed") is True
            and res.get("outcome", "passed") == "passed"
        ):
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                mtime = 0.0
            passing.append((mtime, entry.name, entry))
    passing.sort(key=lambda item: (item[0], item[1]), reverse=True)
    removed: list[str] = []
    for _, _, target in passing[keep:]:
        shutil.rmtree(target, ignore_errors=True)
        removed.append(str(target))
    return removed


def dispatch_alert(
    alert_cmd: Sequence[str], report: Mapping[str, Any], report_path: Path
) -> dict[str, Any]:
    """Invoke optional user-configured alert command with report JSON on stdin."""
    env = {
        **os.environ,
        "CLIPROXYCLI_RECHECK_STATUS": "failed",
        "CLIPROXYCLI_RECHECK_REPORT": str(report_path),
        "CLIPROXYCLI_RECHECK_FAILED_PROVIDERS": ",".join(
            report.get("failed_providers", [])
        ),
    }
    try:
        proc = subprocess.run(
            list(alert_cmd),
            input=json.dumps(report, indent=2) + "\n",
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_ALERT_TIMEOUT_S,
            check=False,
            env=env,
        )
        return {"ok": proc.returncode == 0, "returncode": proc.returncode}
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"ok": False, "error": f"{type(err).__name__}: {err}"}
