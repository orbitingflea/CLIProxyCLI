#!/usr/bin/env python3
"""Version-change triggered offline wire-fuzz recheck runner CLI.

Probes installed `claude`, `codex`, and `agy` CLI versions, skips unchanged CLIs,
rate-limits rechecks to at most once per 24 hours per CLI, guards against UTC
midnight date rollover, runs a ~10-minute offline A/B wire-diff campaign (plus
Claude reset-credits fuzz for `claude`), preserves minimal reproducers, and
supports an optional external runner command prefix and failure alert hook.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

if not __package__:
    _TESTS_ROOT = str(Path(__file__).resolve().parents[1])
    if _TESTS_ROOT not in sys.path:
        sys.path.insert(0, _TESTS_ROOT)

from e2e.wire_fuzz_recheck_exec import (
    RESULT_MARKER,
    default_utc_seed,
    dispatch_alert,
    execute_provider_recheck,
    probe_versions_via_runner,
    prune_passing_runs,
    run_provider_via_runner,
)
from e2e.wire_fuzz_recheck_io import (
    RecheckConfig,
    acquire_recheck_lock,
    load_state,
    load_toml_config,
    sanitize_segment,
    save_state,
    validate_config,
    write_atomic_json,
)
from e2e.wire_fuzz_recheck_policy import (
    DEFAULT_COOLDOWN_S,
    DEFAULT_DURATION_S,
    DEFAULT_KEEP_PASSING_RUNS,
    DEFAULT_TIMEOUT_GRACE_S,
    DEFAULT_UTC_MIDNIGHT_BUFFER_S,
    AttemptStatus,
    ProbeResult,
    ProviderDecision,
    ProviderState,
    RunOutcome,
    apply_run_outcome,
    crosses_utc_midnight,
    decide_provider_action,
    mark_attempt_started,
    probe_provider_version,
)
from e2e.wire_fuzz_spec import VALID_PROVIDERS


@dataclass(frozen=True, slots=True)
class RunHooks:
    """Injectable clock, repo root, probe, and executor hooks for testing."""

    repo_root: Path | None = None
    now_fn: Callable[[], float] = time.time
    probe_fn: Callable[[str], ProbeResult] | None = None
    executor_fn: Callable[[str, Path, int], dict[str, Any]] | None = None


@dataclass(frozen=True, slots=True)
class _PassContext:
    repo_root: Path
    state_path: Path
    runs_dir: Path
    pass_started_at: float
    force: bool
    dry_run: bool
    hooks: RunHooks


def _make_run_dir(
    runs_dir: Path, provider: str, version: str, started_at: float
) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(started_at))
    safe_ver = sanitize_segment(version)
    candidate = runs_dir / f"{stamp}-{provider}-{safe_ver}"
    suffix = 1
    while candidate.exists():
        candidate = runs_dir / f"{stamp}-{provider}-{safe_ver}-{suffix}"
        suffix += 1
    return candidate


def _wire_fuzz_failure_detail(wf: Mapping[str, Any]) -> str:
    msg = f"wire_fuzz rc={wf.get('returncode')}"
    if wf.get("returncode") != 0:
        return msg
    if wf.get("summary_path") is None:
        return f"{msg} (missing summary.json)"
    stop_reason = wf.get("stop_reason")
    if stop_reason not in (None, "duration_complete", "suite_complete"):
        return f"{msg} (stop_reason={stop_reason})"
    if not wf.get("total"):
        return f"{msg} (no cases executed)"
    missing = wf.get("missing_coverage")
    if isinstance(missing, list) and missing:
        return f"{msg} (missing coverage: {', '.join(map(str, missing))})"
    return msg


def _classify_result(
    probe: ProbeResult,
    result: Mapping[str, Any],
    *,
    probe_via_runner: bool,
) -> tuple[AttemptStatus, ProbeResult, str | None]:
    executed = ProbeResult.from_dict(probe.provider, result.get("executed_probe"))
    repros = result.get("reproducers")
    if not bool(result.get("passed")):
        err = result.get("runner_error")
        if not isinstance(err, str) or not err:
            wf, cf = result.get("wire_fuzz"), result.get("credits_fuzz")
            parts: list[str] = []
            if isinstance(wf, Mapping) and not wf.get("passed", True):
                parts.append(_wire_fuzz_failure_detail(wf))
            if isinstance(cf, Mapping) and not cf.get("passed", True):
                parts.append(f"credits_fuzz rc={cf.get('returncode')}")
            if isinstance(repros, list) and repros:
                parts.append(f"reproducers={len(repros)}")
            err = "; ".join(parts) or "recheck failed"
        status: AttemptStatus = "error" if result.get("runner_error") else "failed"
        return status, executed, err
    if not executed.ok:
        return "error", executed, f"executed version probe failed ({executed.error})"
    observed = dict(executed.extras)
    mismatch = (
        executed.fingerprint != probe.fingerprint
        if probe_via_runner
        else executed.version != probe.version
        or any(
            observed[name] != version
            for name, version in probe.extras
            if name in observed
        )
    )
    if mismatch:
        msg = (
            f"runner executed {executed.fingerprint} instead of {probe.fingerprint}; "
            "probed version not marked passed"
        )
        return "version_mismatch", executed, msg
    missing = [name for name, _ in probe.extras if name not in observed]
    note = (
        f"companion tool(s) absent in runner: {', '.join(missing)}" if missing else None
    )
    return "passed", probe, note


def _probe_all(
    cfg: RecheckConfig, root: Path, hooks: RunHooks
) -> dict[str, ProbeResult]:
    if hooks.probe_fn is not None:
        return {p: hooks.probe_fn(p) for p in cfg.providers}
    if cfg.probe_via_runner:
        return probe_versions_via_runner(cfg, root)
    return {p: probe_provider_version(p, bin_dir=cfg.bin_dir) for p in cfg.providers}


def _execute_one(
    prov: str,
    run_dir: Path,
    cfg: RecheckConfig,
    seed: int,
    ctx: _PassContext,
) -> dict[str, Any]:
    if ctx.hooks.executor_fn is not None:
        return ctx.hooks.executor_fn(prov, run_dir, seed)
    if cfg.runner_cmd:
        return run_provider_via_runner(
            prov, run_dir, cfg, seed=seed, repo_root=ctx.repo_root
        )
    return execute_provider_recheck(
        prov, run_dir, cfg, seed=seed, repo_root=ctx.repo_root
    )


def _process_provider(
    prov: str,
    probe: ProbeResult,
    states: dict[str, ProviderState],
    cfg: RecheckConfig,
    ctx: _PassContext,
) -> tuple[dict[str, Any], bool, list[str]]:
    decision: ProviderDecision = decide_provider_action(
        probe,
        states.get(prov),
        cfg.cooldown_s,
        now_ts=ctx.pass_started_at,
        force=ctx.force,
    )
    launch_ts = ctx.hooks.now_fn()
    if (
        decision.action == "run"
        and not cfg.allow_utc_midnight
        and crosses_utc_midnight(launch_ts, cfg.duration_s, cfg.utc_midnight_buffer_s)
    ):
        decision = ProviderDecision(
            provider=prov,
            action="skip_utc_midnight",
            reason="run window crosses 00:00:00Z UTC date boundary",
            probe=probe,
        )
    entry = decision.to_dict()
    if decision.action == "probe_error":
        return entry, True, []
    if decision.action != "run" or ctx.dry_run:
        return entry, False, []

    seed = cfg.seed if cfg.seed is not None else default_utc_seed(launch_ts)
    run_dir = _make_run_dir(ctx.runs_dir, prov, probe.version or "unknown", launch_ts)
    states[prov] = mark_attempt_started(
        states.get(prov), probe, started_at=ctx.pass_started_at, run_dir=run_dir
    )
    save_state(ctx.state_path, states)

    run_res = _execute_one(prov, run_dir, cfg, seed, ctx)
    finished_at = ctx.hooks.now_fn()
    status, observed, err = _classify_result(
        probe, run_res, probe_via_runner=cfg.probe_via_runner
    )
    if status != "passed" and (
        run_res.get("passed") is not False or run_res.get("outcome") != status
    ):
        run_res = {**run_res, "passed": False, "outcome": status}
        if err:
            run_res["error"] = err
        if run_dir.is_dir():
            write_atomic_json(run_dir / "provider_result.json", run_res)
    raw_repros = run_res.get("reproducers")
    repros = tuple(str(x) for x in raw_repros) if isinstance(raw_repros, list) else ()
    states[prov] = apply_run_outcome(
        states.get(prov),
        probe,
        RunOutcome(
            started_at=ctx.pass_started_at,
            finished_at=finished_at,
            run_dir=run_dir,
            status=status,
            executed_version=observed.version,
            executed_fingerprint=observed.fingerprint,
            reproducers=repros,
            error=err if status != "passed" else None,
        ),
    )
    save_state(ctx.state_path, states)
    pruned = (
        prune_passing_runs(ctx.runs_dir, cfg.keep_passing_runs)
        if status == "passed"
        else []
    )
    entry["outcome"] = status
    entry["error"] = err if status != "passed" else None
    if status == "passed" and err:
        entry["note"] = err
    entry["run_result"] = run_res
    return entry, status != "passed", pruned


def run_recheck(
    cfg: RecheckConfig,
    *,
    force: bool = False,
    dry_run: bool = False,
    hooks: RunHooks | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run one version-change recheck pass across all configured providers."""
    h = hooks if hooks is not None else RunHooks()
    root = (
        h.repo_root if h.repo_root is not None else Path(__file__).resolve().parents[2]
    )
    state_dir = cfg.effective_state_dir
    runs_dir = cfg.effective_runs_dir
    state_path = state_dir / "state.json"
    report_path = state_dir / "last_report.json"

    lock_ctx = (
        contextlib.nullcontext()
        if dry_run
        else acquire_recheck_lock(state_dir / "recheck.lock")
    )
    with lock_ctx:
        pass_started_at = h.now_fn()
        states = load_state(state_path)
        probes = _probe_all(cfg, root, h)
        results: dict[str, dict[str, Any]] = {}
        failed_providers: list[str] = []
        pruned_runs: list[str] = []
        ctx = _PassContext(
            repo_root=root,
            state_path=state_path,
            runs_dir=runs_dir,
            pass_started_at=pass_started_at,
            force=force,
            dry_run=dry_run,
            hooks=h,
        )
        for prov in cfg.providers:
            entry, failed, pruned = _process_provider(
                prov, probes[prov], states, cfg, ctx
            )
            results[prov] = entry
            pruned_runs.extend(pruned)
            if failed:
                failed_providers.append(prov)
        ok = not failed_providers
        report: dict[str, Any] = {
            "ok": ok,
            "dry_run": dry_run,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(h.now_fn())),
            "state_file": str(state_path),
            "runs_dir": str(runs_dir),
            "failed_providers": failed_providers,
            "pruned_passing_runs": pruned_runs,
            "providers": results,
        }
        if not dry_run:
            write_atomic_json(report_path, report)
            if not ok and cfg.alert_cmd:
                report["alert"] = dispatch_alert(cfg.alert_cmd, report, report_path)
                write_atomic_json(report_path, report)
        return (0 if ok else 1), report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Version-change triggered offline wire-fuzz recheck runner "
            "(10 min default per changed CLI, max once per 24h per CLI)."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Optional TOML config file (defaults to CLIPROXYCLI_RECHECK_CONFIG "
            "for normal runs; CLI flags override file values)."
        ),
    )
    parser.add_argument("--providers", default=None, help="Comma-separated providers.")
    parser.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help=f"Wire-fuzz seconds per changed CLI (default: {int(DEFAULT_DURATION_S)}).",
    )
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=None,
        help=f"Per-CLI cooldown seconds (default: {int(DEFAULT_COOLDOWN_S)}).",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--bin-dir", default=None)
    parser.add_argument("--python-bin", default=None)
    parser.add_argument(
        "--runner-cmd",
        default=None,
        help="Optional external command prefix (supports {out_dir} and {provider}).",
    )
    parser.add_argument("--probe-via-runner", action="store_true", default=None)
    parser.add_argument("--no-daemon", action="store_true", default=None)
    parser.add_argument("--skip-credits-fuzz", action="store_true", default=None)
    parser.add_argument("--allow-utc-midnight", action="store_true", default=None)
    parser.add_argument(
        "--utc-midnight-buffer-s",
        type=float,
        default=None,
        help=(
            f"00:00Z guard buffer seconds "
            f"(default: {int(DEFAULT_UTC_MIDNIGHT_BUFFER_S)})."
        ),
    )
    parser.add_argument(
        "--alert-cmd",
        default=None,
        help="Optional alert command invoked on failures with report JSON on stdin.",
    )
    parser.add_argument(
        "--keep-passing-runs",
        type=int,
        default=None,
        help=f"Retained passing run dirs (default: {DEFAULT_KEEP_PASSING_RUNS}).",
    )
    parser.add_argument(
        "--timeout-grace-s",
        type=float,
        default=None,
        help=f"Subprocess timeout margin (default: {int(DEFAULT_TIMEOUT_GRACE_S)}).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--print-versions", action="store_true")
    parser.add_argument("--exec-provider", choices=VALID_PROVIDERS, default=None)
    parser.add_argument("--out-dir", default=None)
    return parser


def _merge_config(args: argparse.Namespace) -> RecheckConfig:
    merged: dict[str, Any] = {}
    worker_mode = bool(args.exec_provider or args.print_versions)
    cfg_path = args.config
    if cfg_path is None and not worker_mode:
        cfg_path = os.environ.get("CLIPROXYCLI_RECHECK_CONFIG") or None
    if cfg_path:
        merged.update(load_toml_config(Path(os.path.expanduser(cfg_path))))
    for field in fields(RecheckConfig):
        val = getattr(args, field.name)
        if val is not None:
            merged[field.name] = val
    return validate_config(merged)


def _format_human_summary(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for prov, entry in report["providers"].items():
        ver = (entry.get("probe") or {}).get("fingerprint") or "unknown"
        outcome = entry.get("outcome")
        if outcome:
            err = f" ({entry['error']})" if entry.get("error") else ""
            repros = (entry.get("run_result") or {}).get("reproducers") or []
            repro_s = f" reproducers={len(repros)}" if repros else ""
            lines.append(f"[{outcome.upper()}] {prov} {ver}{repro_s}{err}")
        else:
            lines.append(f"[{entry['action'].upper()}] {prov} {ver}: {entry['reason']}")
    return "\n".join(lines)


def _run_exec_provider_mode(
    args: argparse.Namespace, cfg: RecheckConfig, repo_root: Path
) -> int:
    temp_run = args.out_dir is None
    run_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(tempfile.mkdtemp(prefix=f"cliproxycli-recheck-{args.exec_provider}-"))
    )
    seed = cfg.seed if cfg.seed is not None else default_utc_seed(time.time())
    res = execute_provider_recheck(
        args.exec_provider, run_dir, cfg, seed=seed, repo_root=repo_root
    )
    if temp_run and res["passed"]:
        shutil.rmtree(run_dir, ignore_errors=True)
    print(f"{RESULT_MARKER}{json.dumps(res, separators=(',', ':'))}", flush=True)
    return 0 if res["passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the version-change wire-fuzz recheck runner."""
    args = _build_parser().parse_args(argv)
    try:
        cfg = _merge_config(args)
    except (OSError, ValueError) as err:
        print(f"wire-fuzz-recheck config error: {err}", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[2]
    if args.print_versions:
        probes = {
            p: probe_provider_version(p, bin_dir=cfg.bin_dir).to_dict()
            for p in cfg.providers
        }
        print(f"{RESULT_MARKER}{json.dumps({'probes': probes}, separators=(',', ':'))}")
        return 0
    if args.exec_provider:
        return _run_exec_provider_mode(args, cfg, repo_root)

    try:
        rc, report = run_recheck(
            cfg,
            force=args.force,
            dry_run=args.dry_run,
            hooks=RunHooks(repo_root=repo_root),
        )
    except (OSError, ValueError, RuntimeError) as err:
        print(f"wire-fuzz-recheck error: {err}", file=sys.stderr)
        return 2

    if args.json_output:
        if rc != 0 or not args.quiet:
            print(json.dumps(report, indent=2))
    else:
        summary = _format_human_summary(report)
        if rc != 0:
            print(summary, file=sys.stderr)
        elif not args.quiet:
            print(summary)
    return rc


if __name__ == "__main__":
    sys.exit(main())
