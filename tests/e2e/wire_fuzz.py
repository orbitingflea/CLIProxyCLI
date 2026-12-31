"""Layer 2 CLI: offline parallel strict MITM wire differential fuzzer.

Run offline with zero real credentials and zero live network traffic:
  python3 tests/e2e/wire_fuzz.py --suite smoke
  python3 tests/e2e/wire_fuzz.py --suite aa
  python3 tests/e2e/wire_fuzz.py --duration-s 7200 --wave-s 900 --out-dir out --resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if not __package__:
    _TESTS_ROOT = str(Path(__file__).resolve().parents[1])
    _SRC_ROOT = str(Path(__file__).resolve().parents[2] / "src")
    for _path in (_TESTS_ROOT, _SRC_ROOT):
        if _path not in sys.path:
            sys.path.insert(0, _path)

from e2e.wire_fuzz_campaign import (
    CampaignConfig,
    crash_result,
    run_continuous_campaign,
    worker_run_case,
    worker_run_daemon,
)
from e2e.wire_fuzz_masks import ALLOWLIST
from e2e.wire_fuzz_pki import init_ca_dir
from e2e.wire_fuzz_recheck_io import write_atomic_json
from e2e.wire_fuzz_spec import WireFuzzSpec, build_suite, validate_providers
from e2e.wire_fuzz_tracker import LiveTracker, TrackerConfig, validate_case_id


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline parallel strict wire diff fuzzer for CLIProxyCLI."
    )
    parser.add_argument(
        "--suite",
        choices=("smoke", "fuzz", "full", "daemon", "aa"),
        default="smoke",
        help="Scenario suite to run (default: smoke).",
    )
    parser.add_argument(
        "--check-aa",
        action="store_true",
        help="Alias for --suite aa (vanilla A-vs-A self-check).",
    )
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument(
        "--cases",
        type=int,
        default=6,
        help="Number of randomized fuzz cases for --suite fuzz/full.",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help=(
            "Run continuous fuzz waves for N total seconds (0 = single suite; "
            "combine with --suite aa or --check-aa for continuous A-vs-A)."
        ),
    )
    parser.add_argument(
        "--wave-s",
        type=float,
        default=0.0,
        help="Optional max seconds for this single wave before clean checkpoint.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing <out-dir>/progress.jsonl (SIGKILL-safe).",
    )
    parser.add_argument(
        "--layer1-interval-s",
        type=float,
        default=0.0,
        help="Optional interval (s) for interleaved Layer 1 fast fuzz waves.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 2),
        help="Parallel worker processes.",
    )
    parser.add_argument(
        "--providers",
        default="claude,codex,agy",
        help="Comma-separated providers (claude,codex,agy).",
    )
    parser.add_argument(
        "--no-daemon",
        action="store_true",
        help="Skip daemon invariant checker.",
    )
    parser.add_argument(
        "--bin-dir",
        default=None,
        help="Optional directory with claude/codex/agy binaries (else PATH).",
    )
    parser.add_argument(
        "--replay",
        default=None,
        help="Path to a dumped failure reproducer JSON file to replay.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for progress.jsonl, status.json, and reproducers.",
    )
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help="Dump JSON reports for passing cases as well as failures.",
    )
    args = parser.parse_args(argv)
    if args.resume and not args.out_dir:
        parser.error("--resume requires --out-dir")
    return args


def _load_replay(path: Path) -> tuple[list[WireFuzzSpec], bool, bool]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("kind") == "daemon":
        return [], True, False
    is_aa = doc.get("kind") == "aa_self_check"
    spec_doc = doc.get("spec") if isinstance(doc.get("spec"), dict) else doc
    if not is_aa and spec_doc.get("proxy_mode") is False:
        raise ValueError("cannot replay a scenario of the removed direct mode")
    spec = WireFuzzSpec.from_dict(spec_doc)
    validate_case_id(spec.case_id)
    validate_providers((spec.provider,))
    return [spec], False, is_aa


def _run_jobs(
    specs: list[WireFuzzSpec],
    run_daemon: bool,
    ca_dir: Path,
    opts: tuple[int, str | None, bool],
    tracker: LiveTracker,
) -> list[dict[str, Any]]:
    workers, bin_dir, is_aa = opts
    results: list[dict[str, Any]] = []
    total_jobs = len(specs) + (1 if run_daemon else 0)
    max_w = max(1, min(workers, total_jobs))
    with ProcessPoolExecutor(max_workers=max_w) as pool:
        fut_meta: dict[Future[dict[str, Any]], tuple[str, dict[str, Any] | None]] = {}
        for spec in specs:
            sdoc = spec.to_dict()
            fut = pool.submit(worker_run_case, sdoc, str(ca_dir), bin_dir, is_aa)
            fut_meta[fut] = (spec.case_id, sdoc)
        if run_daemon:
            fut = pool.submit(worker_run_daemon, str(ca_dir), bin_dir)
            fut_meta[fut] = ("daemon_invariants", None)
        for fut in as_completed(fut_meta):
            cid, meta_spec = fut_meta[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = crash_result(cid, meta_spec, exc, is_aa=is_aa)
            results.append(res)
            tracker.record_case(res)
    results.sort(key=lambda r: str(r["case_id"]))
    return results


def _run_campaign_mode(
    args: argparse.Namespace,
    provs: tuple[str, ...],
    ca_dir: Path,
    tracker: LiveTracker,
    *,
    is_aa: bool = False,
) -> int:
    mode = "aa" if is_aa else "ab"
    print(
        f"wire-fuzz campaign: mode={mode} "
        f"duration_s={args.duration_s} wave_s={args.wave_s} resume={args.resume} "
        f"seed={args.seed} workers={args.workers} prior_cases={tracker.total} "
        f"next_idx={tracker.next_random_idx}",
        flush=True,
    )
    cfg = CampaignConfig(
        seed=args.seed,
        duration_s=args.duration_s,
        workers=args.workers,
        providers=provs,
        bin_dir=args.bin_dir,
        run_daemon=(not is_aa) and (not args.no_daemon),
        layer1_interval_s=0.0 if is_aa else args.layer1_interval_s,
        wave_s=args.wave_s,
        is_aa=is_aa,
    )
    summary = run_continuous_campaign(cfg, ca_dir, tracker)
    write_atomic_json(tracker.out_dir / "summary.json", summary)
    l1_failed = int(summary["layer1_waves"]["failed"])
    l1_note = f", layer1_failed={l1_failed}" if l1_failed else ""
    ckpt_note = (
        f" (checkpoint: {tracker.out_dir})"
        if summary["stop_reason"] != "duration_complete"
        else ""
    )
    print(
        f"wire-fuzz campaign ({mode}) {summary['stop_reason']}: "
        f"{summary['passed']}/{summary['total']} passed, "
        f"{summary['failed']} failed{l1_note}, elapsed={summary['elapsed_s']}s, "
        f"next_idx={summary['next_random_idx']}{ckpt_note}",
        flush=True,
    )
    return 0 if tracker.total_failed() == 0 else 1


def _run_suite_mode(
    args: argparse.Namespace,
    ca_dir: Path,
    tracker: LiveTracker,
    run_opts: tuple[str, tuple[str, ...], bool, float],
) -> int:
    suite, provs, temp_out, t0 = run_opts
    if args.replay:
        specs, run_daemon, is_aa = _load_replay(Path(args.replay))
    else:
        is_aa = suite == "aa"
        specs = build_suite(suite, args.seed, args.cases, provs)
        run_daemon = (not is_aa) and ((not args.no_daemon) or (suite == "daemon"))
    print(
        f"wire-fuzz: suite={suite} seed={args.seed} "
        f"cases={len(specs)} daemon={run_daemon} workers={args.workers}",
        flush=True,
    )
    results = _run_jobs(
        specs,
        run_daemon,
        ca_dir,
        (args.workers, args.bin_dir, is_aa),
        tracker,
    )
    failed = [r for r in results if not r["passed"]]
    tracker.stop_reason = "suite_complete"
    summary = {
        "suite": suite,
        "seed": args.seed,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "allowlist": ALLOWLIST,
        "reproducers": tracker.reproducers,
        "results": results,
    }
    summary_path = tracker.out_dir / "summary.json"
    write_atomic_json(summary_path, summary)
    tracker.flush_status()
    out_note = (
        f" (summary: {summary_path})"
        if (not temp_out or failed or args.keep_all)
        else ""
    )
    print(
        f"wire-fuzz done: {summary['passed']}/{summary['total']} passed, "
        f"{summary['failed']} failed in {summary['elapsed_s']}s{out_note}",
        flush=True,
    )
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for the Layer 2 offline wire differential fuzzer CLI."""
    args = _parse_args(argv)
    provs = validate_providers(
        tuple(p.strip() for p in args.providers.split(",") if p.strip())
    )
    suite = "aa" if args.check_aa else args.suite
    t0 = time.monotonic()
    temp_out = args.out_dir is None
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(tempfile.mkdtemp(prefix=f"cliproxycli-wire-fuzz-s{args.seed}-"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_dir = Path(tempfile.mkdtemp(prefix="cliproxycli-fuzz-ca-"))
    failed_count = 1
    stop_reason = "error"
    try:
        init_ca_dir(ca_dir)
        is_campaign = args.duration_s > 0 and not args.replay
        is_aa = suite == "aa"
        tracker = LiveTracker(
            out_dir,
            TrackerConfig(
                suite=(
                    ("aa_campaign" if is_aa else "campaign") if is_campaign else suite
                ),
                seed=args.seed,
                target_duration_s=args.duration_s if is_campaign else None,
                keep_all=args.keep_all,
                resume=args.resume,
                providers=provs,
            ),
        )
        if is_campaign:
            rc = _run_campaign_mode(args, provs, ca_dir, tracker, is_aa=is_aa)
        else:
            rc = _run_suite_mode(args, ca_dir, tracker, (suite, provs, temp_out, t0))
        failed_count = tracker.total_failed()
        stop_reason = tracker.stop_reason
        return rc
    finally:
        shutil.rmtree(ca_dir, ignore_errors=True)
        complete = stop_reason in ("suite_complete", "duration_complete")
        if temp_out and complete and failed_count == 0 and not args.keep_all:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
