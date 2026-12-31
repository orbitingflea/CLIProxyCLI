"""Crash-safe WAL (`progress.jsonl`), atomic status, and reproducer writer."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from e2e.wire_fuzz_masks import ALLOWLIST
from e2e.wire_fuzz_recheck_io import write_atomic_json
from e2e.wire_fuzz_spec import WireFuzzSpec

_RAND_IDX_RE = re.compile(r"_i(\d+)_")
_SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_case_id(case_id: str) -> str:
    """Validate that `case_id` is a safe single filename component."""
    if not _SAFE_CASE_ID_RE.fullmatch(case_id) or ".." in case_id:
        raise ValueError(f"unsafe case_id: {case_id!r}")
    return case_id


def dump_reproducer(out_dir: Path, res: dict[str, Any]) -> Path:
    """Atomically write full JSON reproducer report for one case."""
    cid = validate_case_id(str(res["case_id"]))
    folder = out_dir / ("cases" if res["passed"] else "failures")
    dump_path = folder / f"{cid}.json"
    payload = {
        **res,
        "replay_cmd": f"python3 tests/e2e/wire_fuzz.py --replay {dump_path}",
    }
    write_atomic_json(dump_path, payload)
    return dump_path


def print_case_line(res: dict[str, Any], dump_path: Path | None) -> None:
    """Emit one-line human-readable status update for a completed case."""
    status = "PASS" if res["passed"] else "FAIL"
    findings = res.get("findings", [])
    active = [f for f in findings if f.get("allowlisted") is None]
    allowed = [f for f in findings if f.get("allowlisted") is not None]
    cats = sorted({str(f["category"]) for f in active})
    extra = f" cats={','.join(cats)}" if cats else ""
    allow_s = f" allowlisted={len(allowed)}" if allowed else ""
    dump_s = f" repro={dump_path}" if dump_path and not res["passed"] else ""
    print(
        f"[{status}] {res['case_id']} ({res.get('elapsed_s', 0.0):.1f}s)"
        f" active={len(active)}{allow_s}{extra}{dump_s}",
        flush=True,
    )


def _coverage_key(res: dict[str, Any]) -> str:
    spec_d = res.get("spec")
    if isinstance(spec_d, dict):
        spec = WireFuzzSpec.from_dict(spec_d)
        lane = "aa" if res.get("kind") == "aa_self_check" else "proxy"
        return (
            f"{spec.category()}/{lane}/{spec.provider}/{spec.mode}/"
            f"{spec.driver}/{spec.token_state}"
        )
    return str(res.get("kind") or "daemon")


def _extract_active_findings(res: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for finding in res.get("findings", []):
        if finding.get("allowlisted") is not None:
            continue
        out.append(
            {
                "category": str(finding.get("category") or "unknown"),
                "endpoint": str(finding.get("endpoint") or ""),
                "detail": str(finding.get("detail") or "")[:220],
            }
        )
    return out


@dataclass(frozen=True)
class TrackerConfig:
    """Configuration for `LiveTracker` WAL and status tracking."""

    suite: str
    seed: int
    target_duration_s: float | None = None
    keep_all: bool = False
    resume: bool = False
    providers: tuple[str, ...] | None = None


class LiveTracker:
    """Crash-safe WAL (`progress.jsonl`) and atomic `status.json` tracker."""

    def __init__(self, out_dir: Path, cfg: TrackerConfig) -> None:
        self.out_dir = out_dir
        self._identity: dict[str, Any] = {"suite": cfg.suite, "seed": cfg.seed}
        if cfg.providers is not None:
            self._identity["providers"] = list(cfg.providers)
        self.target_duration_s = cfg.target_duration_s
        self.keep_all = cfg.keep_all
        self.t0 = time.monotonic()
        self.prior_elapsed_s = 0.0
        self.last_layer1 = (0, 0.0)
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.stop_reason = "running"
        self.total = 0
        self.passed = 0
        self.failed = 0
        self.next_random_idx = 0
        self.completed_case_ids: set[str] = set()
        self.completed_random_indices: set[int] = set()
        self.truncated_tail_bytes = 0
        self.reproducers: dict[str, str] = {}
        self.coverage: dict[str, dict[str, int]] = defaultdict(
            lambda: {"passed": 0, "failed": 0}
        )
        self.clusters: dict[str, dict[str, Any]] = {}
        self.layer1_waves: dict[str, Any] = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "last_seed": None,
        }
        self._progress_path = out_dir / "progress.jsonl"
        self._status_path = out_dir / "status.json"
        if cfg.resume:
            self.load_checkpoint()
        else:
            with contextlib.suppress(FileNotFoundError):
                self._progress_path.unlink()
            with contextlib.suppress(FileNotFoundError):
                self._status_path.unlink()

    def elapsed_s(self) -> float:
        """Cumulative active campaign elapsed seconds across resumed waves."""
        return self.prior_elapsed_s + (time.monotonic() - self.t0)

    def total_failed(self) -> int:
        """Return total failures across Layer 2 cases and Layer 1 waves."""
        return self.failed + int(self.layer1_waves.get("failed", 0))

    def _mark_random_completed(self, ridx: int | None) -> None:
        if ridx is None:
            return
        self.completed_random_indices.add(ridx)
        while self.next_random_idx in self.completed_random_indices:
            self.next_random_idx += 1

    def _add_cluster_entries(
        self, case_id: str, active_findings: list[dict[str, str]]
    ) -> None:
        for finding in active_findings:
            fkey = f"{finding.get('category')}|{finding.get('endpoint')}"
            ent = self.clusters.setdefault(
                fkey, {"count": 0, "sample_cases": [], "sample_detail": ""}
            )
            ent["count"] += 1
            if case_id not in ent["sample_cases"] and len(ent["sample_cases"]) < 5:
                ent["sample_cases"].append(case_id)
            if not ent["sample_detail"]:
                ent["sample_detail"] = finding.get("detail", "")[:220]

    def _apply_record(self, rec: dict[str, Any]) -> None:
        rec_elapsed = rec.get("elapsed_s")
        if rec.get("record_type") == "layer1":
            self.layer1_waves["total"] += 1
            self.layer1_waves["passed" if rec.get("passed") else "failed"] += 1
            self.layer1_waves["last_seed"] = rec.get("seed")
            _, elapsed = self.last_layer1
            if isinstance(rec_elapsed, (int, float)):
                elapsed = max(elapsed, rec_elapsed)
            self.last_layer1 = self.total, elapsed
            return
        cid = str(rec.get("case_id") or "")
        passed = bool(rec.get("passed"))
        self.total += 1
        if passed:
            self.passed += 1
        else:
            self.failed += 1
        if cid:
            self.completed_case_ids.add(cid)
        raw_idx = rec.get("random_idx")
        self._mark_random_completed(
            raw_idx if isinstance(raw_idx, int) and raw_idx >= 0 else None
        )
        ckey = str(rec.get("coverage_key") or rec.get("kind") or "wire_diff")
        self.coverage[ckey]["passed" if passed else "failed"] += 1
        repro = rec.get("reproducer")
        if not passed and isinstance(repro, str) and repro:
            self.reproducers[cid] = repro
        af = rec.get("active_findings")
        if isinstance(af, list):
            self._add_cluster_entries(cid, [x for x in af if isinstance(x, dict)])

    def _commit(self, record: dict[str, Any]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        record["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record["elapsed_s"] = round(self.elapsed_s(), 2)
        with self._progress_path.open("ab") as stream:
            if stream.tell() == 0:
                record["campaign"] = self._identity
            stream.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self._apply_record(record)
        self.flush_status()

    def _load_status_meta(self) -> None:
        try:
            st = json.loads(self._status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(st, dict) or not self._identity.keys() <= st.keys():
            return
        identity = {key: st[key] for key in self._identity}
        if identity != self._identity:
            raise ValueError(f"checkpoint mismatch in {self._status_path}")
        if isinstance(st.get("started_at"), str):
            self.started_at = st["started_at"]
        st_el = st.get("elapsed_s")
        if isinstance(st_el, (int, float)) and st_el > 0:
            self.prior_elapsed_s = max(self.prior_elapsed_s, float(st_el))

    def load_checkpoint(self) -> None:
        """Reload WAL from `progress.jsonl`, safely truncating any partial tail."""
        self._load_status_meta()
        if not self._progress_path.exists():
            return
        valid_offset = 0
        file_size = self._progress_path.stat().st_size
        with open(self._progress_path, "rb+") as stream:
            while True:
                raw = stream.readline()
                if not raw or not raw.endswith(b"\n"):
                    break
                try:
                    rec = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    break
                if not isinstance(rec, dict):
                    break
                if not valid_offset and rec.get("campaign") != self._identity:
                    raise ValueError(f"checkpoint mismatch in {self._progress_path}")
                elapsed = rec.get("elapsed_s")
                if isinstance(elapsed, (int, float)):
                    self.prior_elapsed_s = max(self.prior_elapsed_s, elapsed)
                self._apply_record(rec)
                valid_offset = stream.tell()
            if valid_offset < file_size:
                self.truncated_tail_bytes = file_size - valid_offset
                stream.truncate(valid_offset)
                stream.flush()
                os.fsync(stream.fileno())

    def record_case(
        self, res: dict[str, Any], *, random_idx: int | None = None
    ) -> Path | None:
        """Persist one completed case to WAL + status.json durably."""
        cid = str(res["case_id"])
        if random_idx is None and (match := _RAND_IDX_RE.search(cid)):
            random_idx = int(match.group(1))
        dpath = (
            dump_reproducer(self.out_dir, res)
            if self.keep_all or not res["passed"]
            else None
        )
        self._commit(
            {
                "record_type": "case",
                "case_id": cid,
                "kind": res.get("kind"),
                "coverage_key": _coverage_key(res),
                "random_idx": random_idx,
                "passed": res["passed"],
                "case_elapsed_s": res.get("elapsed_s", 0.0),
                "active_count": res.get("active_count", 0),
                "allowlisted_count": res.get("allowlisted_count", 0),
                "reproducer": str(dpath) if dpath and not res["passed"] else None,
                "active_findings": _extract_active_findings(res),
            }
        )
        print_case_line(res, dpath)
        return dpath

    def record_layer1_wave(self, seed: int, ok: bool) -> None:
        """Durably record one interleaved Layer 1 fast filesystem/mount wave."""
        self._commit(
            {
                "record_type": "layer1",
                "wave": self.layer1_waves["total"] + 1,
                "seed": seed,
                "cases": 36,
                "passed": ok,
            },
        )

    def status_doc(self) -> dict[str, Any]:
        """Return live campaign snapshot dictionary for `status.json`."""
        elapsed = max(0.001, self.elapsed_s())
        rem = (
            round(max(0.0, self.target_duration_s - elapsed), 2)
            if self.target_duration_s is not None
            else None
        )
        return {
            **self._identity,
            "started_at": self.started_at,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_s": round(elapsed, 2),
            "target_duration_s": self.target_duration_s,
            "remaining_s": rem,
            "stop_reason": self.stop_reason,
            "next_random_idx": self.next_random_idx,
            "truncated_tail_bytes": self.truncated_tail_bytes,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "cases_per_hour": round(self.total / (elapsed / 3600.0), 1),
            "allowlist": ALLOWLIST,
            "coverage_matrix": dict(sorted(self.coverage.items())),
            "failure_clusters": dict(
                sorted(self.clusters.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
            ),
            "reproducers": self.reproducers,
            "layer1_waves": self.layer1_waves,
        }

    def flush_status(self) -> None:
        """Atomically write `<out-dir>/status.json` with fsync."""
        write_atomic_json(self._status_path, self.status_doc())
