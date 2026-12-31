"""Simulated clock and worker pool for wire-fuzz campaign tests."""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any
from unittest import mock

from e2e import wire_fuzz as fuzz_cli
from e2e import wire_fuzz_campaign as camp
from e2e.wire_fuzz_recheck_policy import ProbeResult
from e2e.wire_fuzz_spec import WireFuzzSpec


def make_spec(
    provider: str = "claude",
    mode: str = "host",
    driver: str = "oneshot",
) -> WireFuzzSpec:
    """Build a synthetic `WireFuzzSpec` for wire-diff unit tests."""
    return WireFuzzSpec(
        case_id=f"test_{provider}_{mode}_{driver}",
        seed=1,
        provider=provider,
        mode=mode,
        driver=driver,
    )


def make_req(
    endpoint: str,
    *,
    query: str = "",
    auth: str | None = None,
    body_json: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a synthetic captured HTTP request dict for wire-diff tests."""
    method, rest = endpoint.split(" ", 1)
    host, path = rest.split("/", 1)
    hdrs: list[list[str]] = (
        extra.pop("headers")
        if "headers" in extra
        else [["host", host], *([["authorization", auth]] if auth is not None else [])]
    )
    body_text = (
        extra.pop("body_text")
        if "body_text" in extra
        else (
            json.dumps(body_json, separators=(",", ":"))
            if body_json is not None
            else None
        )
    )
    raw_len = len(body_text.encode("utf-8")) if body_text is not None else 0
    return {
        "method": method,
        "host": host,
        "path": f"/{path}",
        "query": query,
        "headers_list": hdrs,
        "headers": {k.lower(): v for k, v in hdrs},
        "body_json": body_json,
        "body_text": body_text,
        "body_b64": None,
        "body_raw_len": raw_len,
        "body_decoded_len": raw_len,
        "content_encoding": "",
        "decompress_error": None,
        "response_status": 200,
        "source": "session",
        **extra,
    }


@contextlib.contextmanager
def fixed_fuzz_tempdirs(*paths: Path) -> Generator[None]:
    """Patch `wire_fuzz.tempfile.mkdtemp` to return pre-created `paths` in order."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
    with (
        mock.patch.object(
            fuzz_cli,
            "tempfile",
            mock.Mock(mkdtemp=mock.Mock(side_effect=list(map(str, paths)))),
        ),
        mock.patch.object(fuzz_cli, "init_ca_dir"),
    ):
        yield


def write_exec(path: Path, body: str) -> Path:
    """Write an executable POSIX shell script."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def write_recheck_result(
    run_dir: Path,
    probe: ProbeResult,
    *,
    passed: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    """Write a structured `provider_result.json` inside `run_dir`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "provider": probe.provider,
        "passed": passed,
        "executed_probe": probe.to_dict(),
        "reproducers": [],
        **extra,
    }
    (run_dir / "provider_result.json").write_text(json.dumps(doc), encoding="utf-8")
    return doc


def fake_case(
    case_id: str, *, passed: bool = True, kind: str = "wire_diff"
) -> dict[str, Any]:
    """Build one finished case result."""
    findings = (
        []
        if passed
        else [
            {
                "category": "body_diff",
                "endpoint": "POST chatgpt.com/backend-api/codex/responses",
                "detail": "field mismatch at $.model",
                "allowlisted": None,
            }
        ]
    )
    return {
        "case_id": case_id,
        "kind": kind,
        "spec": WireFuzzSpec(case_id, 42, "codex", "host", "oneshot").to_dict(),
        "passed": passed,
        "elapsed_s": 0.4,
        "findings": findings,
        "active_count": len(findings),
        "allowlisted_count": 0,
    }


class SimCampaign:
    """Worker pool whose jobs take simulated time, whatever the machine load."""

    def __init__(
        self,
        case_s: Callable[[int], float],
        outcome: Callable[..., Any] | None,
        on_wait: Callable[[], None] | None,
    ) -> None:
        self.now = 0.0
        self.jobs: list[tuple[Any, ...]] = []
        self.pools: list[dict[str, Any]] = []
        self._case_s = case_s
        self._outcome = outcome
        self._on_wait = on_wait

    def monotonic(self) -> float:
        """Return simulated seconds."""
        return self.now

    def make_pool(self, **kwargs: Any) -> Any:
        """Stand in for the `ProcessPoolExecutor` constructor."""
        self.pools.append(kwargs)
        return mock.Mock(submit=self._submit, _processes={}, _broken=False)

    def _submit(self, fn: Any, *args: Any) -> Any:
        done_at = self.now + self._case_s(len(self.jobs))
        self.jobs.append((fn, *args))

        def result() -> Any:
            if fn is camp._run_layer1_wave:
                return fn(*args)
            if self._outcome is not None:
                return self._outcome(*args)
            kind = "aa_self_check" if args[3] else "wire_diff"
            return fake_case(args[0]["case_id"], kind=kind)

        return mock.Mock(done_at=done_at, result=result)

    def wait(
        self, fs: list[Any], timeout: float, return_when: str
    ) -> tuple[set[Any], set[Any]]:
        """Advance the clock to the first finished job or the timeout."""
        del return_when
        if self._on_wait is not None:
            self._on_wait()
        first = min(f.done_at for f in fs)
        self.now = max(self.now, min(first, self.now + timeout))
        done = {f for f in fs if f.done_at <= self.now}
        return done, set(fs) - done


@contextlib.contextmanager
def simulated_campaign(
    case_s: float | Callable[[int], float] = 30.0,
    *,
    outcome: Callable[..., Any] | None = None,
    on_wait: Callable[[], None] | None = None,
) -> Generator[SimCampaign]:
    """Run campaigns on simulated time; `case_s` is the seconds of the nth job."""
    seconds = case_s if callable(case_s) else lambda _n: case_s
    sim = SimCampaign(seconds, outcome, on_wait)
    with (
        mock.patch.object(time, "monotonic", sim.monotonic),
        mock.patch.object(camp, "ProcessPoolExecutor", sim.make_pool),
        mock.patch.object(camp, "wait", sim.wait),
    ):
        yield sim
