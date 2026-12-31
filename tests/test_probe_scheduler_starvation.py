"""Regression tests for ProbeScheduler new-target due-time anchoring (#881)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from cliproxycli.providers.base import OK
from cliproxycli.providers.probes import (
    ProbeResult,
    ProbeScheduler,
    ProbeSetup,
    ProbeTarget,
)

NOW = 1_700_000_000.0


def _join(sched: ProbeScheduler) -> None:
    assert sched.thread is not None
    sched.thread.join(timeout=5.0)
    assert not sched.thread.is_alive()


def test_new_target_added_while_slow_probe_runs_is_not_starved() -> None:
    ran: list[str] = []
    release = threading.Event()
    sched = ProbeScheduler(
        ProbeSetup(interval_s=100.0, jitter_s=0.0),
        logging.getLogger("test.probe.starvation.while_running"),
        "acct",
    )

    def make_run(key: str) -> Callable[[], ProbeResult]:
        def _fn() -> ProbeResult:
            assert release.wait(5.0)
            ran.append(key)
            return ProbeResult(key, NOW, OK)

        return _fn

    a = ProbeTarget("a", make_run("a"))
    c = ProbeTarget("c", make_run("c"))

    sched.step([a], NOW)
    try:
        sched.step([a, c], NOW + 10.0)
        assert sched.due("c", NOW + 120.0) == NOW + 10.0
    finally:
        release.set()
        _join(sched)

    sched.step([a, c], NOW + 120.0)
    _join(sched)
    assert ran == ["a", "c"]


def test_new_target_seen_when_existing_targets_overdue_is_not_starved() -> None:
    ran: list[str] = []
    sched = ProbeScheduler(
        ProbeSetup(interval_s=100.0, jitter_s=0.0),
        logging.getLogger("test.probe.starvation.overdue"),
        "acct",
    )

    def make_run(key: str) -> Callable[[], ProbeResult]:
        def _fn() -> ProbeResult:
            ran.append(key)
            return ProbeResult(key, NOW, OK)

        return _fn

    a = ProbeTarget("a", make_run("a"))
    b = ProbeTarget("b", make_run("b"))
    c = ProbeTarget("c", make_run("c"))

    sched.step([a, b], NOW)
    _join(sched)

    sched.step([a, b, c], NOW + 120.0)
    _join(sched)
    assert ran == ["a", "b"]
    assert sched.due("c", NOW + 240.0) == NOW + 120.0

    sched.step([a, b, c], NOW + 240.0)
    _join(sched)
    assert ran == ["a", "b", "a"]
    assert sched.due("c", NOW + 360.0) == NOW + 120.0

    sched.step([a, b, c], NOW + 360.0)
    _join(sched)
    assert ran == ["a", "b", "a", "c"]


def test_new_target_keeps_initial_anchor_with_jitter_and_resets_on_removal() -> None:
    ran: list[str] = []
    sched = ProbeScheduler(
        ProbeSetup(interval_s=100.0, jitter_s=50.0),
        logging.getLogger("test.probe.starvation.jitter"),
        "acct",
    )

    def make_run(key: str) -> Callable[[], ProbeResult]:
        def _fn() -> ProbeResult:
            ran.append(key)
            return ProbeResult(key, NOW, OK)

        return _fn

    a = ProbeTarget("a", make_run("a"))
    c = ProbeTarget("c", make_run("c"))

    sched.step([a], NOW)
    _join(sched)

    due_at = sched.next_due([a, c], NOW + 160.0)
    assert due_at is not None and due_at <= NOW + 160.0
    assert "c" not in sched.base

    sched.step([a, c], NOW + 160.0)
    _join(sched)
    assert ran == ["a", "a"]
    assert sched.due("c", NOW + 320.0) == NOW + 160.0

    sched.step([a, c], NOW + 320.0)
    _join(sched)
    assert ran == ["a", "a", "c"]

    sched.step([a], NOW + 480.0)
    assert "c" not in sched.base
    _join(sched)
    assert ran == ["a", "a", "c", "a"]

    sched.step([a, c], NOW + 640.0)
    _join(sched)
    assert ran == ["a", "a", "c", "a", "a"]
    assert sched.due("c", NOW + 700.0) == NOW + 640.0
