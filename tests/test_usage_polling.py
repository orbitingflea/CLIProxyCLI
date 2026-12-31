"""Tests for the concurrent usage polls of the background pool loop."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_daemon_pool import FakeAdapter, FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolEvent, PoolOptions
from cliproxycli.model import AcquireRequest, ForcedSwitch, UsageSnapshot

KEY = "client-key-0123456789abcdef"
WAIT_S = 20.0


@contextmanager
def _pool(
    tmp_path: Path, count: int
) -> Generator[tuple[PoolEngine, dict[str, FakeAdapter]]]:
    clock = FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0.0,
            "clients": [{"name": "c1", "key": KEY, "role": "runner"}],
            "accounts": [
                {"id": f"cx-{i}", "provider": "codex", "home": str(tmp_path / f"h{i}")}
                for i in range(count)
            ],
        }
    )
    engine = PoolEngine(cfg, options=PoolOptions(clock=clock))
    try:
        yield engine, _install_fakes(engine, clock)
    finally:
        engine.close()


def _patch_reads(
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[FakeAdapter, Callable[[], UsageSnapshot]], UsageSnapshot],
) -> None:
    plain = FakeAdapter.read_usage

    def patched(self: FakeAdapter, *, force: bool = False) -> UsageSnapshot:
        return read(self, lambda: plain(self, force=force))

    monkeypatch.setattr(FakeAdapter, "read_usage", patched)


def test_hung_provider_does_not_delay_the_switch_of_another_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _pool(tmp_path, 3) as (engine, fakes):
        engine.tick()
        out = engine.acquire("c1", "l1", AcquireRequest("codex", "long", "c1"))
        assert out.lease is not None
        used = out.lease.account_id
        fakes[used].used_5h = 1.0
        hung = next(aid for aid in fakes if aid != used)
        release, switched = threading.Event(), threading.Event()

        def read(
            fake: FakeAdapter, answer: Callable[[], UsageSnapshot]
        ) -> UsageSnapshot:
            if fake.account_id == hung:
                assert release.wait(WAIT_S)
            return answer()

        def hear(event: PoolEvent) -> None:
            if isinstance(event, ForcedSwitch):
                switched.set()

        _patch_reads(monkeypatch, read)
        engine.subscribe(hear)
        fakes[used].clock.advance(engine.config.usage_ttl_s + 1.0)
        tick = threading.Thread(target=engine.tick)
        tick.start()
        try:
            assert switched.wait(WAIT_S)
            assert tick.is_alive()
        finally:
            release.set()
            tick.join(WAIT_S)
        assert [fake.usage_calls for fake in fakes.values()] == [2, 2, 2]


def test_polls_run_four_at_a_time_and_end_with_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _pool(tmp_path, 10) as (engine, fakes):
        started, release = threading.Semaphore(0), threading.Event()

        def read(
            _fake: FakeAdapter, answer: Callable[[], UsageSnapshot]
        ) -> UsageSnapshot:
            started.release()
            assert release.wait(WAIT_S)
            return answer()

        _patch_reads(monkeypatch, read)
        engine.start()
        for _ in range(4):
            assert started.acquire(timeout=WAIT_S)
        assert not started.acquire(timeout=0.2)
        engine.stop(timeout=0.0)
        release.set()
        engine.stop(timeout=WAIT_S)
        assert sum(fake.usage_calls for fake in fakes.values()) == 4


def test_failed_poll_worker_fails_the_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _pool(tmp_path, 2) as (engine, fakes):

        def read(
            fake: FakeAdapter, answer: Callable[[], UsageSnapshot]
        ) -> UsageSnapshot:
            if fake.account_id == "cx-0":
                raise AssertionError("unexpected")
            return answer()

        _patch_reads(monkeypatch, read)
        with pytest.raises(ExceptionGroup, match="usage polls failed"):
            engine.tick()
        assert engine.snapshots["cx-1"].health == "healthy"
        assert fakes["cx-1"].usage_calls == 1
