from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from test_daemon_pool import FakeAdapter, FakeClock, _cfg, _install_fakes
from test_probe_scheduler_starvation import _join

from cliproxycli.config import parse_config
from cliproxycli.daemon import (
    CLIProxyDaemon,
    DaemonOptions,
    PoolEngine,
    PoolOptions,
    server,
)
from cliproxycli.providers.base import OK
from cliproxycli.providers.probes import ProbeResult, ProbeTarget, probe_workspace


def test_proxy_starts_with_engine_clock_before_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    with closing(
        PoolEngine(parse_config(_cfg(tmp_path)), options=PoolOptions(clock=clock))
    ) as engine:
        daemon = CLIProxyDaemon(
            engine, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
        )
        start = server._start_uvicorn

        async def observe(srv, sock):
            assert daemon.proxy_address
            return await start(srv, sock)

        monkeypatch.setattr(server, "_start_uvicorn", observe)
        daemon.start()
        try:
            assert daemon._proxy and daemon._proxy._deps.clock() == clock()
        finally:
            daemon.stop()


def test_start_waits_for_previous_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        closing(PoolEngine(parse_config(_cfg(tmp_path)))) as engine,
        ThreadPoolExecutor(2) as workers,
    ):
        daemon = CLIProxyDaemon(
            engine, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
        ).start()
        entered, release = threading.Event(), threading.Event()
        teardown = daemon._teardown

        def paused(state, timeout) -> None:
            entered.set()
            assert release.wait(20)
            teardown(state, timeout)

        monkeypatch.setattr(daemon, "_teardown", paused)
        try:
            stopping = workers.submit(daemon.stop)
            assert entered.wait(20)
            starting = workers.submit(daemon.start)
            try:
                assert not starting.done()
                with pytest.raises(TimeoutError):
                    starting.result(0.5)
            finally:
                release.set()
                stopping.result(20)
                starting.result(20)
            assert daemon.control_address is not None
            assert engine.tunnel_waker is not None
        finally:
            daemon.stop()


def test_probe_keeps_inflight_target_and_interval_on_reload(tmp_path: Path) -> None:
    with closing(
        PoolEngine(parse_config(_cfg(tmp_path, probe_s=120, probe_jitter_s=0)))
    ) as engine:
        loop = engine._loop
        cfg = engine.config
        sched = loop._sync_scheduler(cfg)
        assert sched
        release = threading.Event()
        ran = []

        def run() -> ProbeResult:
            ran.append("a")
            assert release.wait(20)
            return ProbeResult("a", 1000, OK)

        target = ProbeTarget("a", run)
        sched.step([target], 1000)
        try:
            sched.step([], 1001)
            sched.jitter["a"] = 50
            assert loop._sync_scheduler(replace(cfg, probe_s=0)) is None
            updated = loop._sync_scheduler(replace(cfg, probe_s=240))
            assert updated
            assert not updated.jitter
            updated.step([target], 1002)
        finally:
            release.set()
            _join(sched)
        updated.step([target], 1003)
        _join(updated)
        assert ran == ["a"]
        assert updated.due("a", 1004) == 1240


def test_probe_reads_symlinked_token_without_replacing_link(tmp_path: Path) -> None:
    token = Path(".gemini/antigravity-cli/antigravity-oauth-token")
    source = tmp_path / "login"
    source.write_bytes(b"test")
    link = tmp_path / token
    link.parent.mkdir(parents=True)
    link.symlink_to(source)
    with probe_workspace(agy_home=str(tmp_path)) as (_, home):
        assert home and (Path(home) / token).read_bytes() == b"test"
    assert link.is_symlink()


def test_close_does_not_wait_for_a_hung_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    engine = PoolEngine(parse_config(_cfg(tmp_path)), options=PoolOptions(clock=clock))
    _install_fakes(engine, clock)
    entered, release = threading.Event(), threading.Event()
    original = FakeAdapter.read_usage

    def slow(adapter: FakeAdapter):
        entered.set()
        assert release.wait(20)
        return original(adapter)

    monkeypatch.setattr(FakeAdapter, "read_usage", slow)
    engine.start()
    try:
        assert entered.wait(20)
        engine.close(timeout=5)
        assert engine._loop._thread is None
    finally:
        release.set()
