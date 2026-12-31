"""Regression tests for `CLIProxyDaemon.start()` cleanup on loop/thread failure."""

from __future__ import annotations

import asyncio
import gc
import socket
import threading
import warnings
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from starlette.applications import Starlette
from test_daemon_server import MGMT_KEY, RUNNER_KEY, SIGN_KEY

from cliproxycli.config import parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon import server as server_mod
from cliproxycli.daemon.apps import HttpServerLimits


def _make_engine(tmp_path: Path) -> PoolEngine:
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "management": {"listen": "127.0.0.1", "port": 8733, "key": MGMT_KEY},
            "clients": [{"name": "runner1", "key": RUNNER_KEY, "role": "runner"}],
        }
    )
    return PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY))


def _spy_bind(
    monkeypatch: pytest.MonkeyPatch,
) -> list[socket.socket]:
    bound: list[socket.socket] = []
    real_bind = server_mod._bind_uvicorn

    def _recording_bind(
        app: Starlette, host: str, port: int, limits: HttpServerLimits
    ) -> tuple[uvicorn.Server, socket.socket, tuple[str, int]]:
        srv, sock, addr = real_bind(app, host, port, limits)
        bound.append(sock)
        return srv, sock, addr

    monkeypatch.setattr(server_mod, "_bind_uvicorn", _recording_bind)
    return bound


def _assert_clean_after_failure(
    daemon: CLIProxyDaemon,
    engine: PoolEngine,
    bound_socks: list[socket.socket],
) -> None:
    assert len(bound_socks) == 2
    assert all(sock.fileno() == -1 for sock in bound_socks)
    assert daemon.hub._closed is True
    assert daemon.hub.publish not in engine.subscribers
    assert daemon.hub.reconcile_config not in engine.config_listeners
    assert daemon.control_address is None
    assert daemon.management_address is None


def test_start_cleans_up_sockets_and_hub_when_new_event_loop_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _make_engine(tmp_path)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    bound_socks: list[socket.socket] = []
    try:
        with monkeypatch.context() as mp:
            bound_socks = _spy_bind(mp)

            def _fail_new_loop() -> asyncio.AbstractEventLoop:
                raise OSError("cannot create event loop")

            mp.setattr(server_mod.asyncio, "new_event_loop", _fail_new_loop)
            with pytest.raises(OSError, match="cannot create event loop"):
                daemon.start()

        _assert_clean_after_failure(daemon, engine, bound_socks)

        daemon.start()
        assert daemon.control_address is not None
        assert daemon.management_address is not None
        assert daemon.hub._closed is False
        assert daemon.hub.publish in engine.subscribers
        daemon.stop()
    finally:
        for sock in bound_socks:
            sock.close()
        daemon.stop()
        engine.close()


def test_start_cleans_up_loop_sockets_and_hub_when_thread_start_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _make_engine(tmp_path)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    bound_socks: list[socket.socket] = []
    created_loops: list[asyncio.AbstractEventLoop] = []
    real_new_loop = asyncio.new_event_loop
    real_thread = threading.Thread

    class _FailingThread(real_thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    try:
        with monkeypatch.context() as mp:
            bound_socks = _spy_bind(mp)

            def _recording_new_loop() -> asyncio.AbstractEventLoop:
                loop = real_new_loop()
                created_loops.append(loop)
                return loop

            mp.setattr(server_mod.asyncio, "new_event_loop", _recording_new_loop)
            mp.setattr(server_mod.threading, "Thread", _FailingThread)
            with pytest.raises(RuntimeError, match="can't start new thread"):
                daemon.start()

        _assert_clean_after_failure(daemon, engine, bound_socks)
        assert len(created_loops) == 1
        assert created_loops[0].is_closed()

        daemon.start()
        assert daemon.control_address is not None
        assert daemon.management_address is not None
        daemon.stop()
    finally:
        for sock in bound_socks:
            sock.close()
        for loop in created_loops:
            if not loop.is_closed():
                loop.close()
        daemon.stop()
        engine.close()


def test_start_cleans_up_started_thread_when_ready_wait_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _make_engine(tmp_path)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    bound_socks: list[socket.socket] = []
    created_loops: list[asyncio.AbstractEventLoop] = []
    started_threads: list[threading.Thread] = []
    real_new_loop = asyncio.new_event_loop
    real_thread = threading.Thread
    real_event = threading.Event

    class _RecordingThread(real_thread):
        def start(self) -> None:
            started_threads.append(self)
            super().start()

    class _FailingEvent(real_event):
        def wait(self, timeout: float | None = None) -> bool:
            raise RuntimeError("interrupted while waiting for loop")

    ready_created = False

    def _make_event(*args: Any, **kwargs: Any) -> threading.Event:
        nonlocal ready_created
        if not ready_created:
            ready_created = True
            return _FailingEvent(*args, **kwargs)
        return real_event(*args, **kwargs)

    try:
        with monkeypatch.context() as mp:
            bound_socks = _spy_bind(mp)

            def _recording_new_loop() -> asyncio.AbstractEventLoop:
                loop = real_new_loop()
                created_loops.append(loop)
                return loop

            mp.setattr(server_mod.asyncio, "new_event_loop", _recording_new_loop)
            mp.setattr(server_mod.threading, "Thread", _RecordingThread)
            mp.setattr(server_mod.threading, "Event", _make_event)
            with pytest.raises(RuntimeError, match="interrupted while waiting"):
                daemon.start()

        _assert_clean_after_failure(daemon, engine, bound_socks)
        assert len(started_threads) == 1
        assert not started_threads[0].is_alive()
        assert len(created_loops) == 1
        assert created_loops[0].is_closed()

        daemon.start()
        assert daemon.control_address is not None
        assert daemon.management_address is not None
        daemon.stop()
    finally:
        for sock in bound_socks:
            sock.close()
        for loop in created_loops:
            if not loop.is_closed():
                if loop.is_running():
                    loop.call_soon_threadsafe(loop.stop)
                else:
                    loop.close()
        for thread in started_threads:
            if thread.is_alive():
                thread.join(timeout=2.0)
        daemon.stop()
        engine.close()


def test_start_cleans_up_when_set_event_loop_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _make_engine(tmp_path)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    bound_socks: list[socket.socket] = []
    created_loops: list[asyncio.AbstractEventLoop] = []
    real_new_loop = asyncio.new_event_loop
    try:
        with monkeypatch.context() as mp:
            bound_socks = _spy_bind(mp)

            def _recording_new_loop() -> asyncio.AbstractEventLoop:
                loop = real_new_loop()
                created_loops.append(loop)
                return loop

            def _fail_set_loop(_loop: asyncio.AbstractEventLoop | None) -> None:
                raise RuntimeError("set_event_loop failed")

            mp.setattr(server_mod.asyncio, "new_event_loop", _recording_new_loop)
            mp.setattr(server_mod.asyncio, "set_event_loop", _fail_set_loop)
            mp.setattr(threading, "excepthook", lambda _args: None)
            with pytest.raises(RuntimeError, match="failed to start"):
                daemon.start()

        _assert_clean_after_failure(daemon, engine, bound_socks)
        assert len(created_loops) == 1
        assert created_loops[0].is_closed()
    finally:
        for sock in bound_socks:
            sock.close()
        for loop in created_loops:
            if not loop.is_closed():
                loop.close()
        daemon.stop()
        engine.close()


def test_start_cleans_up_when_loop_thread_exits_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _make_engine(tmp_path)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    bound_socks: list[socket.socket] = []
    real_start = server_mod._start_loop_thread
    try:
        with monkeypatch.context() as mp:
            bound_socks = _spy_bind(mp)

            def _start_then_kill_loop() -> (
                tuple[asyncio.AbstractEventLoop, threading.Thread]
            ):
                loop, thread = real_start()
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=2.0)
                return loop, thread

            mp.setattr(server_mod, "_start_loop_thread", _start_then_kill_loop)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                with pytest.raises(RuntimeError):
                    daemon.start()
                gc.collect()
            runtime_warnings = [
                w for w in caught if issubclass(w.category, RuntimeWarning)
            ]
            assert runtime_warnings == []

        _assert_clean_after_failure(daemon, engine, bound_socks)
    finally:
        for sock in bound_socks:
            sock.close()
        daemon.stop()
        engine.close()
