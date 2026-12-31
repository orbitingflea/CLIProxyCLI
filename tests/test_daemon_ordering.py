from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from test_daemon_pool import (
    KEY_A,
    KEY_B,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _cfg,
    _install_fakes,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.pool_state import cache_access_token_locked
from cliproxycli.daemon.sse import EventHub
from cliproxycli.daemon.types import LeaseReport, PoolEvent
from cliproxycli.model import AcquireRequest, ForcedSwitch, Lease


@pytest.fixture
def pool(tmp_path: Path) -> Generator[PoolEngine]:
    clock = FakeClock()
    with closing(
        PoolEngine(
            parse_config(_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
        )
    ) as engine:
        _install_fakes(engine, clock)
        yield engine


def _proxy(pool: PoolEngine, name: str = "lease") -> Lease:
    result = pool.acquire("px", name, AcquireRequest("claude", "long", "px"))
    assert result.lease is not None
    return result.lease


@pytest.mark.parametrize("release", [False, True])
def test_failed_login_invalidates_even_an_inflight_credential(
    pool: PoolEngine, release: bool
) -> None:
    out = pool.acquire("px", "lease", AcquireRequest("codex", "long", "px"))
    assert out.credential and out.lease
    aid = out.lease.account_id
    assert aid in pool.token_cache
    ticket = pool.snapshots.ticket()
    report = LeaseReport(error_kind="needs_login")
    if release:
        pool.release("px", "lease", out.lease.lease_epoch, report=report)
    else:
        pool.report("px", "lease", out.lease.lease_epoch, report)
    with pool.lock:
        assert aid not in pool.token_cache
        assert cache_access_token_locked(pool, out.credential, ticket) is None
        assert aid not in pool.token_cache


def test_reload_does_not_publish_before_waking_and_saving(
    pool: PoolEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _proxy(pool)
    entered, release = threading.Event(), threading.Event()
    order: list[str] = []
    original = pool.save_leases

    def save() -> None:
        entered.set()
        assert release.wait(20)
        original()
        order.append("saved")

    monkeypatch.setattr(pool, "save_leases", save)
    pool.subscribe(lambda _: order.append("switch"))
    with ThreadPoolExecutor(1) as workers:
        reload = workers.submit(pool.reload, replace(pool.config, clients=()))
        try:
            assert entered.wait(20)
            pool.config_store._notify()
        finally:
            release.set()
        reload.result(20)
    assert order == ["saved", "switch"]


@pytest.mark.parametrize("persistent", [False, True])
def test_wake_failure_still_saves_and_close_retries_wake(
    pool: PoolEngine, persistent: bool
) -> None:
    lease = _proxy(pool)

    class BrokenWaker:
        def wake_lease(self, client_name: str, lease_id: str, lease_epoch: int) -> int:
            raise OSError("wake failed")

    pool.set_tunnel_waker(BrokenWaker())
    with pytest.raises(OSError, match="wake failed"):
        pool.reload(replace(pool.config, clients=()))
    assert not pool.lease_core.dirty
    if persistent:
        try:
            with pytest.raises(OSError, match="wake failed"):
                pool.close()
            with pytest.raises(sqlite3.ProgrammingError):
                pool.lease_table.load(pool.now())
        finally:
            pool.set_tunnel_waker(None)
        return
    waker = RecordingWaker(pool)
    pool.set_tunnel_waker(waker)
    pool.close()
    assert waker.closed == [(*lease.key, lease.lease_epoch)]
    assert not pool.lease_core.pending_logs


@pytest.mark.parametrize("reload", [True, False])
def test_partial_switch_batch_keeps_first_event(
    pool: PoolEngine, monkeypatch: pytest.MonkeyPatch, reload: bool
) -> None:
    _proxy(pool, "one")
    _proxy(pool, "two")
    sent: list[PoolEvent] = []
    pool.subscribe(sent.append)
    end = pool.end_lease_locked

    def fail_second(lease: Lease, reason=None):
        if lease.lease_id == "two":
            raise RuntimeError("second lease")
        return end(lease, reason)

    monkeypatch.setattr(pool, "end_lease_locked", fail_second)
    with pytest.raises(RuntimeError, match="second lease"):
        if reload:
            pool.reload(replace(pool.config, clients=()))
        else:
            pool.revoke_client("px")
    assert [event.lease_id for event in sent] == ["one"]
    assert not pool.lease_core.pending_logs


def test_delayed_notices_authorize_streams_against_live_config(
    pool: PoolEngine,
) -> None:
    initial = pool.config
    current = replace(initial.clients[0], key=KEY_B)
    received: list[bool] = []

    def rotate(_old: Config, new: Config) -> None:
        if not new.clients:
            pool.reload(replace(initial, clients=(current,)))
            assert hub.register("px", loop, KEY_B)
            assert hub.publish(ForcedSwitch("px", "new", 1, "cl-1", "rate_limited"))
            assert old
            received.append(bool(old._queue))

    pool.subscribe_config(rotate)
    with closing(asyncio.new_event_loop()) as loop, closing(EventHub(pool)) as hub:
        old = hub.register("px", loop, KEY_A)
        assert old
        pool.reload(replace(initial, clients=()))
        assert received == [False]
        assert hub.stream_count() == 1
        assert old._queue is None


def test_hub_close_cannot_overtake_subscribe(
    pool: PoolEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = EventHub(pool)
    hub.close()
    entered, resume = threading.Event(), threading.Event()
    original = pool.subscribe

    def subscribe(callback) -> None:
        entered.set()
        assert resume.wait(20)
        original(callback)

    monkeypatch.setattr(pool, "subscribe", subscribe)
    with ThreadPoolExecutor(2) as workers:
        opening = workers.submit(hub.open)
        assert entered.wait(20)
        stopping = workers.submit(hub.close)
        resume.set()
        opening.result(20)
        stopping.result(20)
    assert not pool.subscribers and not pool.config_listeners


def test_replacement_key_cannot_receive_previous_lease_switch(pool: PoolEngine) -> None:
    _proxy(pool, "previous")
    original = pool.config
    replacement = replace(original.clients[0], key=KEY_B)
    with closing(asyncio.new_event_loop()) as loop, closing(EventHub(pool)) as hub:
        current = []

        def connect(_old: Config, _new: Config) -> None:
            current.append(hub.register("px", loop, KEY_B))

        pool.subscribe_config(connect)
        pool.reload(replace(original, clients=(replacement,)))
        assert current[0] and not current[0]._queue
        _proxy(pool, "current")
        pool.revoke_client("px")
        assert current[0]._queue and b"current" in current[0]._queue[0]
