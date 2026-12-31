"""Tests for rate limiting, concurrency/revocation registry, and passive cooldowns."""

from __future__ import annotations

import threading

import pytest

from cliproxycli.proxy.limits import (
    ActiveConnection,
    ConnectionRegistry,
    SlidingWindowRateLimiter,
    UpstreamObservation,
    cooldown_end,
    parse_retry_after,
    should_trigger_cooldown,
)


def test_sliding_window_rate_limiter() -> None:
    now = [100.0]
    limiter = SlidingWindowRateLimiter(clock=lambda: now[0])

    assert limiter.allow("c1", None) == (True, 0.0)
    assert limiter.allow("c1", 2) == (True, 0.0)
    now[0] = 110.0
    assert limiter.allow("c1", 2) == (True, 0.0)
    ok, wait = limiter.allow("c1", 2)
    assert not ok
    assert wait == pytest.approx(50.0)
    assert limiter.allow("c2", 1) == (True, 0.0)

    now[0] = 160.5
    assert limiter.allow("c1", 2) == (True, 0.0)
    assert limiter.allow("empty", 0) == (False, 60.0)
    assert limiter.allow("empty", -1) == (False, 60.0)
    assert limiter.allow("c1", 0) == (False, 60.0)


def test_sliding_window_rate_limiter_samples_clock_under_lock() -> None:
    t1_in_clock = threading.Event()
    t2_started = threading.Event()
    proceed_t1 = threading.Event()
    clock_held_lock: list[bool] = []
    now = [100.0]

    def _clock() -> float:
        clock_held_lock.append(limiter._lock.locked())
        if threading.current_thread().name == "req-a":
            t1_in_clock.set()
            proceed_t1.wait(timeout=0.5)
            return 100.0
        return now[0]

    limiter = SlidingWindowRateLimiter(clock=_clock)
    results: dict[str, tuple[bool, float]] = {}

    def _run(label: str) -> None:
        if label == "b":
            t2_started.set()
        results[label] = limiter.allow("c1", 2)

    thread_a = threading.Thread(target=_run, args=("a",), name="req-a")
    thread_b = threading.Thread(target=_run, args=("b",), name="req-b")
    thread_a.start()
    assert t1_in_clock.wait(timeout=2.0)
    now[0] = 105.0
    thread_b.start()
    assert t2_started.wait(timeout=2.0)
    thread_b.join(timeout=0.1)
    proceed_t1.set()
    thread_a.join(timeout=2.0)
    thread_b.join(timeout=2.0)
    assert clock_held_lock == [True, True]
    assert results == {"a": (True, 0.0), "b": (True, 0.0)}

    now[0] = 162.0
    assert limiter.allow("c1", 2) == (True, 0.0)


def test_passive_upstream_cooldown_and_retry_after() -> None:
    assert should_trigger_cooldown(403)
    assert should_trigger_cooldown(429)
    assert should_trigger_cooldown(503)
    assert not should_trigger_cooldown(200)
    assert not should_trigger_cooldown(401)
    assert not should_trigger_cooldown(404)

    assert parse_retry_after(((b"Retry-After", b"120"),), now=1000.0) == 120.0
    assert parse_retry_after(((b"Retry-After", b"0000000000000"),), now=1000.0) is None
    assert parse_retry_after(((b"Retry-After", b"0000000000005"),), now=1000.0) == 5.0
    assert (
        parse_retry_after(((b"Retry-After", b"00000000000000120"),), now=1000.0)
        == 120.0
    )
    assert parse_retry_after(((b"Retry-After", b"9" * 20),), now=1000.0) == 86400.0
    assert parse_retry_after(((b"Retry-After", b"invalid"),), now=1000.0) is None

    obs_200 = UpstreamObservation(
        "a1", "claude", "c1", "l1", 200, None, "api.anthropic.com", 1000.0, ""
    )
    assert cooldown_end(obs_200, 60.0) is None

    obs_429 = UpstreamObservation(
        "a1", "claude", "c1", "l1", 429, 90.0, "api.anthropic.com", 1000.0, ""
    )
    assert cooldown_end(obs_429, 60.0) == pytest.approx(1090.0)
    assert cooldown_end(obs_429, 120.0) == pytest.approx(1120.0)


def test_connection_registry_limits_and_wakes() -> None:
    reg = ConnectionRegistry()
    woken: list[str] = []
    closed: list[str] = []

    def _mk(
        tag: str,
        *,
        client: str = "c1",
        lease: str = "l1",
    ) -> ActiveConnection:
        return ActiveConnection(
            client_name=client,
            lease_id=lease,
            lease_epoch=1,
            account_id="a1",
            host="api.anthropic.com",
            close_fn=lambda: closed.append(tag),
            wake_fn=lambda: woken.append(tag),
        )

    c1 = _mk("c1")
    c2 = _mk("c2", lease="l2")
    c3 = _mk("c3", client="c2", lease="l3")

    assert reg.try_acquire(c1, client_limit=1, account_limit=2) is None
    assert (
        reg.try_acquire(c2, client_limit=1, account_limit=2)
        == "client_concurrency_limited"
    )
    assert (
        reg.try_acquire(c3, client_limit=2, account_limit=1)
        == "account_concurrency_limited"
    )
    assert reg.try_acquire(c3, client_limit=2, account_limit=2) is None
    assert reg.active_counts() == ({"c1": 1, "c2": 1}, {"a1": 2})

    assert reg.wake_lease("c1", "l1", 99) == 0
    assert reg.wake_lease("c1", "l1", 1) == 1
    assert (woken, closed) == (["c1"], [])
    c1.close()
    c1.close()
    c1.wake()
    assert woken == ["c1"]
    assert closed == ["c1"]
    reg.release(c1)

    reg.close_all()
    assert closed == ["c1", "c3"]
    reg.release(c3)
    assert reg.total_active() == 0


def test_connection_registry_rejects_duplicate_and_tracks_reservations() -> None:
    reg = ConnectionRegistry()
    c1 = ActiveConnection(
        client_name="c1",
        lease_id="l1",
        lease_epoch=1,
        account_id="a1",
        host="api.anthropic.com",
        close_fn=lambda: None,
        wake_fn=lambda: None,
    )
    c2 = ActiveConnection(
        client_name="c2",
        lease_id="l2",
        lease_epoch=1,
        account_id="a2",
        host="api.anthropic.com",
        close_fn=lambda: None,
        wake_fn=lambda: None,
    )

    assert reg.try_acquire(c1, client_limit=5, account_limit=5) is None
    with pytest.raises(ValueError, match="already registered"):
        reg.try_acquire(c1, client_limit=5, account_limit=5)
    assert reg.active_counts() == ({"c1": 1}, {"a1": 1})
    assert reg.total_active() == 1
    reg.release(c1)
    assert reg.active_counts() == ({}, {})
    assert reg.total_active() == 0

    with reg.reserve_client("c1", client_limit=2) as reserved:
        assert reserved is True
        assert reg.active_counts() == ({"c1": 1}, {})
        assert reg.total_active() == 1
        assert reg.try_acquire(c2, client_limit=2, account_limit=2) is None
        assert reg.active_counts() == ({"c1": 1, "c2": 1}, {"a2": 1})
        assert reg.total_active() == 2
        assert sum(reg.active_counts()[0].values()) == reg.total_active()
        reg.release(c2)

    assert reg.active_counts() == ({}, {})
    assert reg.total_active() == 0


def test_connection_registry_lease_index_multi_tunnel_and_reentrant_wake() -> None:
    reg = ConnectionRegistry()
    woken: list[str] = []
    lock_states: list[bool] = []

    def _mk(
        tag: str,
        *,
        client: str = "c1",
        lease: str = "l1",
        epoch: int = 1,
        release_on_wake: bool = False,
    ) -> ActiveConnection:
        conn_ref: list[ActiveConnection] = []

        def _wake() -> None:
            lock_states.append(reg._lock.locked())
            woken.append(tag)
            if release_on_wake and conn_ref:
                reg.release(conn_ref[0])

        conn = ActiveConnection(
            client_name=client,
            lease_id=lease,
            lease_epoch=epoch,
            account_id="a1",
            host="api.anthropic.com",
            close_fn=lambda: None,
            wake_fn=_wake,
        )
        conn_ref.append(conn)
        return conn

    a = _mk("a")
    b = _mk("b", release_on_wake=True)
    other_epoch = _mk("other_epoch", epoch=2)
    other_lease = _mk("other_lease", lease="l2")
    other_client = _mk("other_client", client="c2")
    denied = _mk("denied", client="c3", lease="l3")

    for conn in (a, b, other_epoch, other_lease, other_client):
        assert reg.try_acquire(conn, client_limit=10, account_limit=10) is None
    assert (
        reg.try_acquire(denied, client_limit=0, account_limit=10)
        == "client_concurrency_limited"
    )
    assert reg.wake_lease("c3", "l3", 1) == 0

    assert reg.wake_lease("c1", "l1", 1) == 2
    assert set(woken) == {"a", "b"}
    assert lock_states == [False, False]
    assert reg.total_active() == 4

    woken.clear()
    lock_states.clear()
    assert reg.wake_lease("c1", "l1", 1) == 1
    assert woken == ["a"]
    assert lock_states == [False]

    reg.release(a)
    reg.release(a)
    assert ("c1", "l1", 1) not in reg._by_lease
    assert reg.wake_lease("c1", "l1", 1) == 0

    woken.clear()
    lock_states.clear()
    assert reg.wake_all() == 3
    assert set(woken) == {"other_epoch", "other_lease", "other_client"}
    assert lock_states == [False, False, False]

    for conn in (other_epoch, other_lease, other_client):
        reg.release(conn)
    assert reg._by_lease == {}
    assert reg.total_active() == 0
