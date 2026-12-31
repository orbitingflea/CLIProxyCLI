"""What the pool knows about an account while answers and events overlap."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from test_daemon_pool import FakeAdapter, FakeClock, _install_fakes
from test_pool_refresh import pool
from test_refresh_account_issues import _pool_cfg

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, loop
from cliproxycli.daemon import reset_credits as rc
from cliproxycli.daemon.account_state import (
    PROGRAM,
    AccountStates,
    Look,
    Reach,
)
from cliproxycli.daemon.types import LeaseReport
from cliproxycli.model import (
    AccountHealth,
    AcquireRequest,
    Lease,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.programs import ProgramError
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.limits import UpstreamObservation

__all__ = ["pool"]

type Pool = tuple[PoolEngine, FakeAdapter]


def _states(clock: FakeClock) -> AccountStates:
    return AccountStates(clock, lambda: 1000.0)


def _snapshot(engine: PoolEngine) -> UsageSnapshot:
    return engine.snapshot().snapshots["cx"]


def _used(engine: PoolEngine) -> float:
    window = _snapshot(engine).windows.five_hour
    assert window is not None
    return window.used_fraction


def _lease(engine: PoolEngine) -> Lease:
    lease = engine.acquire("px", "live", AcquireRequest("codex", "long", "px")).lease
    assert lease is not None
    return lease


def _read_after_use(
    pool: Pool,
    monkeypatch: pytest.MonkeyPatch,
    during: Callable[[], object],
    owner: Callable[[], str | None],
) -> bool:
    engine, adapter = pool
    monkeypatch.setattr(rc, "CodexAdapter", FakeAdapter)
    monkeypatch.setattr(FakeAdapter, "credit_owner", lambda _: owner(), raising=False)
    read_usage = adapter.read_usage

    def slow(*, force: bool = False) -> UsageSnapshot:
        snap = read_usage(force=force)
        monkeypatch.setattr(adapter, "read_usage", read_usage)
        during()
        return snap

    with engine.lock:
        read = engine.account_read_locked("cx")
    monkeypatch.setattr(adapter, "read_usage", slow)
    return rc._refresh_after_use(engine, read, "A")


def test_usage_reported_during_a_slow_read_stays(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    engine.tick()
    lease = _lease(engine)

    def report() -> None:
        adapter.clock.advance(1)
        full = WindowUsage(1.0, adapter.clock() + 3600)
        engine.report("px", "live", lease.lease_epoch, LeaseReport(five_hour=full))

    assert _read_after_use(pool, monkeypatch, report, lambda: "A")
    assert _used(engine) == 1.0


@pytest.mark.parametrize("new_owner", ["B", None])
def test_usage_of_a_replaced_login_is_dropped(
    pool: Pool, monkeypatch: pytest.MonkeyPatch, new_owner: str | None
) -> None:
    engine, adapter = pool
    adapter.used_5h = 0.2
    engine.tick()
    adapter.used_5h = 0.9
    adapter.clock.advance(1)
    owner: list[str | None] = ["A"]

    def log_in_again() -> None:
        owner[0] = new_owner

    assert not _read_after_use(pool, monkeypatch, log_in_again, lambda: owner[0])
    assert _used(engine) == 0.2


def _fail(*_: object, **__: object) -> UsageSnapshot:
    raise RuntimeError("no answer")


def test_a_late_answer_leaves_the_wait_after_a_newer_failed_poll(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    ttl = engine.config.usage_ttl_s
    engine.tick()

    def fail_twice() -> None:
        with monkeypatch.context() as patch:
            patch.setattr(adapter, "read_usage", _fail)
            for _ in range(2):
                adapter.clock.advance(ttl)
                engine.tick()

    assert _read_after_use(pool, monkeypatch, fail_twice, lambda: "A")
    calls = adapter.usage_calls
    for polls in (0, 1):
        adapter.clock.advance(ttl)
        engine.tick()
        assert adapter.usage_calls == calls + polls


def test_a_late_answer_leaves_the_wait_after_a_newer_failed_login(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    engine.tick()
    _lease(engine)

    def fail_login() -> None:
        adapter.fail_issue = True
        adapter.clock.advance(3400)
        engine.tick()

    assert _read_after_use(pool, monkeypatch, fail_login, lambda: "A")
    calls = adapter.issue_calls
    for seconds, tries in ((29, 0), (1, 1)):
        adapter.clock.advance(seconds)
        engine.tick()
        assert adapter.issue_calls == calls + tries


def test_refresh_recovers_while_a_poll_overlaps(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    engine.tick()
    lease = _lease(engine)
    failed = LeaseReport(error_kind="needs_login")
    engine.report("px", "live", lease.lease_epoch, failed)
    assert _snapshot(engine).health == "needs_login"
    issue = adapter.issue_credential

    def poll_first(ctx: LeaseContext | None = None) -> IssuedCredential:
        monkeypatch.setattr(adapter, "issue_credential", issue)
        adapter.clock.advance(100_000)
        engine.tick()
        return issue(ctx)

    monkeypatch.setattr(adapter, "issue_credential", poll_first)
    assert engine.refresh_account("cx").health == "healthy"


def test_a_verified_login_ends_the_cooldown_without_a_reading(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    engine.tick()
    before = _snapshot(engine)
    with engine.lock:
        engine.snapshots.cool_down(
            "cx", engine.snapshots.ticket(), adapter.clock() + 60
        )

    def unread(*, force: bool = False) -> UsageSnapshot:
        del force
        return UsageSnapshot("cx", "codex", "unknown")

    monkeypatch.setattr(adapter, "read_usage", unread)
    assert engine.refresh_account("cx") == before
    assert engine.snapshots.cooldown_until("cx") is None


def test_a_refresh_keeps_a_limit_it_did_not_check(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    lease = _lease(engine)
    now = engine.now()
    spent = LeaseReport(
        "quota_exhausted",
        rate_limit_reset_at=now + 1800,
        seven_day=WindowUsage(1.0, now + 1800),
    )
    engine.report("px", "live", lease.lease_epoch, spent)
    window = QuotaWindows(five_hour=WindowUsage(0.2, now + 1800))
    monkeypatch.setattr(
        adapter,
        "read_usage",
        lambda force=False: UsageSnapshot("cx", "codex", "healthy", now, window),
    )
    refreshed = engine.refresh_account("cx")
    assert _used(engine) == 0.2
    assert refreshed.health == "rate_limited"
    assert refreshed.limited_until == now + 1800


def test_a_reading_begins_when_its_account_has_its_turn(
    pool: Pool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, old = pool
    clock = old.clock
    accounts = [
        {"id": aid, "provider": "codex", "home": str(tmp_path / aid)}
        for aid in ("one", "two")
    ]
    engine.reload(parse_config(_pool_cfg(tmp_path, accounts=accounts, probe_s=0)))
    first, second = _install_fakes(engine, clock).values()
    second.used_5h = 1.0
    read_usage = first.read_usage

    def report_second(*, force: bool = False) -> UsageSnapshot:
        clock.advance(1)
        window = QuotaWindows(five_hour=WindowUsage(0.5, clock() + 60))
        with engine.lock:
            engine.snapshots.learn(
                UsageSnapshot("two", "codex", "healthy", clock(), window),
                engine.snapshots.ticket(),
            )
        clock.advance(1)
        return read_usage(force=force)

    monkeypatch.setattr(first, "read_usage", report_second)
    monkeypatch.setattr(loop, "_POLLS_AT_ONCE", 1)
    engine.tick()
    window = engine.snapshot().snapshots["two"].windows.five_hour
    assert window is not None
    assert window.used_fraction == 1.0


def test_failure_during_a_refresh_stays(
    pool: Pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    engine.tick()
    lease = _lease(engine)
    issue = adapter.issue_credential

    def fail_during(ctx: LeaseContext | None = None) -> IssuedCredential:
        failed = LeaseReport(error_kind="needs_login")
        engine.report("px", "live", lease.lease_epoch, failed)
        return issue(ctx)

    monkeypatch.setattr(adapter, "issue_credential", fail_during)
    with pytest.raises(RuntimeError):
        engine.refresh_account("cx")
    assert _snapshot(engine).health == "needs_login"


type _News = tuple[UsageSnapshot, str, Look | None]

_HEALTHS: tuple[AccountHealth, ...] = (
    "healthy",
    "rate_limited",
    "needs_login",
    "error",
)
_REACHES: tuple[Reach, ...] = ("windows", "quota", "login", "account")


def _news(rng: random.Random, ticket: str, at: float) -> _News:
    health = rng.choice(_HEALTHS)
    window = WindowUsage(rng.random(), at + 3600)
    snap = UsageSnapshot(
        "a",
        "agy",
        health,
        at,
        windows=QuotaWindows(five_hour=rng.choice((None, window))),
        limited_until=at + 60 if health == "rate_limited" else None,
        family_limited_until=rng.choice(({}, {"gemini": at + 90})),
        error_detail=f"asked with {ticket}",
        persistent_error=health == "error" and rng.random() < 0.5,
    )
    look = Look(rng.choice(_REACHES)) if health == "healthy" else None
    return snap, ticket, look


@pytest.mark.parametrize("seed", range(25))
def test_arrival_order_does_not_matter(seed: int) -> None:
    rng = random.Random(seed)
    clock = FakeClock()
    first, second = _states(clock), _states(clock)
    for states in (first, second):
        states["a"] = UsageSnapshot("a", "agy", "unknown")
    news = []
    for _ in range(8):
        clock.advance(rng.choice((0.0, 1.0)))
        ticket = first.ticket()
        assert second.ticket() == ticket
        news.append(_news(rng, ticket, clock()))
    shuffled = rng.sample(news, len(news))
    for states, told in ((first, news), (second, shuffled)):
        for snap, ticket, look in told:
            states.learn(snap, ticket, look)
    assert first["a"] == second["a"]


def test_a_new_login_forgets_the_old_one() -> None:
    clock = FakeClock()
    states = _states(clock)
    blank = UsageSnapshot("a", "codex", "unknown")
    states["a"] = blank
    asked = states.ticket()
    states.learn(UsageSnapshot("a", "codex", "needs_login", clock()), states.ticket())
    states.cool_down("a", states.ticket(), clock() + 60)
    states["a"] = blank
    states.learn(UsageSnapshot("a", "codex", "healthy", clock()), asked)
    states.learn(UsageSnapshot("a", "codex", "healthy", clock() - 5), asked)
    assert states["a"] == blank
    assert states.cooldown_until("a") is None


def test_a_new_login_can_have_an_older_reading() -> None:
    clock = FakeClock()
    states = _states(clock)
    states["a"] = UsageSnapshot("a", "claude", "unknown")
    window = QuotaWindows(five_hour=WindowUsage(0.4, clock() + 60))
    cached = UsageSnapshot("a", "claude", "healthy", clock() - 300, window)
    states.learn(cached, states.ticket(), Look("windows"))
    assert states["a"] == cached


def test_the_same_reading_again_is_not_newer() -> None:
    clock = FakeClock()
    states = _states(clock)
    states["a"] = UsageSnapshot("a", "claude", "unknown")
    asked = states.ticket()
    clock.advance(1)
    window = QuotaWindows(five_hour=WindowUsage(1.0, clock() + 60))
    reported = UsageSnapshot(
        "a", "claude", "rate_limited", clock(), window, limited_until=clock() + 60
    )
    states.learn(reported, states.ticket())
    clock.advance(1)
    window = QuotaWindows(five_hour=WindowUsage(0.4, clock() + 60))
    reading = UsageSnapshot("a", "claude", "healthy", clock(), window)
    states.learn(reading, asked, Look("quota"))
    before = states["a"]
    clock.advance(1)
    states.learn(reading, states.ticket(), Look("quota"))
    assert states["a"] == before
    assert before.limited_until == reported.limited_until


def test_an_old_window_does_not_come_back() -> None:
    clock = FakeClock()
    states = _states(clock)
    states["a"] = UsageSnapshot("a", "codex", "unknown")
    use = WindowUsage(0.4, clock() + 9000)
    both = QuotaWindows(use, use)
    states.learn(UsageSnapshot("a", "codex", "healthy", clock(), both), states.ticket())
    clock.advance(1001)
    assert states["a"].health == "unknown"
    one = QuotaWindows(five_hour=use)
    states.learn(UsageSnapshot("a", "codex", "healthy", clock(), one), states.ticket())
    assert states["a"].windows == one


def test_a_reading_that_comes_again_after_a_probe_is_not_newer() -> None:
    clock = FakeClock()
    states = _states(clock)
    states["a"] = UsageSnapshot("a", "claude", "unknown")
    asked = states.ticket()
    clock.advance(1)
    end = clock() + 60
    full = QuotaWindows(five_hour=WindowUsage(1.0, end))
    spent = UsageSnapshot("a", "claude", "healthy", clock(), full, limited_until=end)
    states.learn(spent, states.ticket())
    clock.advance(1)
    window = QuotaWindows(five_hour=WindowUsage(0.4, end))
    reading = UsageSnapshot("a", "claude", "healthy", clock(), window)
    states.learn(reading, asked, Look("windows"))
    clock.advance(1)
    probed = UsageSnapshot("a", "claude", "healthy", clock())
    states.learn(probed, states.ticket())
    before = states["a"]
    clock.advance(1)
    states.learn(reading, states.ticket(), Look("windows"))
    assert states["a"] == before
    assert before.windows == full


def test_a_failure_from_before_a_verified_login_does_not_count(pool: Pool) -> None:
    engine, adapter = pool
    engine.tick()
    ticket = engine.snapshots.ticket()
    adapter.clock.advance(1)
    engine.refresh_account("cx")
    adapter.clock.advance(1)
    late = UpstreamObservation(
        account_id="cx",
        provider="codex",
        client_name="px",
        lease_id="live",
        status_code=429,
        retry_after_s=120.0,
        host="chatgpt.com",
        observed_at=adapter.clock(),
        ticket=ticket,
    )
    assert engine.observe_upstream_status(late) is None
    now = replace(late, ticket=engine.snapshots.ticket())
    assert engine.observe_upstream_status(now) == adapter.clock() + 120


def test_a_ticket_that_can_not_have_been_given_out_is_refused() -> None:
    states, ahead = _states(FakeClock()), _states(FakeClock())
    states["a"] = blank = UsageSnapshot("a", "codex", "unknown")
    ahead.ticket()
    ahead.ticket()
    for ticket in ("", "x", "1", ahead.ticket()):
        with pytest.raises(ProgramError):
            states.cool_down("a", ticket, 9e9)
    assert states["a"] == blank


def test_a_program_that_ends_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROGRAM.env, "/bin/true")
    states = _states(FakeClock())
    with pytest.raises(ProgramError):
        states.ticket()
    with pytest.raises(ProgramError):
        for _ in range(500):
            states.check()
            time.sleep(0.01)


def test_a_missing_program_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROGRAM.env, "/nonexistent/program")
    with pytest.raises(ProgramError):
        _states(FakeClock())
