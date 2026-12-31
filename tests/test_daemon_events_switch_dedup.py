"""Forced switches are announced and logged once until they recur."""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from test_daemon_events import _read_events
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, RecordingWaker, _install_fakes

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon.events import EVENT_LOG_FILE
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_switches import wake_tunnels
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
    PoolOptions,
    SyncItem,
)
from cliproxycli.model import AcquireRequest, ForcedSwitch


def _forced_switches(state_dir: Path, lease_id: str) -> list[dict[str, Any]]:
    return [
        row
        for row in _read_events(state_dir)
        if row["event"] == "forced_switch" and row["lease_id"] == lease_id
    ]


def _config(
    state_dir: Path,
    *,
    provider: str = "claude",
    disabled: bool = False,
    switch_grace_s: float = 0.0,
) -> Config:
    return parse_config(
        {
            "state_dir": str(state_dir),
            "switch_grace_s": switch_grace_s,
            "clients": [{"name": "runner-a", "key": KEY_A, "role": "runner"}],
            "accounts": [{"id": "cl-1", "provider": provider, "disabled": disabled}],
        }
    )


@contextlib.contextmanager
def _make_engine(
    state_dir: Path,
    clock: FakeClock,
    *,
    provider: str = "claude",
    switch_grace_s: float = 0.0,
) -> Generator[PoolEngine]:
    cfg = _config(state_dir, provider=provider, switch_grace_s=switch_grace_s)
    engine = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    try:
        _install_fakes(engine, clock)
        engine.tick()
        yield engine
    finally:
        engine.close()


def test_forced_switch_is_logged_once_after_failed_writes(tmp_path: Path) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(state_dir, clock) as engine:
        out = engine.acquire(
            "runner-a",
            "l-retry",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        assert out.ok and out.lease is not None
        path = state_dir / EVENT_LOG_FILE
        path.rename(state_dir / "saved")
        path.mkdir()
        engine.report(
            "runner-a",
            "l-retry",
            out.lease.lease_epoch,
            LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 100.0),
        )
        engine.tick()
        path.rmdir()
        engine.tick()
        engine.tick()
        assert len(_forced_switches(state_dir, "l-retry")) == 1


def test_subscribers_hear_a_switch_before_the_log_is_written(tmp_path: Path) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(state_dir, clock, switch_grace_s=60.0) as engine:
        engine.acquire(
            "runner-a",
            "l-order",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        logged: list[int] = []
        engine.subscribe(
            lambda _: logged.append(len(_forced_switches(state_dir, "l-order")))
        )
        engine.reload(_config(state_dir, disabled=True, switch_grace_s=60.0))
        assert engine.revoke_lease("runner-a", "l-order") == (1, 0)
        assert logged == [0, 1]
        assert len(_forced_switches(state_dir, "l-order")) == 2


def test_revoked_proxy_lease_keeps_dedup(tmp_path: Path) -> None:
    """A revoked proxy lease is announced and logged once."""
    clock, state_dir = FakeClock(), tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "switch_grace_s": 0.0,
            "clients": [
                {"name": "runner-a", "key": KEY_A, "role": "runner"},
                {
                    "name": "prox",
                    "key": "proxy-client-key-0123456789abcdef",
                    "role": "runner",
                },
            ],
            "accounts": [
                {
                    "id": "cl-1",
                    "provider": "claude",
                    "allowed_cwd_prefixes": ["/allowed"],
                }
            ],
        }
    )
    with contextlib.closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        engine.tick()
        events: list[PoolEvent] = []
        engine.subscribe(events.append)

        out_p = engine.acquire(
            "prox",
            "l-proxy",
            AcquireRequest("claude", "long", "prox", cwd="/allowed/work"),
            client_key="proxy-client-key-0123456789abcdef",
        )
        assert out_p.ok and out_p.lease is not None and out_p.lease_token is not None

        def hit_limit() -> None:
            assert out_p.lease is not None
            reset_at = clock() + 10.0
            report = LeaseReport(error_kind="rate_limit", rate_limit_reset_at=reset_at)
            engine.report("prox", "l-proxy", out_p.lease.lease_epoch, report)
            engine.tick()

        hit_limit()
        assert len(_forced_switches(state_dir, "l-proxy")) == 1
        clock.advance(15.0)
        engine.tick()
        assert engine.sync("prox", [SyncItem(out_p.lease_token)])[0].status == "stale"
        hit_limit()
        assert len(_forced_switches(state_dir, "l-proxy")) == 1
        assert sum(isinstance(e, ForcedSwitch) for e in events) == 1


def test_select_after_storage_recovery_drains_prior_forced_switch_first(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(state_dir, clock) as engine:
        out = engine.acquire(
            "runner-a",
            "l-first",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        assert out.ok and out.lease is not None

        path = state_dir / EVENT_LOG_FILE
        path.unlink()
        path.mkdir()
        engine.report(
            "runner-a",
            "l-first",
            out.lease.lease_epoch,
            LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 100.0),
        )
        assert len(engine.lease_core.pending_logs) == 1

        path.rmdir()
        engine.acquire(
            "runner-a",
            "l-after",
            AcquireRequest("claude", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert engine.lease_core.pending_logs == {}
        engine.tick()

        rows = _read_events(state_dir)
        assert [(row["event"], row["lease_id"]) for row in rows] == [
            ("forced_switch", "l-first"),
            ("select", "l-after"),
        ]


def test_acquire_between_switch_record_and_dispatch_preserves_order(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(state_dir, clock) as engine:
        out = engine.acquire(
            "runner-a",
            "l-rev",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        assert out.ok
        observed_mid: list[tuple[int, int]] = []

        def on_first(ev: PoolEvent) -> None:
            if isinstance(ev, ForcedSwitch) and ev.lease_id == "l-rev":
                engine.acquire(
                    "runner-a",
                    "l-during",
                    AcquireRequest("claude", "call", "runner-a"),
                    client_key=KEY_A,
                )
                observed_mid.append(
                    (len(engine.lease_core.pending_logs), len(_read_events(state_dir)))
                )

        def on_second(ev: PoolEvent) -> None:
            if isinstance(ev, ForcedSwitch) and ev.lease_id == "l-rev":
                observed_mid.append(
                    (len(engine.lease_core.pending_logs), len(_read_events(state_dir)))
                )

        engine.subscribe(on_first)
        engine.subscribe(on_second)
        assert engine.revoke_lease("runner-a", "l-rev") == (1, 0)
        assert observed_mid == [(1, 1), (1, 1)]
        assert engine.lease_core.pending_logs == {}

        rows = _read_events(state_dir)
        assert [(row["event"], row["lease_id"]) for row in rows[-2:]] == [
            ("forced_switch", "l-rev"),
            ("select", "l-during"),
        ]


def test_acquire_waits_for_tunnel_wake_before_flushing_forced_switch(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    proxy_key = "proxy-client-key-0123456789abcdef"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "switch_grace_s": 0.0,
            "clients": [
                {
                    "name": "prox",
                    "key": proxy_key,
                    "role": "runner",
                }
            ],
            "accounts": [{"id": "cl-1", "provider": "claude"}],
        }
    )
    with contextlib.closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as engine:
        _install_fakes(engine, clock)
        engine.tick()
        should_fail = True

        class _FlakyWaker:
            def wake_lease(
                self, client_name: str, lease_id: str, lease_epoch: int
            ) -> int:
                if should_fail:
                    raise RuntimeError("wake failed")
                return 1

        engine.set_tunnel_waker(_FlakyWaker())
        assert engine.acquire(
            "prox",
            "l-w1",
            AcquireRequest("claude", "long", "prox"),
            client_key=proxy_key,
        ).ok

        with pytest.raises(RuntimeError, match="wake failed"):
            engine.revoke_lease("prox", "l-w1")
        assert len(engine.lease_core.pending_logs) == 1

        assert not engine.acquire(
            "prox",
            "l-denied",
            AcquireRequest(
                "claude", "call", "prox", exclude_account_ids=frozenset({"cl-1"})
            ),
            client_key=proxy_key,
        ).ok
        assert len(engine.lease_core.pending_logs) == 1
        assert _forced_switches(state_dir, "l-w1") == []

        should_fail = False
        assert wake_tunnels(engine) == 1
        assert engine.acquire(
            "prox",
            "l-after",
            AcquireRequest("claude", "call", "prox"),
            client_key=proxy_key,
        ).ok
        assert engine.lease_core.pending_logs == {}

        rows = _read_events(state_dir)
        assert [(row["event"], row["lease_id"]) for row in rows[-3:]] == [
            ("forced_switch", "l-w1"),
            ("select", "l-denied"),
            ("select", "l-after"),
        ]


def test_revoke_matching_preserves_closed_count_with_nested_and_other_engine(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    proxy_key = "proxy-client-key-0123456789abcdef"

    def make_proxy_engine(name: str) -> PoolEngine:
        cfg = parse_config(
            {
                "state_dir": str(tmp_path / name),
                "switch_grace_s": 0.0,
                "clients": [
                    {
                        "name": "prox",
                        "key": proxy_key,
                        "role": "runner",
                    }
                ],
                "accounts": [{"id": "cl-1", "provider": "claude"}],
            }
        )
        eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
        _install_fakes(eng, clock)
        eng.tick()
        return eng

    with (
        contextlib.closing(make_proxy_engine("s1")) as engine,
        contextlib.closing(make_proxy_engine("s2")) as other,
    ):
        waker = RecordingWaker(engine)

        class _CrossEngineWaker:
            def wake_lease(
                self, client_name: str, lease_id: str, lease_epoch: int
            ) -> int:
                other.tick()
                return waker.wake_lease(client_name, lease_id, lease_epoch)

        engine.set_tunnel_waker(_CrossEngineWaker())
        assert engine.acquire(
            "prox",
            "l-one",
            AcquireRequest("claude", "long", "prox"),
            client_key=proxy_key,
        ).ok
        assert engine.acquire(
            "prox",
            "l-two",
            AcquireRequest("claude", "long", "prox"),
            client_key=proxy_key,
        ).ok

        nested: list[tuple[int, int]] = []

        def on_event(ev: PoolEvent) -> None:
            if isinstance(ev, ForcedSwitch) and ev.lease_id == "l-one":
                nested.append(engine.revoke_lease("prox", "l-two"))

        engine.subscribe(on_event)
        assert engine.revoke_lease("prox", "l-one") == (1, 1)
        assert nested == [(1, 1)]
        assert len(waker.closed) == 2
