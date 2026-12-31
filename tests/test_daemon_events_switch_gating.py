"""Regression tests for EventLogger pending caps, callback keys, and switch gating."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from test_daemon_events import _read_events
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.events import EVENT_LOG_FILE, EventLogger
from cliproxycli.daemon.lease_core import LeaseCore
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolEvent, PoolOptions
from cliproxycli.model import AcquireRequest, ForcedSwitch
from cliproxycli.programs import Resident


@dataclass
class _EqualConfirmer:
    seen: list[int] = field(default_factory=list)

    def __call__(self, up_to: int) -> None:
        self.seen.append(up_to)

    def ack(self, up_to: int) -> None:
        self.seen.append(up_to)


def _read_rows(state_dir: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (state_dir / EVENT_LOG_FILE).read_text().splitlines()
    ]


def test_flush_enforces_max_pending_while_unready_row_blocks_front(
    tmp_path: Path,
) -> None:
    logger = EventLogger(tmp_path, max_pending=2)
    confirmed: list[int] = []

    logger.queue_confirmed(
        {"event": "forced_switch", "id": 1}, 1, confirmed.append, ready=False
    )
    for idx in range(5):
        logger.write({"event": "select", "id": idx})
    assert not (tmp_path / EVENT_LOG_FILE).exists()
    assert confirmed == []

    logger.mark_ready([1])
    assert logger.flush()
    assert confirmed == [1]
    assert [(row["event"], row["id"]) for row in _read_rows(tmp_path)] == [
        ("forced_switch", 1),
        ("select", 3),
        ("select", 4),
    ]


def test_flush_trims_blocked_tail_after_writing_ready_prefix(
    tmp_path: Path,
) -> None:
    logger = EventLogger(tmp_path, max_pending=2)
    confirmed: list[int] = []

    logger.queue({"event": "select", "id": 0})
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 1}, 1, confirmed.append, ready=False
    )
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 2}, 2, confirmed.append, ready=False
    )
    for idx in range(1, 5):
        logger.queue({"event": "select", "id": idx})

    assert logger.flush()
    assert confirmed == []
    assert [(row["event"], row["id"]) for row in _read_rows(tmp_path)] == [
        ("select", 0),
    ]

    logger.mark_ready([1, 2])
    assert logger.flush()
    assert confirmed == [2]
    assert [(row["event"], row["id"]) for row in _read_rows(tmp_path)] == [
        ("select", 0),
        ("forced_switch", 1),
        ("forced_switch", 2),
        ("select", 3),
        ("select", 4),
    ]


def test_confirm_written_distinguishes_equal_callbacks_and_coalesces_same_target(
    tmp_path: Path,
) -> None:
    logger = EventLogger(tmp_path)
    first = _EqualConfirmer()
    second = _EqualConfirmer()
    assert first == second and first is not second

    logger.queue_confirmed({"event": "forced_switch", "id": 1}, 1, first, ready=False)
    logger.queue_confirmed({"event": "forced_switch", "id": 5}, 5, second, ready=False)
    logger.mark_ready([1, 5])
    assert logger.flush()
    assert first.seen == [1]
    assert second.seen == [5]

    same = _EqualConfirmer()
    logger.queue_confirmed({"event": "forced_switch", "id": 2}, 2, same, ready=False)
    logger.queue_confirmed({"event": "forced_switch", "id": 4}, 4, same, ready=False)
    logger.mark_ready([2, 4])
    assert logger.flush()
    assert same.seen == [4]

    bound_a = _EqualConfirmer()
    bound_b = _EqualConfirmer()
    assert bound_a == bound_b and bound_a is not bound_b
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 6}, 6, bound_a.ack, ready=False
    )
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 7}, 7, bound_a.ack, ready=False
    )
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 9}, 9, bound_b.ack, ready=False
    )
    logger.mark_ready([6, 7, 9])
    assert logger.flush()
    assert bound_a.seen == [7]
    assert bound_b.seen == [9]

    list_a: list[int] = []
    list_b: list[int] = []
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 10}, 10, list_a.append, ready=False
    )
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 12}, 12, list_a.append, ready=False
    )
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 15}, 15, list_b.append, ready=False
    )
    logger.mark_ready([10, 12, 15])
    assert logger.flush()
    assert list_a == [12]
    assert list_b == [15]


def test_take_dispatched_logs_tracks_equal_switches_by_instance() -> None:
    class _UnusedProgram(Resident):
        def __init__(self) -> None:
            pass

        def ask(self, line: str) -> str:
            raise AssertionError(f"unexpected call: {line}")

    core = LeaseCore(_UnusedProgram(), lambda: 0.0)
    first = ForcedSwitch("runner-a", "l-eq", 1, "cl-1", "rate_limited")
    second = ForcedSwitch("runner-a", "l-eq", 1, "cl-1", "rate_limited")
    assert first == second and first is not second

    core.track_log(1, first)
    core.track_log(2, second)
    assert core.take_dispatched_logs([second]) == [2]
    assert core.take_dispatched_logs([first]) == [1]


def test_reentrant_switch_finishing_first_does_not_flush_earlier_switch_log(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    raw = {
        "state_dir": str(state_dir),
        "switch_grace_s": 60.0,
        "clients": [{"name": "runner-a", "key": KEY_A, "role": "runner"}],
        "accounts": [{"id": "cl-1", "provider": "claude"}],
    }
    engine = PoolEngine(
        parse_config(raw), options=PoolOptions(signing_key=SIGN_KEY, clock=clock)
    )
    _install_fakes(engine, clock)
    engine.tick()
    try:
        out = engine.acquire(
            "runner-a",
            "l-rec",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        assert out.ok and out.lease is not None

        def forced_count() -> int:
            return sum(
                1
                for row in _read_events(state_dir)
                if row["event"] == "forced_switch" and row["lease_id"] == "l-rec"
            )

        reentered = False
        mid_first: list[tuple[int, int]] = []
        mid_second_sub: list[int] = []

        def on_first(ev: PoolEvent) -> None:
            nonlocal reentered
            if not isinstance(ev, ForcedSwitch) or reentered:
                return
            reentered = True
            engine.revoke_lease("runner-a", "l-rec")
            mid_first.append((len(engine.lease_core.pending_logs), forced_count()))

        def on_second(ev: PoolEvent) -> None:
            if isinstance(ev, ForcedSwitch):
                mid_second_sub.append(forced_count())

        engine.subscribe(on_first)
        engine.subscribe(on_second)

        disabled = {
            **raw,
            "accounts": [{"id": "cl-1", "provider": "claude", "disabled": True}],
        }
        engine.reload(parse_config(disabled))

        assert mid_first == [(2, 0)]
        assert mid_second_sub == [0, 0]
        assert engine.lease_core.pending_logs == {}
        assert forced_count() == 2
    finally:
        engine.close()
