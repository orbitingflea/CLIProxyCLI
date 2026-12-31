import fcntl
import json
import os
import stat
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from cliproxycli.config import parse_config
from cliproxycli.daemon import events as events_mod
from cliproxycli.daemon.account_state import PROGRAM
from cliproxycli.daemon.events import EVENT_LOG_FILE, EventLogger
from cliproxycli.daemon.pool import PoolEngine


def _slots(state_dir: Path) -> dict[str, int]:
    """Map each log file's suffix to the `seq` of its only row."""
    slots = {}
    for path in state_dir.glob(f"{EVENT_LOG_FILE}*"):
        if path.is_file():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            row = json.loads(path.read_text())
            assert row == {"event": "select", "seq": row["seq"]}
            slots[path.name.removeprefix(EVENT_LOG_FILE)] = row["seq"]
    return slots


def test_multi_backup_rotation_shifts_and_caps_backups(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger = EventLogger(tmp_path, max_bytes=1, backup_count=3)
    for seq in range(5):
        logger.write({"event": "select", "seq": seq})
    assert _slots(tmp_path) == {"": 4, ".1": 3, ".2": 2, ".3": 1}

    (tmp_path / f"{EVENT_LOG_FILE}.3").unlink()
    (tmp_path / f"{EVENT_LOG_FILE}.3").symlink_to(tmp_path / "outside.log")
    logger.write({"event": "select", "seq": 5})
    assert caplog.records
    assert _slots(tmp_path) == {"": 4, ".1": 3, ".2": 2}


def test_persistent_rename_failure_does_not_shift_older_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger = EventLogger(tmp_path, max_bytes=1, backup_count=4)
    for seq in range(3):
        logger.write({"event": "select", "seq": seq})
    path = tmp_path / EVENT_LOG_FILE
    replace = os.replace

    def fail_first_slot(src: str, dst: str) -> None:
        if src == f"{path}.1":
            raise PermissionError("immutable backup")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_first_slot)
        for seq in (3, 4, 5):
            logger.write({"event": "select", "seq": seq})

    assert _slots(tmp_path) == {"": 2, ".1": 1, ".3": 0}


def test_failed_rows_are_written_in_order_by_the_next_flush(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocked = tmp_path / "state"
    blocked.write_text("not-a-dir")
    logger = EventLogger(blocked, max_pending=3)
    for idx in range(5):
        logger.write({"event": "select", "idx": idx})
    logger.queue({"event": "select", "idx": float("nan")})
    assert caplog.records
    blocked.unlink()
    logger.flush()
    logger.flush()
    rows = map(json.loads, (blocked / EVENT_LOG_FILE).read_text().splitlines())
    assert [row["idx"] for row in rows] == [2, 3, 4]


def test_short_write_preserves_previous_and_next_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger = EventLogger(tmp_path)
    path = tmp_path / EVENT_LOG_FILE
    logger.write({"event": "first"})
    size = path.stat().st_size
    switch = {"event": "forced_switch", "lease_epoch": 1}
    write = os.write

    def partial(fd: int, data: bytes) -> int:
        if path.stat().st_size > size:
            raise OSError("disk full")
        return write(fd, data[:5])

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", partial)
        logger.write(switch)
    assert path.stat().st_size == size
    logger.flush()
    assert list(map(json.loads, path.read_text().splitlines())) == [
        {"event": "first"},
        switch,
    ]


def test_failed_rotation_stops_append_and_allows_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger = EventLogger(tmp_path, max_bytes=1)
    path = tmp_path / EVENT_LOG_FILE
    backup = tmp_path / f"{EVENT_LOG_FILE}.1"
    logger.write({"event": "first"})
    backup.mkdir()
    switch = {"event": "forced_switch", "lease_epoch": 1}
    logger.write(switch)
    assert caplog.records
    assert json.loads(path.read_text()) == {"event": "first"}
    backup.rmdir()
    logger.flush()
    assert json.loads(backup.read_text()) == {"event": "first"}
    assert json.loads(path.read_text()) == switch


@pytest.mark.parametrize("lock", [fcntl.LOCK_SH, fcntl.LOCK_EX])
def test_external_lock_skips_batch_without_waiting_or_suppressing_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, lock: int
) -> None:
    logger = EventLogger(tmp_path, max_bytes=1)
    path = tmp_path / EVENT_LOG_FILE
    logger.write({"event": "first"})
    switch = {"event": "forced_switch", "lease_epoch": 1}
    with path.open() as reader:
        fcntl.flock(reader, lock)
        thread = threading.Thread(target=logger.write, args=(switch,))
        thread.start()
        thread.join(1)
        assert not thread.is_alive()
        assert caplog.records
        assert json.loads(path.read_text()) == {"event": "first"}
    logger.flush()
    assert json.loads(path.read_text()) == switch
    assert json.loads((tmp_path / f"{EVENT_LOG_FILE}.1").read_text()) == {
        "event": "first"
    }


def test_confirmed_and_select_records_preserve_order_and_eviction_on_recovery(
    tmp_path: Path,
) -> None:
    blocked = tmp_path / "state"
    blocked.write_text("not-a-dir")
    logger = EventLogger(blocked, max_pending=2)
    confirmed: list[int] = []

    logger.write({"event": "select", "id": 0})
    logger.queue_confirmed({"event": "forced_switch", "id": 1}, 1, confirmed.append)
    assert not logger.flush()
    logger.write({"event": "select", "id": 1})
    logger.write({"event": "select", "id": 2})
    logger.queue_confirmed({"event": "forced_switch", "id": 2}, 2, confirmed.append)
    assert not logger.flush()
    logger.write({"event": "select", "id": 3})
    assert confirmed == []

    blocked.unlink()
    logger.write({"event": "select", "id": 4})
    assert confirmed == [2]
    assert logger.flush()
    assert confirmed == [2]

    rows = [
        json.loads(line) for line in (blocked / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert [(row["event"], row["id"]) for row in rows] == [
        ("forced_switch", 1),
        ("select", 2),
        ("forced_switch", 2),
        ("select", 3),
        ("select", 4),
    ]


def test_concurrent_queue_and_flush_preserve_all_records_thread_safely(
    tmp_path: Path,
) -> None:
    logger = EventLogger(tmp_path)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            barrier.wait(timeout=5)
            for idx in range(40):
                logger.queue({"event": "select", "worker": worker_id, "idx": idx})
                if idx % 5 == 0:
                    logger.flush()
        except BaseException as err:
            errors.append(err)

    threads = [threading.Thread(target=worker, args=(wid,)) for wid in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not errors
    assert logger.flush()

    rows = [
        json.loads(line)
        for line in (tmp_path / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert len(rows) == 160
    assert {(row["worker"], row["idx"]) for row in rows} == {
        (wid, idx) for wid in range(4) for idx in range(40)
    }


def test_unready_confirmed_row_blocks_later_select_and_accepts_unhashable_cb(
    tmp_path: Path,
) -> None:
    @dataclass
    class _UnhashableConfirmer:
        seen: list[int] = field(default_factory=list)

        def __call__(self, up_to: int) -> None:
            self.seen.append(up_to)

    logger = EventLogger(tmp_path)
    confirmer = _UnhashableConfirmer()
    logger.queue_confirmed(
        {"event": "forced_switch", "id": 1}, 1, confirmer, ready=False
    )
    logger.write({"event": "select", "id": 2})
    assert not (tmp_path / EVENT_LOG_FILE).exists()
    assert confirmer.seen == []

    logger.mark_ready([1])
    logger.write({"event": "select", "id": 3})
    assert confirmer.seen == [1]

    rows = [
        json.loads(line)
        for line in (tmp_path / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert [(row["event"], row["id"]) for row in rows] == [
        ("forced_switch", 1),
        ("select", 2),
        ("select", 3),
    ]


def test_rotate_with_zero_backups_unlinks_without_creating_or_touching_dot_one(
    tmp_path: Path,
) -> None:
    logger = EventLogger(tmp_path, max_bytes=1, backup_count=0)
    logger.write({"event": "select", "seq": 0})
    logger.write({"event": "select", "seq": 1})
    assert _slots(tmp_path) == {"": 1}
    assert not (tmp_path / f"{EVENT_LOG_FILE}.1").exists()

    outside = tmp_path / "outside.log"
    outside.write_text("keep")
    dot_one = tmp_path / f"{EVENT_LOG_FILE}.1"
    dot_one.symlink_to(outside)

    logger.write({"event": "select", "seq": 2})
    log_path = tmp_path / EVENT_LOG_FILE
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    assert json.loads(log_path.read_text()) == {"event": "select", "seq": 2}
    assert dot_one.is_symlink()
    assert outside.read_text() == "keep"


def test_confirm_callback_exception_is_isolated_from_other_callbacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger = EventLogger(tmp_path)
    seen: list[tuple[str, int]] = []

    def fail_cb(up_to: int) -> None:
        seen.append(("fail", up_to))
        raise RuntimeError("callback boom")

    def ok_cb(up_to: int) -> None:
        seen.append(("ok", up_to))

    logger.queue_confirmed({"event": "forced_switch", "id": 1}, 1, fail_cb)
    logger.queue_confirmed({"event": "forced_switch", "id": 2}, 2, ok_cb)

    assert logger.flush()
    assert seen == [("fail", 1), ("ok", 2)]
    assert any("confirmation callback failed" in rec.message for rec in caplog.records)
    assert logger.flush()
    assert seen == [("fail", 1), ("ok", 2)]


def test_base_exception_during_append_runs_fail_flush_and_allows_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _AbortFlush(BaseException):
        pass

    logger = EventLogger(tmp_path, max_pending=1)
    confirmed: list[int] = []
    logger.queue({"event": "select", "id": 0})
    logger.queue_confirmed({"event": "forced_switch", "id": 1}, 1, confirmed.append)
    logger.queue({"event": "select", "id": 2})

    def raise_base_exc(
        _state_dir: str, _max_bytes: int, _backup_count: int, _blob: bytes
    ) -> None:
        raise _AbortFlush("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(events_mod, "_append", raise_base_exc)
        with pytest.raises(_AbortFlush):
            logger.flush()

    assert confirmed == []
    assert not (tmp_path / EVENT_LOG_FILE).exists()

    assert logger.flush()
    assert confirmed == [1]
    rows = [
        json.loads(line)
        for line in (tmp_path / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert [(row["event"], row["id"]) for row in rows] == [
        ("forced_switch", 1),
        ("select", 2),
    ]


def test_concurrent_push_during_failed_append_preserves_recording_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger = EventLogger(tmp_path, max_pending=2)
    confirmed: list[int] = []
    logger.queue({"event": "select", "id": 0})
    logger.queue_confirmed({"event": "forced_switch", "id": 1}, 1, confirmed.append)

    def push_then_fail(
        _state_dir: str, _max_bytes: int, _backup_count: int, _blob: bytes
    ) -> None:
        logger.queue({"event": "select", "id": 2})
        logger.queue({"event": "select", "id": 3})
        raise OSError("transient disk error")

    with monkeypatch.context() as patch:
        patch.setattr(events_mod, "_append", push_then_fail)
        assert not logger.flush()

    assert confirmed == []
    assert logger.flush()
    assert confirmed == [1]
    rows = [
        json.loads(line)
        for line in (tmp_path / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert [(row["event"], row["id"]) for row in rows] == [
        ("forced_switch", 1),
        ("select", 2),
        ("select", 3),
    ]


def test_event_logger_starts_lazily_and_supports_shared_resident_program(
    tmp_path: Path,
) -> None:
    idle = EventLogger(tmp_path / "idle")
    idle.mark_ready([1, 2])
    assert idle.flush()
    assert idle._program is None

    resident = PROGRAM.start()
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    logger_a = EventLogger(dir_a, max_pending=1, program=resident)
    logger_b = EventLogger(dir_b, max_pending=3, program=resident)
    seen_a: list[int] = []
    seen_b: list[int] = []

    logger_a.queue_confirmed(
        {"event": "forced_switch", "id": 1}, 1, seen_a.append, ready=False
    )
    for idx in range(3):
        logger_a.write({"event": "select", "id": idx})
    logger_b.queue_confirmed({"event": "forced_switch", "id": 9}, 9, seen_b.append)
    assert logger_b.flush()
    assert seen_b == [9]
    assert seen_a == []

    logger_a.mark_ready([1])
    assert logger_a.flush()
    assert seen_a == [1]
    rows_a = [
        json.loads(line) for line in (dir_a / EVENT_LOG_FILE).read_text().splitlines()
    ]
    assert [(row["event"], row["id"]) for row in rows_a] == [
        ("forced_switch", 1),
        ("select", 2),
    ]


def test_pool_engine_shares_supervised_account_state_helper_with_event_log(
    tmp_path: Path,
) -> None:
    cfg = parse_config({"state_dir": str(tmp_path / "state")})
    engine = PoolEngine(cfg)
    try:
        assert engine.event_log._program is engine.snapshots.program
        engine.event_log.write({"event": "select", "id": 1})
        assert engine.event_log._program is engine.snapshots.program
        rows = [
            json.loads(line)
            for line in (tmp_path / "state" / EVENT_LOG_FILE).read_text().splitlines()
        ]
        assert rows == [{"event": "select", "id": 1}]
    finally:
        engine.close(timeout=1.0)
