from __future__ import annotations

import json
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from test_daemon_pool import _cfg

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, quota_history
from cliproxycli.daemon.quota_history import (
    QUOTA_HISTORY_DIR,
    HistoryQuery,
    QuotaHistoryStore,
)

DAY = 86400
ROW = json.dumps({"ts": 60.0, "accounts": [{"id": "a", "p": "codex", "h": "healthy"}]})


def test_append_after_torn_row_and_skip_individual_bad_accounts(tmp_path: Path) -> None:
    directory = tmp_path / QUOTA_HISTORY_DIR
    directory.mkdir()
    path = directory / "1970-01-01.jsonl"
    path.write_bytes(b'{"ts":0.0,')
    store = QuotaHistoryStore(tmp_path)
    assert store._append(path.stem, ROW)
    raw = json.loads(ROW)
    raw["accounts"].insert(0, {"id": "missing"})
    raw["ts"] = 120.0
    assert store._append(path.stem, json.dumps(raw))
    points, _ = store.query(HistoryQuery(0, DAY))
    assert [p["ts"] for p in points] == [60, 120]
    assert path.stat().st_mode & 0o777 == 0o600


def test_history_rejects_links_pipes_and_oversized_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / QUOTA_HISTORY_DIR
    directory.mkdir()
    source = tmp_path / "other"
    source.write_text(ROW)
    path = directory / "1970-01-01.jsonl"
    path.symlink_to(source)
    store = QuotaHistoryStore(tmp_path)
    assert store.query(HistoryQuery(0, DAY)) == ([], False)
    path.unlink()
    os.mkfifo(path)
    reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(OSError):
            store._append(path.stem, ROW)
    finally:
        os.close(reader)
    path.unlink()
    path.write_text(ROW)
    monkeypatch.setattr(quota_history, "_MAX_DAY_BYTES", len(ROW) - 1)
    assert store.query(HistoryQuery(0, DAY)) == ([], False)


def test_retention_reloads_even_when_the_day_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = parse_config(_cfg(tmp_path, history={"enabled": True, "retention_days": 30}))
    with closing(PoolEngine(cfg)) as engine:
        store = engine.quota_history
        assert store.record(engine, 20 * DAY)
        old = Path(cfg.state_dir) / QUOTA_HISTORY_DIR / "1970-01-01.jsonl"
        old.touch()
        engine.reload(replace(cfg, history=replace(cfg.history, retention_days=7)))
        monkeypatch.setattr(quota_history, "_MAX_DAY_BYTES", 1)
        assert not store.record(engine, 20 * DAY + cfg.history.interval_s)
        assert not old.exists()


def test_day_follows_recorded_timestamp_and_clock_recovery(tmp_path: Path) -> None:
    cfg = parse_config(_cfg(tmp_path, history={"enabled": True}))
    with closing(PoolEngine(cfg)) as engine:
        store = engine.quota_history
        assert store.record(engine, DAY - 0.04)
        assert (Path(cfg.state_dir) / QUOTA_HISTORY_DIR / "1970-01-02.jsonl").exists()
        assert store.record(engine, DAY - 500)


def test_reader_spans_blocks_and_stops_if_file_shrinks(tmp_path: Path) -> None:
    path = tmp_path / "day"
    long_row = b"x" * 140000
    path.write_bytes(b"first\n" + long_row + b"\nlast\n")
    assert list(quota_history._newest_lines(path)) == [b"last", long_row, b"first"]
    lines = quota_history._newest_lines(path)
    assert next(lines) == b"last"
    path.write_bytes(b"")
    assert list(lines) == []
