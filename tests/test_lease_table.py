"""The saved lease table `leases.sqlite`: what it holds, and what a restart reads."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from test_daemon_pool import KEY_A, KEY_B, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import lease_core
from cliproxycli.daemon.lease_core import LeaseTable
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolEvent, PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest, Lease
from cliproxycli.tokens import client_key_mark

GRACE_S = 300.0


def _config(path: Path, *, disabled: bool = False, key: str = KEY_A) -> Config:
    return parse_config(
        {
            "state_dir": str(path),
            "switch_grace_s": GRACE_S,
            "clients": [{"name": "box", "key": key, "role": "runner"}],
            "accounts": [{"id": "cl", "provider": "claude", "disabled": disabled}],
        }
    )


def _start(path: Path, clock: FakeClock, key: str = KEY_A) -> PoolEngine:
    config = _config(path, key=key)
    engine = PoolEngine(config, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(engine, clock)
    return engine


def _acquire(engine: PoolEngine, session: str, seq: int = 1) -> tuple[Lease, str]:
    request = AcquireRequest("claude", "call", "box", cwd="/w", request_seq=seq)
    got = engine.acquire("box", session, request)
    assert got.lease is not None and got.lease_token is not None
    return got.lease, got.lease_token


def _rows(path: Path) -> dict[str, sqlite3.Row]:
    with closing(sqlite3.connect(path / "leases.sqlite")) as db:
        db.row_factory = sqlite3.Row
        return {row["lease_id"]: row for row in db.execute("select * from sessions")}


@contextmanager
def _saved_lease(path: Path) -> Generator[dict[str, Any]]:
    [row] = _rows(path).values()
    saved = json.loads(row["lease"])
    yield saved
    with closing(sqlite3.connect(path / "leases.sqlite")) as db, db:
        db.execute("update sessions set lease = ?", (json.dumps(saved),))


def _last_epoch(path: Path) -> int:
    with closing(sqlite3.connect(path / "leases.sqlite")) as db:
        ((last,),) = db.execute("select last from epochs")
        return int(last)


def test_row_holds_what_a_restart_needs(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    home = engine.config.accounts[0].home
    lease, _ = _acquire(engine, "s", seq=7)
    row = _rows(tmp_path)["s"]
    assert (row["client"], int(row["epoch"]), int(row["seq"])) == (
        "box",
        lease.lease_epoch,
        7,
    )
    assert int(row["expires_ns"]) / 1e9 == pytest.approx(lease.expires_at)
    assert (row["leave_by_ns"], row["leave_reason"], row["ended_at"]) == ("", "", None)
    facts = json.loads(row["lease"])
    mark = client_key_mark(SIGN_KEY, KEY_A)
    assert facts == {
        "lease": asdict(lease),
        "home": home,
        "client_mark": mark,
    }
    assert _last_epoch(tmp_path) == lease.lease_epoch
    assert (tmp_path / "leases.sqlite").stat().st_mode & 0o777 == 0o600
    engine.close()


def test_a_row_of_an_older_version_still_loads(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    lease, token = _acquire(engine, "s")
    engine.close()
    with _saved_lease(tmp_path) as saved:
        saved["lease"] |= {
            "request_seq": 7,
            "proxy_mode": True,
            "allow_agy_refresh_token": False,
            "credential_expires_at": None,
        }

    engine = _start(tmp_path, clock)
    assert engine.active_leases() == [lease]
    assert engine.sync("box", [SyncItem(token)])[0].status == "ok"
    assert _last_epoch(tmp_path) == lease.lease_epoch
    engine.close()


def _connect_without_json(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    def authorize(action: int, _table: object, name: str | None, *_: object) -> int:
        is_json = action == sqlite3.SQLITE_FUNCTION and str(name).startswith("json")
        return sqlite3.SQLITE_DENY if is_json else sqlite3.SQLITE_OK

    db = sqlite3.connect(*args, **kwargs)
    db.set_authorizer(authorize)
    return db


def test_a_saved_direct_mode_lease_has_ended_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    lease, token = _acquire(engine, "s")
    engine.close()
    with _saved_lease(tmp_path) as saved:
        saved["lease"]["proxy_mode"] = False
    without_json = Mock(wraps=sqlite3, connect=_connect_without_json)
    monkeypatch.setattr(lease_core, "sqlite3", without_json)

    ended_at = clock()
    for _ in range(2):
        engine = _start(tmp_path, clock)
        assert _rows(tmp_path)["s"]["ended_at"] == ended_at
        clock.advance(60)
        assert engine.active_leases() == []
        assert engine.sync("box", [SyncItem(token)])[0].status == "stale"
        assert engine.resolve_proxy_lease("box", "s", lease.lease_epoch) is None
        engine.close()

    engine = _start(tmp_path, clock)
    replacement, new_token = _acquire(engine, "s", seq=2)
    assert replacement.lease_epoch > lease.lease_epoch
    assert engine.sync("box", [SyncItem(new_token)])[0].status == "ok"
    engine.close()


def test_rows_follow_renewal_switch_replacement_and_end(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    first, token = _acquire(engine, "s")
    clock.advance(60)
    assert engine.sync("box", [SyncItem(token)])[0].status == "ok"
    renewed = engine.active_leases()[0]
    assert renewed.expires_at > first.expires_at
    assert int(_rows(tmp_path)["s"]["expires_ns"]) / 1e9 == pytest.approx(
        renewed.expires_at
    )

    second, _ = _acquire(engine, "s", seq=2)
    assert int(_rows(tmp_path)["s"]["epoch"]) == second.lease_epoch

    engine.reload(_config(tmp_path, disabled=True))
    row = _rows(tmp_path)["s"]
    assert int(row["leave_by_ns"]) / 1e9 == pytest.approx(clock() + GRACE_S)
    assert row["leave_reason"] == "account_disabled"

    clock.advance(GRACE_S + 1)
    engine.tick()
    row = _rows(tmp_path)["s"]
    assert (
        row["expires_ns"],
        row["leave_by_ns"],
        row["leave_reason"],
        row["ended_at"],
    ) == (
        "",
        "",
        "",
        clock(),
    )
    assert json.loads(row["lease"]) is None

    clock.advance(25 * 3600)
    engine.tick()
    assert _rows(tmp_path) == {}
    engine.close()


@contextmanager
def _unwritable(path: Path) -> Generator[None]:
    with closing(sqlite3.connect(path / "leases.sqlite")) as db:
        db.execute("alter table sessions rename to away")
        yield
        db.execute("alter table away rename to sessions")


def test_a_lease_that_was_not_saved_is_not_given_out(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    with _unwritable(tmp_path), pytest.raises(OSError, match="not saved"):
        _acquire(engine, "s")
    assert engine.active_leases() == []
    _acquire(engine, "s", seq=2)
    engine.close()


@pytest.mark.parametrize("restarts", [False, True])
def test_an_end_that_was_not_saved_is_reported_and_saved_later(
    tmp_path: Path, restarts: bool
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    lease, token = _acquire(engine, "s")
    with _unwritable(tmp_path), pytest.raises(OSError, match="not saved"):
        engine.release("box", "s", lease.lease_epoch)
    assert engine.resolve_proxy_lease("box", "s", lease.lease_epoch) is None
    if restarts:
        engine.close()
        engine = _start(tmp_path, clock)
    assert engine.sync("box", [SyncItem(token)])[0].status == "stale"
    assert _rows(tmp_path)["s"]["ended_at"] == clock()
    engine.close()


def test_background_work_goes_on_while_saves_fail(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _acquire(engine, "s")
    clock.advance(3600)
    with _unwritable(tmp_path):
        engine.tick()
        assert engine.active_leases() == []
        assert engine.snapshot().snapshots["cl"].read_at == clock()
    engine.tick()
    assert _rows(tmp_path)["s"]["ended_at"] == clock()
    engine.close()


def test_a_revocation_that_was_not_saved_is_announced(tmp_path: Path) -> None:
    engine = _start(tmp_path, FakeClock())
    events: list[PoolEvent] = []
    engine.subscribe(lambda event: events.append(event) or True)
    _acquire(engine, "s")
    with _unwritable(tmp_path), pytest.raises(OSError, match="not saved") as failed:
        engine.revoke_client("box")
    assert str(tmp_path / "leases.sqlite") in str(failed.value)
    assert "no such table" in str(failed.value)
    assert [event.lease_id for event in events] == ["s"]
    engine.close()


def test_a_revocation_closes_tunnels_before_it_is_saved(tmp_path: Path) -> None:
    engine = _start(tmp_path, FakeClock())
    _acquire(engine, "s")
    sink = Mock()
    saved: list[float | None] = []

    def close(*_lease: object) -> int:
        saved.append(_rows(tmp_path)["s"]["ended_at"])
        return 1

    sink.wake_lease.side_effect = close
    engine.set_tunnel_waker(sink)
    assert engine.revoke_client("box") == (1, 1)
    assert saved == [None]
    assert _rows(tmp_path)["s"]["ended_at"] is not None
    engine.close()


def test_the_request_number_of_a_failed_acquire_is_saved(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    request = AcquireRequest("claude", "call", "box", request_seq=2)
    nowhere = replace(request, exclude_account_ids=frozenset({"cl"}))
    assert not engine.acquire("box", "s", nowhere).ok
    assert int(_rows(tmp_path)["s"]["seq"]) == 2
    engine.close()
    engine = _start(tmp_path, clock)
    assert not engine.acquire("box", "s", replace(request, request_seq=1)).ok
    assert engine.active_leases() == []
    engine.close()


def test_a_failed_acquire_that_was_not_saved_is_logged(tmp_path: Path) -> None:
    engine = _start(tmp_path, FakeClock())
    nowhere = AcquireRequest("claude", "call", "box", request_seq=1)
    nowhere = replace(nowhere, exclude_account_ids=frozenset({"cl"}))
    with _unwritable(tmp_path), pytest.raises(OSError, match="not saved"):
        engine.acquire("box", "s", nowhere)
    engine.close()
    log = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["event"] for line in log.splitlines()] == ["select"]


def test_a_client_key_changed_while_stopped_ends_the_leases(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _, token = _acquire(engine, "s")
    engine.close()
    engine = _start(tmp_path, clock, KEY_B)
    assert engine.sync("box", [SyncItem(token)])[0].status == "stale"
    _acquire(engine, "s", seq=2)
    engine.close()
    engine = _start(tmp_path, clock, KEY_B)
    assert len(engine.active_leases()) == 1
    engine.close()


def test_a_row_without_a_client_mark_is_kept_and_marked(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _, token = _acquire(engine, "s")
    engine.close()
    with _saved_lease(tmp_path) as saved:
        del saved["client_mark"]
    engine = _start(tmp_path, clock)
    clock.advance(1)
    assert engine.sync("box", [SyncItem(token)])[0].status == "ok"
    assert json.loads(_rows(tmp_path)["s"]["lease"])["client_mark"]
    engine.close()


def test_a_deadline_outlives_a_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    lease, token = _acquire(engine, "s")
    engine.reload(_config(tmp_path, disabled=True))
    deadline = clock() + GRACE_S
    engine.close()

    clock.advance(100)
    engine = _start(tmp_path, clock)
    switch = engine.sync("box", [SyncItem(token)])[0].forced_switch
    assert switch is not None
    assert (switch.reason, switch.deadline_at) == ("account_disabled", deadline)
    clock.advance(GRACE_S - 100)
    assert engine.resolve_proxy_lease("box", "s", lease.lease_epoch) is None
    engine.close()


def test_a_clock_that_moves_back_extends_only_live_leases(tmp_path: Path) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    live, _ = _acquire(engine, "live")
    ended, token = _acquire(engine, "ended")
    engine.release("box", "ended", ended.lease_epoch)
    engine.close()

    clock.advance(-50)
    engine = _start(tmp_path, clock)
    assert engine.sync("box", [SyncItem(token)])[0].status == "stale"
    clock.advance(live.expires_at - clock() - 1)
    assert [lease.lease_id for lease in engine.active_leases()] == ["live"]
    clock.advance(2)
    assert engine.active_leases() == []
    engine.close()


def test_epochs_start_above_those_of_an_older_version(tmp_path: Path) -> None:
    (tmp_path / "epoch.floor").write_text("5000\n", encoding="utf-8")
    engine = _start(tmp_path, FakeClock())
    lease, _ = _acquire(engine, "s")
    assert lease.lease_epoch == 5001
    engine.close()


@pytest.mark.parametrize(
    "damage",
    [
        "drop table epochs",
        "update epochs set last = 'x'",
        "update sessions set lease = '{'",
        "update sessions set lease = '{}'",
        "update sessions set epoch = '99'",
        "update sessions set leave_by_ns = '9999999999999999999', "
        "leave_reason = 'needs_login'",
        "update sessions set leave_by_ns = '9999999999999999999', leave_reason = ''",
    ],
)
def test_a_damaged_table_stops_the_start(tmp_path: Path, damage: str) -> None:
    engine = _start(tmp_path, FakeClock())
    _acquire(engine, "s")
    engine.close()
    with closing(sqlite3.connect(tmp_path / "leases.sqlite")) as db, db:
        db.execute(damage)
    with pytest.raises(OSError, match=re.escape(str(tmp_path / "leases.sqlite"))):
        _start(tmp_path, FakeClock())


def test_legacy_non_routine_grace_reason_is_rejected_without_rewriting_db(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _acquire(engine, "s")
    old_row = _rows(tmp_path)["s"]
    engine.close()
    legacy_facts = json.loads(old_row["lease"])
    legacy_facts["reason"] = "needs_login"
    with closing(sqlite3.connect(tmp_path / "leases.sqlite")) as db, db:
        db.execute(
            "update sessions set leave_by_ns = ?, leave_reason = '', lease = ?",
            (
                str(int((clock() + GRACE_S) * 1e9)),
                json.dumps(legacy_facts, separators=(",", ":")),
            ),
        )
    with pytest.raises(OSError, match=re.escape(str(tmp_path / "leases.sqlite"))):
        _start(tmp_path, clock)
    assert _rows(tmp_path)["s"]["leave_reason"] == ""


@pytest.mark.parametrize("damage", [b"x\n", b"\xff\n"])
def test_a_damaged_epoch_floor_is_not_blamed_on_the_table(
    tmp_path: Path, damage: bytes
) -> None:
    (tmp_path / "epoch.floor").write_bytes(damage)
    with pytest.raises(ValueError, match=r"epoch\.floor") as failed:
        _start(tmp_path, FakeClock())
    assert "leases.sqlite" not in str(failed.value)


def test_failed_startup_load_closes_lease_table_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _start(tmp_path, FakeClock())
    _acquire(engine, "s")
    engine.close()
    with closing(sqlite3.connect(tmp_path / "leases.sqlite")) as db, db:
        db.execute("update sessions set lease = '{'")
    closed: list[bool] = []
    orig_close = LeaseTable.close

    def _spy_close(self: LeaseTable) -> None:
        closed.append(True)
        orig_close(self)

    monkeypatch.setattr(LeaseTable, "close", _spy_close)
    with pytest.raises(OSError, match=r"leases\.sqlite"):
        _start(tmp_path, FakeClock())
    assert closed == [True]


def _columns(path: Path) -> set[str]:
    with closing(sqlite3.connect(path / "leases.sqlite")) as db:
        return {row[1] for row in db.execute("pragma table_info(sessions)")}


def _rewrite_legacy_sessions_table(
    path: Path, row: sqlite3.Row, *, leave_by_ns: str, reason: str
) -> None:
    legacy_facts = json.loads(row["lease"])
    legacy_facts["reason"] = reason
    with closing(sqlite3.connect(path / "leases.sqlite")) as db, db:
        db.execute("drop table sessions")
        db.execute(
            "create table sessions ("
            "client text not null, lease_id text not null, epoch text not null, "
            "seq text not null, expires_ns text not null, leave_by_ns text not null, "
            "ended_at real, lease text not null, primary key (client, lease_id)"
            ") without rowid"
        )
        db.execute(
            "insert into sessions values (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["client"],
                row["lease_id"],
                row["epoch"],
                row["seq"],
                row["expires_ns"],
                leave_by_ns,
                row["ended_at"],
                json.dumps(legacy_facts, separators=(",", ":")),
            ),
        )


def test_legacy_non_routine_grace_reason_is_rejected_without_altering_schema(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _acquire(engine, "s")
    old_row = _rows(tmp_path)["s"]
    engine.close()
    _rewrite_legacy_sessions_table(
        tmp_path,
        old_row,
        leave_by_ns=str(int((clock() + GRACE_S) * 1e9)),
        reason="needs_login",
    )
    assert "leave_reason" not in _columns(tmp_path)
    with pytest.raises(OSError, match=re.escape(str(tmp_path / "leases.sqlite"))):
        _start(tmp_path, clock)
    assert "leave_reason" not in _columns(tmp_path)
    assert json.loads(_rows(tmp_path)["s"]["lease"])["reason"] == "needs_login"


def test_legacy_grace_reason_migrates_and_persists_without_mutating_lease(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    lease, token = _acquire(engine, "s")
    engine.reload(_config(tmp_path, disabled=True))
    deadline = clock() + GRACE_S
    old_row = _rows(tmp_path)["s"]
    engine.close()

    _rewrite_legacy_sessions_table(
        tmp_path,
        old_row,
        leave_by_ns=old_row["leave_by_ns"],
        reason="account_disabled",
    )

    clock.advance(50)
    engine = _start(tmp_path, clock)
    assert "leave_reason" in _columns(tmp_path)
    migrated = _rows(tmp_path)["s"]
    assert migrated["leave_reason"] == "account_disabled"
    assert "reason" not in json.loads(migrated["lease"])
    engine.close()

    clock.advance(10)
    engine = _start(tmp_path, clock)
    switch = engine.sync("box", [SyncItem(token)])[0].forced_switch
    assert switch is not None
    assert (switch.reason, switch.deadline_at) == ("account_disabled", deadline)
    clock.advance(GRACE_S - 60)
    assert engine.resolve_proxy_lease("box", "s", lease.lease_epoch) is None
    engine.close()


def test_legacy_grace_reason_in_existing_schema_persists_on_load(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    engine = _start(tmp_path, clock)
    _acquire(engine, "s")
    engine.reload(_config(tmp_path, disabled=True))
    old_row = _rows(tmp_path)["s"]
    engine.close()

    legacy_facts = json.loads(old_row["lease"])
    legacy_facts["reason"] = "account_disabled"
    with closing(sqlite3.connect(tmp_path / "leases.sqlite")) as db, db:
        db.execute(
            "update sessions set leave_reason = '', lease = ?",
            (json.dumps(legacy_facts, separators=(",", ":")),),
        )

    engine = _start(tmp_path, clock)
    migrated = _rows(tmp_path)["s"]
    assert migrated["leave_reason"] == "account_disabled"
    assert "reason" not in json.loads(migrated["lease"])
    engine.close()
