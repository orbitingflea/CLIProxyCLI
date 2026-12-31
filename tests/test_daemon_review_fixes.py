"""Failed lease saves, provider refresh, config reload and report scope."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from test_config import reload_store
from test_daemon_pool import (
    KEY_B,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _cfg,
    _install_fakes,
)

from cliproxycli.config import AccountConfig, Config, parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import pool_state
from cliproxycli.daemon import types as daemon_types
from cliproxycli.daemon.lease_core import LeaseTable
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.reset_credits import _refresh_after_use
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
    PoolOptions,
    SyncItem,
)
from cliproxycli.model import AccountSpec, AcquireRequest, ForcedSwitch, Lease
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import RefreshError


def test_revocation_write_error_keeps_reload_revoke_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg1 = parse_config(_cfg(tmp_path))
    eng = PoolEngine(cfg1, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)
    events: list[PoolEvent] = []
    eng.subscribe(events.append)
    post_seen: list[int] = []
    eng.subscribe_config(lambda _o, n: post_seen.append(len(n.clients)))

    a1 = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
    a2 = eng.acquire("px", "l2", AcquireRequest("claude", "long", "px"))
    assert a1.ok and a1.lease and a1.lease_token
    assert a2.ok and a2.lease and a2.lease_token

    save = LeaseTable.save
    fail_io = True

    def _flaky_save(*args: Any, **kwargs: Any) -> None:
        if fail_io:
            raise sqlite3.OperationalError("disk full")
        save(*args, **kwargs)

    monkeypatch.setattr(LeaseTable, "save", _flaky_save)

    cfg2 = parse_config(
        _cfg(
            tmp_path,
            clients=[{"name": "dr", "key": KEY_B, "role": "runner"}],
        )
    )
    with pytest.raises(OSError, match="not saved"):
        eng.reload(cfg2)
    assert post_seen == [1]
    assert ("px", "l2", 2) in waker.closed
    assert any(isinstance(e, ForcedSwitch) and e.lease_id == "l2" for e in events)

    fail_io = False
    eng.close()

    eng2 = PoolEngine(cfg1, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng2, clock)
    res = eng2.sync("px", [SyncItem(a1.lease_token), SyncItem(a2.lease_token)])
    assert [r.status for r in res] == ["stale", "stale"]
    eng2.close()


def test_repeated_sync_of_revoked_proxy_lease_skips_redundant_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    _install_fakes(eng, clock)
    acq = eng.acquire(
        "px", "l1", AcquireRequest("claude", "long", "px", current_account_id="cl-1")
    )
    assert acq.ok and acq.lease and acq.lease_token

    eng.report(
        "px",
        "l1",
        acq.lease.lease_epoch,
        LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 30.0),
    )
    calls = 0
    save = LeaseTable.save

    def _count(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        save(*args, **kwargs)

    monkeypatch.setattr(LeaseTable, "save", _count)
    res = eng.sync("px", [SyncItem(acq.lease_token), SyncItem(acq.lease_token)])
    assert [r.status for r in res] == ["stale", "stale"]
    assert calls == 0
    eng.close()


def test_agy_refresh_needs_login_classification(tmp_path: Path) -> None:
    clock = FakeClock()

    ag_home = tmp_path / "ag-home"
    tok_path = ag_home / AGY_TOKEN_FILE
    tok_path.parent.mkdir(parents=True, mode=0o700)
    tok_path.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "old-at",
                    "refresh_token": "rt",
                    "expiry": "2020-01-01T00:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok_path, 0o600)
    ag_script = tmp_path / "fake_ag.py"
    ag_script.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'command': {'name': 'usage', 'data': {'groups': []}}}))\n",
        encoding="utf-8",
    )
    ag_script.chmod(0o755)
    ag_ok = AgyAdapter(
        AccountConfig(AccountSpec("ag-1", "agy"), str(ag_home)),
        parse_config({}),
        command=lambda h: ([str(ag_script)], {"HOME": h}),
        clock=clock,
    )
    with pytest.raises(RefreshError) as ag_err:
        ag_ok.issue_credential()
    assert ag_err.value.needs_login is False

    ag_miss = AgyAdapter(
        AccountConfig(AccountSpec("ag-1", "agy"), str(ag_home)),
        parse_config({}),
        command=lambda h: (["/nonexistent/agy-missing"], {"HOME": h}),
        clock=clock,
    )
    with pytest.raises(RefreshError) as ag_miss_err:
        ag_miss.issue_credential()
    assert ag_miss_err.value.needs_login is False


def test_noop_store_reload_keeps_the_config_object(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\nusage_ttl_s = 100\n', encoding="utf-8"
    )
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    first_obj = store.current
    assert reload_store(store) == 1
    assert store.current is first_obj

    eng = PoolEngine(store, options=PoolOptions(SIGN_KEY))
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\nusage_ttl_s = 200\n', encoding="utf-8"
    )
    res = eng.reload()
    assert eng.config.usage_ttl_s == 200.0
    assert res.added == ()

    eng.close()


def test_revoked_scope_ignores_stale_lease_report(tmp_path: Path) -> None:
    clock = FakeClock()

    def config(providers: list[str]) -> Config:
        client = {
            "name": "dr",
            "key": KEY_B,
            "role": "runner",
            "allowed_providers": providers,
        }
        accounts = [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "h3")},
        ]
        return parse_config(_cfg(tmp_path, clients=[client], accounts=accounts))

    eng = PoolEngine(
        config(["claude", "agy"]), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    _install_fakes(eng, clock)
    eng.tick()

    ag = eng.acquire("dr", "d-ag", AcquireRequest("agy", "long", "dr"))
    assert ag.ok and ag.lease is not None

    eng.reload(config(["claude"]))
    rep = eng.report(
        "dr", "d-ag", ag.lease.lease_epoch, LeaseReport(error_kind="needs_login")
    )
    assert rep.status == "stale_ignored"
    assert eng.snapshot().snapshots["ag-1"].health == "healthy"
    eng.close()


def test_reload_finish_persists_leases_and_wakes_loop_on_reset_credits_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg1 = parse_config(_cfg(tmp_path))
    eng = PoolEngine(cfg1, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    acq = eng.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
    assert acq.ok and acq.lease and acq.lease_token

    woke: list[bool] = []
    orig_wake = eng.wake_loop

    def _spy_wake() -> None:
        woke.append(True)
        orig_wake()

    monkeypatch.setattr(eng, "wake_loop", _spy_wake)
    monkeypatch.setattr(
        eng.reset_credits,
        "on_config_changed",
        lambda _e: (_ for _ in ()).throw(RuntimeError("worker stop failed")),
    )
    cfg2 = parse_config(
        _cfg(
            tmp_path,
            clients=[{"name": "dr", "key": KEY_B, "role": "runner"}],
        )
    )
    with pytest.raises(RuntimeError, match="worker stop failed"):
        eng.reload(cfg2)
    assert woke
    assert not eng.lease_core.dirty
    eng.close()

    eng2 = PoolEngine(cfg1, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng2, clock)
    assert eng2.sync("px", [SyncItem(acq.lease_token)])[0].status == "stale"
    eng2.close()


def test_reload_snapshots_config_listeners_at_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg1 = parse_config(_cfg(tmp_path))
    eng = PoolEngine(cfg1, options=PoolOptions(SIGN_KEY, clock=clock))
    seen: list[str] = []
    unsub_dropped = eng.subscribe_config(lambda _o, _n: seen.append("dropped"))
    orig_diff = pool_state.diff_accounts

    def _mutating_diff(
        engine: PoolEngine,
        old: dict[str, AccountConfig],
        new_cfg: Config,
    ) -> pool_state.AccountsDiff:
        unsub_dropped()
        engine.subscribe_config(lambda _o, _n: seen.append("added"))
        return orig_diff(engine, old, new_cfg)

    monkeypatch.setattr(pool_state, "diff_accounts", _mutating_diff)
    cfg2 = parse_config(_cfg(tmp_path, poll_interval_s=30.0))
    eng.reload(cfg2)
    assert seen == ["added"]
    eng.close()


def test_refresh_after_use_catches_lookup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        with eng.lock:
            read = eng.account_read_locked("cl-1")
        monkeypatch.setattr(
            read.adapter,
            "read_usage",
            lambda *, force=False: (_ for _ in ()).throw(LookupError("missing token")),
        )
        assert _refresh_after_use(eng, read, None) is False
    finally:
        eng.close()


def test_read_lease_report_skips_resolve_quota_family_for_non_agy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail(_provider: str, _model: str | None) -> str | None:
        raise AssertionError("resolve_quota_family should not be called")

    monkeypatch.setattr(daemon_types, "resolve_quota_family", _fail)
    lease = Lease(
        client_name="c",
        lease_id="l1",
        provider="claude",
        account_id="cl-1",
        lane="long",
        lease_epoch=1,
        issued_at=100.0,
        expires_at=200.0,
        model="claude-sonnet-4-6",
    )
    snap = daemon_types.read_lease_report(
        lease, LeaseReport(error_kind="rate_limit"), 150.0
    )
    assert snap.limited_until == 450.0
    assert not snap.families
