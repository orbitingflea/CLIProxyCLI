"""Regression tests for pool, config store, and provider review fixes."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_config import reload_store
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _cfg,
    _install_fakes,
)

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import record_poll
from cliproxycli.daemon.types import LeaseReport, PoolOptions
from cliproxycli.model import (
    AcquireRequest,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.providers.agy import TOKEN_FILE, AgyAdapter
from cliproxycli.providers.base import IssuedCredential, JsonLineProcess, LeaseContext
from cliproxycli.providers.normalize import build_codex_placeholder_payload
from cliproxycli.proxy.rules import build_refresh_stub_body
from cliproxycli.tokens import build_placeholder_codex_jwt


def test_config_listeners_keep_order_without_blocking_reloads(tmp_path: Path) -> None:
    """Listeners get changes in order, and a slow one delays no other reload."""
    cfg_file = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    cfg_file.write_text(base + "usage_ttl_s = 100\n", encoding="utf-8")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    delivered: list[float] = []
    first_entered = threading.Event()
    release_first = threading.Event()

    def listener(_old: Any, new: Any) -> None:
        if new.usage_ttl_s == 200.0:
            first_entered.set()
            release_first.wait(timeout=5.0)
        delivered.append(new.usage_ttl_s)

    with (
        closing(PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY))) as eng,
        ThreadPoolExecutor(max_workers=2) as workers,
    ):
        eng.subscribe_config(listener)
        cfg_file.write_text(base + "usage_ttl_s = 200\n", encoding="utf-8")
        first = workers.submit(reload_store, store)
        assert first_entered.wait(timeout=3.0)
        cfg_file.write_text(base + "usage_ttl_s = 300\n", encoding="utf-8")
        try:
            second = workers.submit(reload_store, store)
            assert second.result(timeout=3.0) == 3
            assert delivered == []
        finally:
            release_first.set()
        assert first.result(timeout=3.0) == 2
    assert delivered == [200.0, 300.0]


def test_max_age_expires_stale_healthy_snapshot(tmp_path: Path) -> None:
    """Failed polls expire snapshots older than max_age_s."""
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path, usage_ttl_s=60.0, max_age_s=120.0))
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)

    snap = UsageSnapshot(
        "cl-1",
        "claude",
        "healthy",
        clock(),
        QuotaWindows(WindowUsage(0.1, clock() + 3600.0)),
    )
    read = eng.account_read_locked("cl-1")
    record_poll(eng, read, snap, clock())
    assert eng.snapshot().snapshots["cl-1"].health == "healthy"

    clock.advance(121.0)
    assert eng.snapshot().snapshots["cl-1"].health == "unknown"
    stored = record_poll(eng, read, None, clock())
    assert stored is not None
    assert stored.health == "unknown"
    assert stored.read_at is None
    eng.close()


def test_refresh_checks_adapter_home_on_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing account home mid-refresh must not stamp old token with new home."""
    clock = FakeClock()
    cfg_px = parse_config(_cfg(tmp_path))
    eng_px = PoolEngine(cfg_px, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    fakes_px = _install_fakes(eng_px, clock)
    fakes_px["cl-1"].expires_in_s = 100.0
    acq = eng_px.acquire("px", "p1", AcquireRequest("claude", "long", "px"))
    assert acq.ok

    orig_issue = fakes_px["cl-1"].issue_credential

    def _swap_home_during_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
        cred = orig_issue(ctx)
        cfg_moved = parse_config(
            _cfg(
                tmp_path,
                accounts=[
                    {
                        "id": "cl-1",
                        "provider": "claude",
                        "home": str(tmp_path / "h1-new"),
                    },
                    {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "h2")},
                ],
            )
        )
        eng_px.reload(cfg_moved)
        return cred

    monkeypatch.setattr(fakes_px["cl-1"], "issue_credential", _swap_home_during_issue)
    eng_px.tick()
    with eng_px.lock:
        assert "cl-1" not in eng_px.token_cache
    eng_px.close()


def test_apply_config_deletes_removed_and_usage_leases_and_atomic_install(
    tmp_path: Path,
) -> None:
    """Delete removed/usage leases, atomic install, no stale reload."""
    clock = FakeClock()
    cfg_file = tmp_path / "config.toml"
    h1 = tmp_path / "h1"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f'[[clients]]\nname = "c1"\nkey = "{KEY_A}"\nrole = "runner"\n'
        f'[[accounts]]\nid = "cl-1"\nprovider = "claude"\nhome = "{h1}"\n',
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    acq = eng.acquire("c1", "l1", AcquireRequest("claude", "long", "c1"))
    assert acq.ok

    # Remove c1 -> zombie lease is deleted immediately.
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f'[[accounts]]\nid = "cl-1"\nprovider = "claude"\nhome = "{h1}"\n',
        encoding="utf-8",
    )
    res1 = eng.reload()
    assert not eng.active_leases()
    assert waker.closed == [("c1", "l1", 1)]
    assert any(sw.reason == "client_revoked" for sw in res1.forced_switches)

    # Unchanged reload must not repeat prior forced_switches or account diffs.
    res_same = eng.reload()
    assert res_same.added == () and res_same.removed == () and res_same.updated == ()
    assert res_same.forced_switches == ()

    # Failing adapter install (file blocking home dir) must leave pool untouched.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f'[[accounts]]\nid = "cl-2"\nprovider = "claude"\nhome = "{blocker}"\n',
        encoding="utf-8",
    )
    with pytest.raises(OSError):
        eng.reload()
    with eng.lock:
        assert "cl-1" in eng.accounts and "cl-1" in eng.adapters
        assert "cl-2" not in eng.accounts

    # Once blocker is removed, retry reload recovers without touching config.toml.
    blocker.unlink()
    res_ok = eng.reload()
    assert res_ok.added == ("cl-2",) and res_ok.removed == ("cl-1",)
    eng.close()


def test_report_for_an_expired_lease_is_ignored(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    acq = eng.acquire("dr", "l1", AcquireRequest("claude", "long", "dr"))
    assert acq.ok and acq.lease is not None
    ep = acq.lease.lease_epoch

    clock.advance(100.0)
    rep = eng.report("dr", "l1", ep, LeaseReport(error_kind="needs_login"))
    assert rep.status == "stale_ignored" and rep.current_epoch == ep
    assert eng.snapshot().snapshots["cl-1"].health != "needs_login"
    eng.close()


def test_placeholder_jwt_shared_and_json_line_process_close_bounded() -> None:
    """Shared JWT format matches; JsonLineProcess.close bounds wait."""
    now = 1_750_000_000.0
    jwt = build_placeholder_codex_jwt(
        now=now, chatgpt_account_id="acct-1", account_email="u@example.test"
    )
    payload = build_codex_placeholder_payload(
        chatgpt_account_id="acct-1", email="u@example.test", now=now
    )
    stub = json.loads(
        build_refresh_stub_body(
            "codex",
            chatgpt_account_id="acct-1",
            account_email="u@example.test",
            now=now,
        )
    )
    assert payload["tokens"]["access_token"] == jwt == stub["access_token"]

    # Already-expired deadline should send SIGTERM promptly without +5s wait.
    proc = JsonLineProcess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        os.environ,
        os.getcwd(),
        None,
    )
    t0 = time.monotonic()
    proc.close(time.monotonic() - 1.0)
    assert time.monotonic() - t0 < 2.0


def test_agy_refresh_serializes_against_concurrent_read_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read_usage cannot observe backdated expiry during issue_credential."""
    home = tmp_path / "agy-home"
    tok_path = home / TOKEN_FILE
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    now = 1_750_000_000.0
    near_exp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 100.0))
    fresh_exp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 3600.0))
    tok_path.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "old-tok",
                    "refresh_token": "real-rt",
                    "expiry": near_exp,
                },
                "id_token_email": "agy@example.test",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok_path, 0o600)

    seen_expiries: list[str | None] = []
    usage_read = threading.Event()

    def _fake_cmd(_h: str) -> tuple[list[str], dict[str, str]]:
        if threading.current_thread() is t_issue:
            t_usage.start()
            usage_read.wait(0.5)
        script = (
            "import json, pathlib; "
            f"p = pathlib.Path({str(tok_path)!r}); "
            "doc = json.loads(p.read_text()); "
            "print(json.dumps({'seen_exp': doc['token']['expiry']})); "
            "doc['token']['access_token'] = 'new-tok'; "
            f"doc['token']['expiry'] = {fresh_exp!r}; "
            "p.write_text(json.dumps(doc)); "
            "print(json.dumps({'command': {'name': 'usage', 'data': {'groups': []}}}))"
        )
        return [sys.executable, "-c", script], dict(os.environ)

    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "accounts": [{"id": "ag-1", "provider": "agy", "home": str(home)}],
        }
    )
    adapter = AgyAdapter(cfg.accounts[0], cfg, command=_fake_cmd, clock=lambda: now)
    orig_read_token = adapter._read_token

    def _spy_read_token() -> Any:
        tok = orig_read_token()
        if threading.current_thread() is t_usage and tok is not None:
            seen_expiries.append(tok.doc["token"].get("expiry"))
            usage_read.set()
        return tok

    monkeypatch.setattr(adapter, "_read_token", _spy_read_token)
    read_results: list[Any] = []
    t_issue = threading.Thread(
        target=lambda: read_results.append(adapter.issue_credential(None))
    )
    t_usage = threading.Thread(target=lambda: read_results.append(adapter.read_usage()))
    t_issue.start()
    t_issue.join(timeout=10.0)
    t_usage.join(timeout=10.0)
    assert len(read_results) == 2
    assert seen_expiries and set(seen_expiries) == {fresh_exp}
    assert json.loads(tok_path.read_text())["token"]["access_token"] == "new-tok"
