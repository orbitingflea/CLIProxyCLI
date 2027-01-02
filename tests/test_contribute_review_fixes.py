"""Regression tests for contribution, registry, and daemon refresh edge cases."""

from __future__ import annotations

import errno
import json
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import (
    connect_without_insert,
    make_test_settings,
    running_server,
    scratch_dir,
    unix_request,
    write_claude_login,
    write_codex_auth,
    write_pool_config,
)
from test_contribute_claude import BASE_URL, STATE
from test_daemon_pool import SIGN_KEY, FakeClock, _install_fakes
from test_refresh_account_issues import _pool_cfg, _proxy_token

from cliproxycli.config import load_config, parse_config
from cliproxycli.contribute.claude import ClaudeLogin
from cliproxycli.contribute.claude_home import (
    claude_home_uuid,
    clean_claude_home,
    merge_claude_settings,
)
from cliproxycli.contribute.intake import Intake
from cliproxycli.contribute.registry import Registry
from cliproxycli.contribute.web import Server
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.model import AcquireRequest


def test_management_refresh_updates_cached_proxy_token(
    tmp_path: Path,
) -> None:
    """A refreshed token reaches active proxy leases."""
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_pool_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    fakes = _install_fakes(eng, clock)
    try:
        px_cl = eng.acquire("px", "l-cl-px", AcquireRequest("claude", "long", "px"))
        px_cx = eng.acquire("px", "l-cx-px", AcquireRequest("codex", "long", "px"))
        assert px_cl.ok and px_cl.lease is not None
        assert px_cx.ok and px_cx.lease is not None
        cl_epoch, cx_epoch = px_cl.lease.lease_epoch, px_cx.lease.lease_epoch
        assert _proxy_token(eng, "l-cl-px", cl_epoch) == "real-cl-1-v1"
        assert _proxy_token(eng, "l-cx-px", cx_epoch) == "real-cx-1-v1"

        fakes["cl-1"].token_ver = 2
        fakes["cx-1"].token_ver = 2
        eng.refresh_account("cl-1")
        eng.refresh_account("cx-1")
        assert _proxy_token(eng, "l-cl-px", cl_epoch) == "real-cl-1-v2"
        assert _proxy_token(eng, "l-cx-px", cx_epoch) == "real-cx-1-v2"
    finally:
        eng.close()


def test_recovery_keeps_operator_edits_and_reloads_once_per_registration(
    tmp_path: Path,
) -> None:
    """Recovery keeps moved and renamed homes and never re-adds a removed account."""
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    fail_reg = Registry(
        pool_cfg,
        tmp_path / "intake",
        lambda: (_ for _ in ()).throw(RuntimeError("reload down")),
    )
    pending1 = fail_reg.accounts / ".pending-1/home"
    write_claude_login(pending1, uuid="u-rename", email="alice@example.invalid")
    assert fail_reg.save("g@example.invalid", "test.invalid", pending1) == (
        "restart-failed",
        "alice@example.invalid",
    )
    live_home = fail_reg.accounts / "alice/home"
    assert (live_home / ".credentials.json").is_file()

    # Operator renames the account and moves its home.
    moved = tmp_path / "moved"
    live_home.rename(moved)
    text = pool_cfg.read_text(encoding="utf-8")
    text = text.replace('id = "alice"', 'id = "alice-renamed"')
    text = text.replace(str(live_home), str(moved))
    pool_cfg.write_text(text, encoding="utf-8")
    reloads: list[bool] = []
    rec = Registry(pool_cfg, tmp_path / "intake", lambda: reloads.append(True))
    rec.recover()
    rec.recover()
    assert reloads == [True]
    assert (moved / ".credentials.json").is_file()
    with sqlite3.connect(rec.database) as db:
        assert db.execute("select pool_id, phase from contributions").fetchall() == [
            ("alice", "active")
        ]

    # Operator removes an account after restart-failed -> recovery does not re-add it.
    pending2 = fail_reg.accounts / ".pending-2/home"
    write_claude_login(pending2, uuid="u-removed", email="bob@example.invalid")
    assert fail_reg.save("g@example.invalid", "test.invalid", pending2) == (
        "restart-failed",
        "bob@example.invalid",
    )
    kept = pool_cfg.read_text(encoding="utf-8").split('\n[[accounts]]\nid = "bob"')[0]
    pool_cfg.write_text(kept + "\n", encoding="utf-8")
    rec.recover()
    assert [a.spec.id for a in load_config(pool_cfg).accounts] == ["alice-renamed"]


def test_registry_pending_check_relogin_audit_order_and_test_mode_revalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pending check precedes read, audit precedes adopt, test bounds re-checked."""
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)

    outside = tmp_path / "not-pending"
    write_claude_login(outside, uuid="u-out", email="out@example.invalid")
    outside.chmod(0o755)
    with pytest.raises(ValueError, match="login must be pending"):
        registry.save("g@example.invalid", "test.invalid", outside)
    assert outside.stat().st_mode & 0o777 == 0o755

    wrong_name = registry.accounts / ".pending-bad/other"
    write_codex_auth(wrong_name, account_id="cx-bad")
    with pytest.raises(ValueError, match="login must be pending"):
        registry.save("g@example.invalid", "test.invalid", wrong_name, "codex")

    # Add an account, then inject SQLite insert failure on relogin -> creds untouched.
    p1 = registry.accounts / ".pending-p1/home"
    write_claude_login(p1, uuid="u-1", email="u@example.invalid", token="FAKE-orig")
    assert registry.save("g@example.invalid", "test.invalid", p1)[0] == "active"

    p2 = registry.accounts / ".pending-p2/home"
    write_claude_login(
        p2,
        uuid="u-1",
        email="u@example.invalid",
        token="FAKE-new",
        expires_at=2_500_000_000_000,
    )
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_without_insert)
        with pytest.raises(sqlite3.DatabaseError):
            registry.save("g@example.invalid", "test.invalid", p2)
    stored = json.loads((registry.accounts / "u/home/.credentials.json").read_bytes())
    assert stored["claudeAiOauth"]["accessToken"] == "FAKE-orig-access"

    # Adopt failure (older expiry) rolls back inserted SQLite row.
    p3 = registry.accounts / ".pending-p3/home"
    write_claude_login(
        p3,
        uuid="u-1",
        email="u@example.invalid",
        token="FAKE-older",
        expires_at=1_000_000_000_000,
    )
    with pytest.raises(ValueError, match="expires later"):
        registry.save("g@example.invalid", "test.invalid", p3)
    with sqlite3.connect(registry.database) as db:
        assert db.execute("select count(*) from contributions").fetchone() == (1,)

    # Test-mode re-validates pool config on save after post-startup config edit.
    with scratch_dir("reval-") as name:
        root = Path(name)
        settings = make_test_settings(root)
        intake = Intake(settings)
        try:
            write_pool_config(
                settings.config,
                root / "pool",
                extra=(
                    '[[accounts]]\nid = "esc"\nprovider = "claude"\n'
                    f'home = "{tmp_path}/outside-target"\n'
                ),
            )
            p_esc = intake.registry.accounts / ".pending-esc/home"
            write_claude_login(p_esc, uuid="u-esc", email="esc@example.invalid")
            with pytest.raises(ValueError, match="contribute test scratch"):
                intake.registry.save("g@example.invalid", "test.invalid", p_esc)
        finally:
            intake.close()


def test_claude_home_cleanup_config_path_and_readonly_settings(tmp_path: Path) -> None:
    """clean_claude_home strips clutter, skips .config.json, handles 0400 settings."""
    home = tmp_path / "cl-home"
    write_claude_login(home, uuid="u-cl", email="cl@example.invalid")
    (home / ".config.json").write_text(
        json.dumps({"oauthAccount": {"accountUuid": "legacy-id"}}), encoding="utf-8"
    )
    assert claude_home_uuid(str(home)) == "u-cl"

    sym_home = tmp_path / "sym-home"
    sym_home.symlink_to(home)
    assert claude_home_uuid(str(sym_home)) == "u-cl"

    (home / "settings.json").write_text("{}", encoding="utf-8")
    (home / "settings.json").chmod(0o400)
    merge_claude_settings(home)
    written = (home / "settings.json").stat().st_ino
    merge_claude_settings(home)
    assert (home / "settings.json").stat().st_ino == written

    (home / "projects").mkdir()
    (home / "projects/tmp.jsonl").write_text("noise", encoding="utf-8")
    (home / "stray.log").write_text("noise", encoding="utf-8")
    (home / "stray-link").symlink_to("/etc/hosts")
    clean_claude_home(home)
    assert sorted(p.name for p in home.iterdir()) == [
        ".claude.json",
        ".credentials.json",
        "settings.json",
    ]
    assert home.stat().st_mode & 0o777 == 0o700
    assert (home / ".credentials.json").stat().st_mode & 0o777 == 0o600


def test_socket_stale_recovery_and_active_protection() -> None:
    """Stale socket recovery, active bind protection, and shared form.js asset."""
    with scratch_dir("sock-") as name:
        root = Path(name)
        settings = make_test_settings(root)

        # Stale socket left behind after crash is unlinked and replaced cleanly.
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(settings.socket)
        stale.close()
        assert os.path.lexists(settings.socket)

        with running_server(settings):
            st, page, _ = unix_request(settings.socket, "GET", "/add-account/agy")
            assert st == 200
            assert b"/add-account/form.js" in page and b'data-prefix="agy/"' in page

            # A second server on the same state fails without wiping .pending-*.
            active_pending = settings.state / "accounts/.pending-active"
            active_pending.mkdir(parents=True)
            with pytest.raises(RuntimeError, match="another service"):
                Server(settings)
            assert active_pending.is_dir()

        # Safety: non-socket regular file is never unlinked.
        reg_file = root / "regular.sock"
        reg_file.write_text("keep", encoding="utf-8")
        reg_settings = make_test_settings(root, socket=str(reg_file))
        with pytest.raises(OSError) as reg_exc:
            Server(reg_settings)
        assert reg_exc.value.errno == errno.EADDRINUSE
        assert reg_file.read_text(encoding="utf-8") == "keep"


def test_graceful_shutdown_waits_for_inflight_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with scratch_dir("shut-") as name:
        settings = make_test_settings(Path(name))
        server = Server(settings)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        entered = threading.Event()
        finished = threading.Event()
        orig_issue = server.intake.issue

        def _slow_issue(*args: Any, **kwargs: Any) -> str:
            entered.set()
            time.sleep(0.15)
            try:
                return orig_issue(*args, **kwargs)
            finally:
                finished.set()

        monkeypatch.setattr(server.intake, "issue", _slow_issue)
        req_thread = threading.Thread(
            target=unix_request,
            args=(settings.socket, "GET", "/add-account/claude"),
        )
        req_thread.start()
        assert entered.wait(2.0)
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()
        assert finished.is_set()
        req_thread.join(timeout=5.0)


def test_claude_finish_handles_broken_pipe_cleanly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Early-exiting Claude subprocess returns clean expired/wrong-code result."""
    with scratch_dir("cl-pipe-") as name:
        root = Path(name)
        url = BASE_URL + "&scope=user:profile+user:inference"
        script = root / "exit-fast.py"
        script.write_text(f"print({url!r}, flush=True)\n", encoding="utf-8")
        settings = make_test_settings(root, login_argv=(sys.executable, str(script)))
        intake = Intake(settings)
        try:
            nonce = intake.issue("g@example.invalid", "test.invalid")
            owner = (nonce, "g@example.invalid", "test.invalid", ClaudeLogin)
            login = intake.start(*owner)
            assert login.exited(5)
            with caplog.at_level(logging.ERROR, "cliproxycli.contribute"):
                res = intake.submit(*owner, f"abc#{STATE}")
            assert res == {
                "result": "failed",
                "reason": "Code expired or wrong. Start again.",
            }
            assert not caplog.records
        finally:
            intake.close()


def test_intake_start_close_race_cleans_pending_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing Intake while start() creates a pending home leaves no .pending-* dir."""
    with scratch_dir("race-") as name:
        root = Path(name)
        url = BASE_URL + "&scope=user:profile+user:inference"
        runner = f"import sys; print({url!r}, flush=True); sys.stdin.readline()"
        settings = make_test_settings(root, login_argv=(sys.executable, "-c", runner))
        intake = Intake(settings)
        nonce = intake.issue("g@example.invalid", "test.invalid")
        orig_new_pending = intake.registry.new_pending
        closed_once = False

        def _closing_new_pending() -> Path:
            nonlocal closed_once
            if not closed_once:
                closed_once = True
                intake.close()
            return orig_new_pending()

        monkeypatch.setattr(intake.registry, "new_pending", _closing_new_pending)
        try:
            with pytest.raises(RuntimeError, match="login unavailable"):
                intake.start(nonce, "g@example.invalid", "test.invalid", ClaudeLogin)
            assert list(intake.registry.accounts.glob(".pending-*")) == []
        finally:
            intake.close()


def test_claude_login_popen_failure_cleans_browser_fifo_and_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Popen failure in ClaudeLogin closes its FIFO fd and removes helper files."""
    home = tmp_path / "pending/home"
    pipe = home / "browser.pipe"
    settings = make_test_settings(tmp_path)

    def _fail_popen(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", _fail_popen)
    with pytest.raises(OSError, match="spawn failed"):
        ClaudeLogin(settings, home)

    assert not (home / "browser").exists()
    assert not pipe.exists()
    open_targets: list[str] = []
    for fd_entry in Path("/proc/self/fd").iterdir():
        try:
            open_targets.append(os.readlink(fd_entry).removesuffix(" (deleted)"))
        except OSError:
            continue
    assert str(pipe) not in open_targets
