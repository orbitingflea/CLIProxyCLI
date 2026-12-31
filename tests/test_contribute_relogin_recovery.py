"""Interrupted logins, audit history and daemon notifications."""

import fcntl
import json
import multiprocessing
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from _contribute_helpers import write_claude_login, write_pool_config

from cliproxycli.contribute import Registry
from cliproxycli.contribute import registry as registry_module


def _registry(root: Path, refreshes: list[str]) -> Registry:
    config = root / "config.toml"
    if not config.exists():
        write_pool_config(config, root / "pool")
    return Registry(
        config, root / "intake", lambda: None, refresh_account=refreshes.append
    )


def _add(registry: Registry) -> Path:
    pending = registry.accounts / ".pending-first/home"
    write_claude_login(pending)
    assert (
        registry.save("first@example.invalid", "test.invalid", pending)[0] == "active"
    )
    return registry.accounts / "fake/home"


def _history(registry: Registry) -> list[tuple[str, str]]:
    with sqlite3.connect(registry.database) as db:
        return db.execute(
            "select gate_email, phase from contributions order by record_id"
        ).fetchall()


def test_audit_reader_during_relogin_does_not_interrupt_refresh(tmp_path: Path) -> None:
    calls: list[str] = []
    registry = _registry(tmp_path, calls)
    live = _add(registry)
    pending = registry.accounts / ".pending-second/home"
    write_claude_login(pending, token="FAKE-new", email="updated@example.invalid")
    write = registry_module.atomic_write_bytes

    def audit_after_write(path: Path, content: bytes, *, fsync: bool) -> None:
        write(path, content, fsync=fsync)
        if path == live / ".credentials.json":
            reader.execute("begin")
            reader.execute("select phase from contributions").fetchall()

    uri = f"{registry.database.as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as reader:
        with patch.object(registry_module, "atomic_write_bytes", audit_after_write):
            phase, _ = registry.save("second@example.invalid", "test.invalid", pending)
        assert reader.in_transaction
        assert phase == "relogin"

    assert b"FAKE-new-access" in (live / ".credentials.json").read_bytes()
    assert b"updated@example.invalid" in (live / ".claude.json").read_bytes()
    _registry(tmp_path, calls).recover()
    assert calls == ["fake"]
    assert _history(registry)[-1] == ("second@example.invalid", "relogin")


@pytest.mark.parametrize("offline", [False, True])
def test_claude_metadata_failure_keeps_audit_and_refreshes_after_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    calls: list[str] = []
    registry = _registry(tmp_path, calls)
    live = _add(registry)
    metadata = live / ".claude.json"
    original = metadata.read_bytes()
    pending = registry.accounts / ".pending-second/home"
    write_claude_login(pending, token="FAKE-new", email="updated@example.invalid")

    def refresh(pool_id: str) -> None:
        with (live.parent / "home.run.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(pool_id)
        if offline:
            raise ConnectionError("unavailable")

    registry.refresh_account = refresh
    write = registry_module.atomic_write_bytes

    def deny_metadata(path: Path, content: bytes, *, fsync: bool) -> None:
        if path == metadata:
            raise PermissionError("metadata")
        write(path, content, fsync=fsync)

    with monkeypatch.context() as patch:
        patch.setattr(registry_module, "atomic_write_bytes", deny_metadata)
        with pytest.raises(PermissionError, match="metadata"):
            registry.save("second@example.invalid", "test.invalid", pending)

    assert b"FAKE-new-access" in (live / ".credentials.json").read_bytes()
    assert metadata.read_bytes() == original
    assert calls == ["fake"]
    assert _history(registry) == [
        ("first@example.invalid", "active"),
        ("second@example.invalid", "refresh-failed" if offline else "relogin"),
    ]
    restarted = _registry(tmp_path, calls)
    restarted.recover()
    restarted.recover()
    assert calls == ["fake"] * (2 if offline else 1)
    assert metadata.read_bytes() == original
    assert _history(restarted)[-1] == ("second@example.invalid", "relogin")
    retry = restarted.accounts / ".pending-retry/home"
    write_claude_login(retry, token="FAKE-retry", email="updated@example.invalid")
    assert (
        restarted.save("retry@example.invalid", "test.invalid", retry)[0] == "relogin"
    )
    assert b"FAKE-retry-access" in (live / ".credentials.json").read_bytes()
    assert json.loads(metadata.read_bytes())["oauthAccount"]["emailAddress"] == (
        "updated@example.invalid"
    )


@pytest.mark.parametrize("linked", [False, True])
def test_restart_discards_only_unconfigured_pending_logins(
    tmp_path: Path, linked: bool
) -> None:
    registry = _registry(tmp_path, [])
    home = registry.new_pending() / "home"
    write_claude_login(home)
    abandoned = registry.new_pending()
    write_claude_login(abandoned / "home")
    configured = home
    if linked:
        configured = tmp_path / "alias"
        configured.symlink_to(home, target_is_directory=True)
    with registry.config.open("a") as config:
        config.write(
            '\n[[accounts]]\nid = "other"\nprovider = "claude"\n'
            f'home = "{configured}"\n'
        )
    _registry(tmp_path, []).recover()
    assert (home / ".credentials.json").is_file()
    assert not abandoned.exists()


def _stop_during_relogin(root: Path, after_install: bool) -> None:
    registry = _registry(root, [])
    write = registry_module.atomic_write_bytes

    def stop(path: Path, raw: bytes, *, fsync: bool) -> None:
        if path.name == (".claude.json" if after_install else ".credentials.json"):
            os._exit(8)
        write(path, raw, fsync=fsync)

    pending = registry.new_pending() / "home"
    write_claude_login(pending, token="FAKE-next", email="next@example.invalid")
    with patch.object(registry_module, "atomic_write_bytes", stop):
        registry.save("next@example.invalid", "test.invalid", pending)


@pytest.mark.parametrize("after_install", [False, True])
def test_process_exit_replays_only_committed_notification(
    tmp_path: Path, after_install: bool
) -> None:
    calls: list[str] = []
    registry = _registry(tmp_path, calls)
    live = _add(registry)
    original = (live / ".claude.json").read_bytes()
    child = multiprocessing.get_context("spawn").Process(
        target=_stop_during_relogin, args=(tmp_path, after_install)
    )
    child.start()
    child.join(10)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 8
    assert list(registry.accounts.glob(".pending-*"))
    restarted = _registry(tmp_path, calls)
    restarted.recover()
    restarted.recover()
    assert not list(registry.accounts.glob(".pending-*"))
    assert (live / ".claude.json").read_bytes() == original
    expected = b"FAKE-next-access" if after_install else b"FAKE-login-access"
    assert expected in (live / ".credentials.json").read_bytes()
    assert calls == (["fake"] if after_install else [])
    assert _history(registry)[-1] == (
        "next@example.invalid",
        "relogin" if after_install else "failed",
    )
