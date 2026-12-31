"""Manual audit of account contributions across restarts."""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from _contribute_helpers import write_claude_login, write_pool_config

from cliproxycli.contribute import Registry


def _history(state: Path) -> list[tuple[str, str, str, float]]:
    audit = state / "contributions.sqlite"
    with closing(sqlite3.connect(f"{audit.as_uri()}?mode=ro", uri=True)) as db:
        return db.execute(
            "select gate_email, provider, account_email, time_utc "
            "from contributions order by record_id"
        ).fetchall()


@pytest.mark.parametrize("offline", [False, True])
def test_add_and_repeated_relogin_preserve_history_on_restart(
    tmp_path: Path, offline: bool
) -> None:
    config = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    state = tmp_path / "intake"
    account = "shared@example.invalid"
    delivered: list[str] = []

    def notify(event: str = "reload") -> None:
        if offline:
            raise ConnectionError("manager unavailable")
        delivered.append(event)

    history = []
    for index, name in enumerate(("alice", "bob", "bob")):
        registry = Registry(config, state, notify, refresh_account=notify)
        pending = state / "accounts" / ".pending-login" / "home"
        write_claude_login(pending, email=account, token=f"FAKE-{index}")
        contributor = f"{name}@example.invalid"
        started = time.time()
        registry.save(contributor, "test.invalid", pending)
        finished = time.time()

        rows = _history(state)
        *_, recorded = rows[-1]
        assert started <= recorded <= finished
        history.append((contributor, "claude", account, recorded))
        assert rows == history

        restarted = Registry(
            config,
            state,
            lambda: delivered.append("reload"),
            refresh_account=delivered.append,
        )
        restarted.recover()
        assert _history(state) == history

    assert delivered == ["reload", "shared", "shared"]
