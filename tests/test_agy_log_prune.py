"""Tests for bounded `agy` CLI logs in a private account home."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from _reset_credit_helpers import write_script

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec
from cliproxycli.providers import agy as agy_mod

KEEP = 3


def _seed_home(home: Path) -> Path:
    token = home / agy_mod.TOKEN_FILE
    token.parent.mkdir(parents=True, mode=0o700)
    token.write_text(
        json.dumps({"token": {"access_token": "at", "refresh_token": "rt"}}),
        encoding="utf-8",
    )
    token.chmod(0o600)
    return token.parent


def _seed_logs(log_dir: Path) -> None:
    log_dir.mkdir(parents=True)
    old = time.time() - 1000
    for idx in range(6):
        log = log_dir / f"cli-{idx}.log"
        log.write_text("old", encoding="utf-8")
        os.utime(log, (old + idx, old + idx))


def _adapter(tmp_path: Path, home: Path) -> agy_mod.AgyAdapter:
    script = write_script(
        tmp_path / "fake_agy.py",
        """
import os
from pathlib import Path
logs = Path(os.environ["HOME"], ".gemini", "antigravity-cli", "log")
logs.mkdir(exist_ok=True)
(logs / "cli-new.log").write_text("new")
""",
    )
    return agy_mod.AgyAdapter(
        AccountConfig(AccountSpec("agy-1", "agy"), str(home)),
        parse_config({}),
        command=lambda h: ([str(script), *agy_mod.USAGE_ARGS], {"HOME": h}),
        run_timeout_s=10.0,
    )


def test_usage_read_keeps_only_newest_cli_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agy_mod, "KEPT_CLI_LOGS", KEEP, raising=False)
    home = tmp_path / "agy-1"
    cli_dir = _seed_home(home)
    _seed_logs(cli_dir / "log")
    (cli_dir / "log" / "other.log").write_text("other", encoding="utf-8")
    os.utime(cli_dir / "log" / "cli-0.log")

    _adapter(tmp_path, home).read_usage()

    assert {p.name for p in (cli_dir / "log").iterdir()} == {
        "cli-0.log",
        "cli-5.log",
        "cli-new.log",
        "other.log",
    }
    assert (home / agy_mod.TOKEN_FILE).exists()


def test_usage_read_leaves_logs_outside_the_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agy_mod, "KEPT_CLI_LOGS", KEEP, raising=False)
    home = tmp_path / "agy-1"
    cli_dir = _seed_home(home)
    shared = tmp_path / "shared-log"
    _seed_logs(shared)
    (cli_dir / "log").symlink_to(shared)

    _adapter(tmp_path, home).read_usage()

    assert len(list(shared.glob("cli-*.log"))) == 7
