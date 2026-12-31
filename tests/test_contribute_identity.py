"""Which configured home a repeated login matches, and what it may change there."""

from __future__ import annotations

import fcntl
import json
import sqlite3
from pathlib import Path

import pytest
from _contribute_helpers import (
    codex_auth_doc,
    write_agy_token,
    write_claude_login,
    write_codex_auth,
    write_pool_config,
)

from cliproxycli.config import load_config
from cliproxycli.contribute.claude_home import CLAUDE_SETTINGS_POLICY
from cliproxycli.contribute.common import AccountIdentity
from cliproxycli.contribute.registry import PROVIDER_HANDLERS, Registry
from cliproxycli.model import Provider
from cliproxycli.providers.agy import TOKEN_FILE
from cliproxycli.providers.base import token_hash

WRITERS = {
    "claude": write_claude_login,
    "codex": write_codex_auth,
    "agy": write_agy_token,
}
GATE = ("gate@example.invalid", "test.invalid")


def _registry(root: Path, *, home: Path | None = None, **options: str) -> Registry:
    config = root / "config.toml"
    if home is not None:
        fields = {"id": "old", "provider": "claude", "home": str(home), **options}
        lines = "".join(f"{k} = {json.dumps(v)}\n" for k, v in fields.items())
        write_pool_config(config, root / "pool", extra="[[accounts]]\n" + lines)
    elif not config.exists():
        write_pool_config(config, root / "pool")
    return Registry(config, root / "intake", lambda: None)


def _pending(registry: Registry) -> Path:
    return registry.new_pending() / "home"


def _accounts(registry: Registry) -> dict[str, str]:
    return {a.spec.id: a.home for a in load_config(registry.config).accounts}


@pytest.mark.parametrize(
    ("provider", "part"),
    [
        ("claude", ""),
        ("claude", ".claude.json"),
        ("claude", ".credentials.json"),
        ("codex", ""),
        ("codex", "auth.json"),
        ("agy", ""),
        ("agy", ".gemini"),
        ("agy", TOKEN_FILE),
    ],
)
def test_login_for_a_linked_home_is_refused_without_a_duplicate(
    tmp_path: Path, provider: Provider, part: str
) -> None:
    home, target = tmp_path / "configured", tmp_path / "target"
    WRITERS[provider](home if part else target)
    if part:
        (home / part).rename(target)
    (home / part).symlink_to(target)
    registry = _registry(tmp_path, home=home, provider=provider)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    pending = _pending(registry)
    WRITERS[provider](pending, token="FAKE-new")
    with pytest.raises((OSError, ValueError), match=r"symlink|symbolic link"):
        registry.save(*GATE, pending, provider)

    assert _accounts(registry) == {"old": str(home)}
    assert (home / part).is_symlink()
    changed = {p for p, raw in before.items() if p.read_bytes() != raw}
    assert not {p for p in changed if registry.state not in p.parents}


@pytest.mark.parametrize("case", ["reused id", "linked home", "moved state"])
@pytest.mark.parametrize("legacy", [False, True])
def test_login_is_refused_when_history_has_the_id_with_another_home(
    tmp_path: Path, case: str, legacy: bool
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    registry = _registry(root)
    first = _pending(registry)
    write_claude_login(first)
    registry.save(*GATE, first)
    if legacy:
        with sqlite3.connect(registry.database) as db:
            db.execute("alter table contributions drop column home")
    home, moved = registry.accounts / "fake/home", tmp_path / "moved"
    (home / ".claude.json").unlink()
    if case == "reused id":
        moved.mkdir()
        (moved / ".credentials.json").write_text("{}")
        registry = _registry(root, home=moved, id="fake")
    elif case == "linked home":
        home.rename(moved)
        home.symlink_to(moved)
        registry = _registry(root)
    else:
        root.rename(moved)
        config = moved / "config.toml"
        config.write_text(config.read_text().replace(str(root), str(moved)))
        registry = _registry(moved)
    accounts = _accounts(registry)
    credentials = Path(accounts["fake"]) / ".credentials.json"
    before = credentials.read_bytes()

    again = _pending(registry)
    write_claude_login(again, token="FAKE-new")
    if legacy and case == "moved state":
        assert registry.save(*GATE, again)[0] == "relogin"
        assert b"FAKE-new-access" in credentials.read_bytes()
    else:
        with pytest.raises(ValueError, match="account fake may be this login"):
            registry.save(*GATE, again)
        assert credentials.read_bytes() == before
    assert _accounts(registry) == accounts


def test_old_history_of_a_custom_home_never_adds_a_duplicate(tmp_path: Path) -> None:
    home = tmp_path / "custom"
    write_claude_login(home)
    registry = _registry(tmp_path, home=home)
    pending = _pending(registry)
    write_claude_login(pending)
    assert registry.save(*GATE, pending)[0] == "relogin"
    with sqlite3.connect(registry.database) as db:
        db.execute("alter table contributions drop column home")
    registry = _registry(tmp_path)
    (home / ".claude.json").unlink()

    pending = _pending(registry)
    write_claude_login(pending, token="FAKE-new")
    with pytest.raises(ValueError, match="account old may be this login"):
        registry.save(*GATE, pending)
    assert _accounts(registry) == {"old": str(home)}
    with sqlite3.connect(registry.database) as db:
        assert db.execute("select home from contributions").fetchall() == [("",)]


def test_newest_usable_history_of_a_home_identifies_it(tmp_path: Path) -> None:
    home = tmp_path / "custom"
    home.mkdir()
    registry = _registry(tmp_path, home=home)
    rows = (
        ("before", "active", "claude", home),
        ("me", "active", "claude", home),
        ("not saved", "failed", "claude", home),
        ("not saved", "relogin-adopting", "claude", home),
        ("other provider", "active", "codex", home),
        ("other home", "active", "claude", tmp_path),
    )
    with sqlite3.connect(registry.database) as db:
        db.executemany(
            "insert into contributions (pool_id, time_utc, site_host, gate_email, "
            "account_email, plan_tier, account_uuid, phase, provider, home) "
            "values ('old', 0, '', '', '', '', ?, ?, ?, ?)",
            [(*row, str(path)) for *row, path in rows],
        )
    handler, config = PROVIDER_HANDLERS["claude"], load_config(registry.config)
    for uuid, _, _, _ in rows:
        found = registry._find_existing(
            config, handler, AccountIdentity("claude", uuid, "", "", "")
        )
        assert (found is not None) == (uuid == "me"), uuid


def test_history_of_the_same_home_wins_over_a_reused_id(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    first = _pending(registry)
    write_claude_login(first)
    registry.save(*GATE, first)
    home = registry.accounts / "fake/home"
    (home / ".claude.json").unlink()
    other = tmp_path / "other"
    other.mkdir()
    fields = [("fake", other), ("renamed", home)]
    write_pool_config(
        registry.config,
        tmp_path / "pool",
        extra="".join(
            f'[[accounts]]\nid = "{i}"\nprovider = "claude"\nhome = "{h}"\n'
            for i, h in fields
        ),
    )

    again = _pending(registry)
    write_claude_login(again, token="FAKE-new")
    assert registry.save(*GATE, again)[0] == "relogin"
    assert list(other.iterdir()) == []
    assert b"FAKE-new-access" in (home / ".credentials.json").read_bytes()


@pytest.mark.parametrize(
    "old_schema",
    [
        "",
        "alter table contributions drop column home",
        "update contributions set home = ''",
    ],
)
def test_audit_history_identifies_a_home_that_lost_its_login(
    tmp_path: Path, old_schema: str
) -> None:
    registry = _registry(tmp_path)
    first = _pending(registry)
    write_claude_login(first)
    registry.save(*GATE, first)
    if old_schema:
        with sqlite3.connect(registry.database) as db:
            db.execute(old_schema)
        registry = _registry(tmp_path)

    live = registry.accounts / "fake/home"
    (live / ".claude.json").unlink()
    again = _pending(registry)
    write_claude_login(again, token="FAKE-new")
    assert registry.save(*GATE, again)[0] == "relogin"
    assert list(_accounts(registry)) == ["fake"]
    assert b"FAKE-new-access" in (live / ".credentials.json").read_bytes()


@pytest.mark.parametrize(("user", "accounts"), [("a", 1), ("b", 2)])
def test_history_that_names_only_the_workspace_is_matched_by_email(
    tmp_path: Path, user: str, accounts: int
) -> None:
    registry = _registry(tmp_path)
    first = _pending(registry)
    write_codex_auth(first, email="a@example.invalid", user_id="a")
    registry.save(*GATE, first, "codex")
    with sqlite3.connect(registry.database) as db:
        older = token_hash(codex_auth_doc()["tokens"]["account_id"])
        db.execute("update contributions set account_uuid = ?", (older,))
    [home] = _accounts(registry).values()
    (Path(home) / "auth.json").unlink()

    again = _pending(registry)
    write_codex_auth(again, email=f"{user}@example.invalid", user_id=user)
    registry.save(*GATE, again, "codex")
    assert len(_accounts(registry)) == accounts
    assert (Path(home) / "auth.json").exists() == (accounts == 1)


def test_account_with_the_login_wins_over_history(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    first = _pending(registry)
    write_codex_auth(first, email="a@example.invalid")
    registry.save(*GATE, first, "codex")
    [lost] = _accounts(registry).values()
    live = tmp_path / "live"
    (Path(lost) / "auth.json").unlink()
    write_codex_auth(live)
    with registry.config.open("a", encoding="utf-8") as config:
        config.write(
            f'[[accounts]]\nid = "live"\nprovider = "codex"\nhome = "{live}"\n'
        )

    again = _pending(registry)
    write_codex_auth(again, email="a@example.invalid", token="FAKE-new")
    assert registry.save(*GATE, again, "codex")[0] == "relogin"
    assert not (Path(lost) / "auth.json").exists()
    assert "FAKE-new-refresh" in (live / "auth.json").read_text(encoding="utf-8")


def test_claude_relogin_enforces_settings_policy(tmp_path: Path) -> None:
    home = tmp_path / "custom"
    write_claude_login(home)
    settings = home / "settings.json"
    settings.write_text(json.dumps({"disableRemoteControl": False, "theme": "dark"}))
    registry = _registry(tmp_path, home=home)

    pending = _pending(registry)
    write_claude_login(pending, token="FAKE-new")
    assert registry.save(*GATE, pending)[0] == "relogin"
    assert json.loads(settings.read_bytes()) == {
        **CLAUDE_SETTINGS_POLICY,
        "theme": "dark",
        "env": {"DISABLE_TELEMETRY": "1"},
    }

    settings.write_text('{"theme": NaN}')
    credentials = (home / ".credentials.json").read_bytes()
    pending = _pending(registry)
    write_claude_login(pending, token="FAKE-newer")
    with pytest.raises(ValueError, match="Claude settings unavailable"):
        registry.save(*GATE, pending)
    assert (home / ".credentials.json").read_bytes() == credentials


def test_daemon_is_notified_after_the_config_lock_is_released(tmp_path: Path) -> None:
    calls: list[str] = []
    registry = _registry(tmp_path)

    def notified(name: str) -> None:
        with open(f"{registry.config}.contribute.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(name)

    registry.reload_pool = lambda: notified("reload")
    registry.refresh_account = notified
    for phase in ("active", "relogin"):
        pending = _pending(registry)
        write_claude_login(pending)
        assert registry.save(*GATE, pending)[0] == phase
    assert calls == ["reload", "fake"]
