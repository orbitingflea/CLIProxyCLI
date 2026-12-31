"""Regression tests for provider login-change cache resets and guarded file reads."""

from __future__ import annotations

import json
import os
import time
import tracemalloc
from pathlib import Path

import pytest
from _reset_credit_helpers import (
    NOW,
    claude_balance,
    seed_codex_home,
    write_claude_creds,
    write_script,
)

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.files import read_regular_file
from cliproxycli.model import AccountSpec
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.claude_credits import ClaudeResetCreditsService
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.reset_claims import ResetClaims


def _write_agy_token(
    home: Path,
    *,
    access: str,
    refresh: str,
    email: str | None = None,
    mode: int = 0o600,
) -> Path:
    tok = home / AGY_TOKEN_FILE
    tok.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    doc: dict[str, object] = {
        "token": {
            "access_token": access,
            "refresh_token": refresh,
            "expiry": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 3600.0)),
        },
        "auth_method": "consumer",
    }
    if email is not None:
        doc["id_token_email"] = email
    tok.write_text(json.dumps(doc), encoding="utf-8")
    tok.chmod(mode)
    return tok


def _write_claude_login(
    home: Path,
    *,
    access_token: str,
    org: str,
    account_uuid: str,
    email: str,
) -> None:
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_claude_creds(home, access_token=access_token, expires_at_s=NOW + 3600.0)
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "organizationUuid": org,
                    "accountUuid": account_uuid,
                    "emailAddress": email,
                }
            }
        ),
        encoding="utf-8",
    )


def _load_claude_credits(
    adapter: ClaudeAdapter, state_dir: Path, grant_id: str
) -> None:
    def send(
        _acct: str, _url: str, _token: str, _body: str | None, _begin_by: float
    ) -> tuple[int, str]:
        return 200, claude_balance([grant_id])

    svc = ClaudeResetCreditsService(send, lambda: NOW, ResetClaims(str(state_dir)))
    login = adapter.read_credit_credentials()
    assert svc.read_credits(login, NOW, force=True) is True


def test_agy_login_change_clears_last_usage_disabled_groups(tmp_path: Path) -> None:
    cfg = parse_config({})
    home = tmp_path / "ag-home"
    _write_agy_token(
        home,
        access="at-login-a",
        refresh="fake-agy-rt-login-a",
        email="alice@test.invalid",
    )
    fail_flag = tmp_path / "fail_usage"
    usage_script = write_script(
        tmp_path / "fake_agy_usage.py",
        f"""
import json, pathlib, sys
if pathlib.Path({str(fail_flag)!r}).exists():
    sys.exit(1)
data = {{
    "current_tier": {{"name": "Pro"}},
    "groups": [
        {{
            "name": "Claude",
            "buckets": [
                {{
                    "id": "claude-5h",
                    "window": "5h",
                    "remaining_fraction": 0.0,
                    "reset_time": None,
                    "disabled": True,
                }},
                {{
                    "id": "claude-weekly",
                    "window": "weekly",
                    "remaining_fraction": 0.0,
                    "reset_time": None,
                    "disabled": True,
                }},
            ],
        }},
        {{
            "name": "Gemini",
            "buckets": [
                {{
                    "id": "gemini-5h",
                    "window": "5h",
                    "remaining_fraction": 0.9,
                    "reset_time": None,
                }},
            ],
        }},
    ],
}}
print(json.dumps({{"command": {{"name": "usage", "data": data}}}}))
""",
    )
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        cfg,
        command=lambda h: ([str(usage_script)], {"HOME": h}),
        clock=lambda: NOW,
    )

    assert adapter.read_usage().health == "healthy"
    assert adapter.group_disabled("claude") is True
    assert adapter.group_disabled("gemini") is False

    adapter.issue_credential()
    assert adapter.group_disabled("claude") is True

    _write_agy_token(
        home,
        access="at-login-b",
        refresh="fake-agy-rt-login-b",
        email="bob@test.invalid",
    )
    adapter.issue_credential()
    assert adapter.metadata().email == "bob@test.invalid"
    assert adapter.group_disabled("claude") is False

    assert adapter.read_usage().health == "healthy"
    assert adapter.group_disabled("claude") is True

    _write_agy_token(
        home,
        access="at-login-c",
        refresh="fake-agy-rt-login-c",
        email="carol@test.invalid",
    )
    fail_flag.write_text("1", encoding="utf-8")
    assert adapter.read_usage().health == "unknown"
    assert adapter.metadata().email == "carol@test.invalid"
    assert adapter.group_disabled("claude") is False


def test_agy_read_token_checks_permissions_on_opened_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "ag-perm"
    tok_path = _write_agy_token(
        home,
        access="at-from-unsafe-file",
        refresh="fake-agy-rt-unsafe",
        email="unsafe@test.invalid",
        mode=0o644,
    )
    safe_replacement = tmp_path / "safe-replacement"
    safe_replacement.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at-from-safe-file",
                    "refresh_token": "fake-agy-rt-safe",
                    "expiry": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 3600.0)
                    ),
                },
                "id_token_email": "safe@test.invalid",
            }
        ),
        encoding="utf-8",
    )
    safe_replacement.chmod(0o600)

    real_open = os.open
    swapped: list[bool] = []

    def swap_after_open(path: str | bytes | os.PathLike[str], flags: int, *args):
        fd = real_open(path, flags, *args)
        if not swapped and os.fspath(path) == str(tok_path):
            swapped.append(True)
            os.replace(safe_replacement, tok_path)
        return fd

    monkeypatch.setattr(os, "open", swap_after_open)
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        parse_config({}),
        clock=lambda: NOW,
    )

    with pytest.raises(ValueError, match="mode"):
        adapter._read_token()
    assert swapped == [True]

    loaded = adapter._read_token()
    assert loaded is not None
    assert loaded.access == "at-from-safe-file"


@pytest.fixture
def codex_adapter(tmp_path: Path) -> CodexAdapter:
    home = tmp_path / "cx"
    seed_codex_home(home)
    return CodexAdapter(
        AccountConfig(AccountSpec("cx", "codex"), str(home)),
        parse_config({}),
        clock=lambda: NOW,
    )


def test_installation_id_replaces_symlink(
    tmp_path: Path, codex_adapter: CodexAdapter
) -> None:
    target = tmp_path / "outside.txt"
    original = "00000000-0000-4000-8000-000000000000"
    target.write_text(original, encoding="ascii")
    id_path = Path(codex_adapter.home) / "installation_id"
    id_path.symlink_to(target)

    ids = codex_adapter.issue_credential().machine_ids
    assert ids["codex_installation_id"] != original
    assert not id_path.is_symlink()
    assert id_path.read_text(encoding="ascii") == ids["codex_installation_id"]
    assert target.read_text(encoding="ascii") == original


def test_installation_id_reader_bounds_memory_on_large_sparse_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codex_adapter: CodexAdapter
) -> None:
    id_path = Path(codex_adapter.home) / "installation_id"
    with open(id_path, "wb") as stream:
        stream.truncate(32 * 1024 * 1024)

    tracemalloc.start()
    try:
        ids = codex_adapter.issue_credential().machine_ids
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 1024 * 1024
    new_id = ids["codex_installation_id"]
    assert id_path.read_text(encoding="ascii") == new_id
    assert len(new_id) == 36

    padded_128 = new_id + " " * (128 - len(new_id))
    id_path.write_text(padded_128, encoding="ascii")
    assert codex_adapter.issue_credential().machine_ids == {
        "codex_installation_id": new_id
    }

    padded_129 = new_id + " " * (129 - len(new_id))
    id_path.write_text(padded_129, encoding="ascii")
    replaced = codex_adapter.issue_credential().machine_ids
    assert replaced["codex_installation_id"] != new_id

    growing = tmp_path / "growing"
    growing.write_bytes(b"x" * 256)
    real_fstat = os.fstat

    class _ZeroSizeStat:
        def __init__(self, inner: os.stat_result) -> None:
            self.st_mode = inner.st_mode
            self.st_size = 0

    monkeypatch.setattr(os, "fstat", lambda fd: _ZeroSizeStat(real_fstat(fd)))
    with pytest.raises(ValueError, match="exceeds 128 bytes"):
        read_regular_file(growing, max_bytes=128)


def test_claude_login_change_clears_cached_reset_credits(tmp_path: Path) -> None:
    cfg = parse_config({})
    claims_path = tmp_path / "claims.sqlite"
    home = tmp_path / "cl-home"
    _write_claude_login(
        home,
        access_token="at-a",
        org="org-a",
        account_uuid="uid-a",
        email="alice@example.test",
    )
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(home)),
        cfg,
        command=lambda h: (["/bin/false"], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
    )

    adapter.issue_credential()
    _load_claude_credits(adapter, claims_path, "grant-a")
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("alice@example.test", "org-a")
    assert meta.reset_credits is not None
    assert meta.reset_credits.next_credit_id == "grant-a"

    _write_claude_login(
        home,
        access_token="at-a-rotated",
        org="org-a",
        account_uuid="uid-a",
        email="alice-new@example.test",
    )
    adapter.issue_credential()
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("alice-new@example.test", "org-a")
    assert meta.reset_credits is not None
    assert meta.reset_credits.next_credit_id == "grant-a"

    _write_claude_login(
        home,
        access_token="at-b",
        org="org-b",
        account_uuid="uid-b",
        email="bob@example.test",
    )
    adapter.issue_credential()
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("bob@example.test", "org-b")
    assert meta.reset_credits is None

    _load_claude_credits(adapter, claims_path, "grant-b")
    credits_b = adapter.metadata().reset_credits
    assert credits_b is not None
    assert credits_b.next_credit_id == "grant-b"

    _write_claude_login(
        home,
        access_token="at-c",
        org="org-c",
        account_uuid="uid-c",
        email="carol@example.test",
    )
    assert adapter.read_usage().health == "unknown"
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("carol@example.test", "org-c")
    assert meta.reset_credits is None


def test_claude_credit_first_and_credit_switch_stay_aligned_with_metadata(
    tmp_path: Path,
) -> None:
    cfg = parse_config({})
    claims_path = tmp_path / "claims.sqlite"
    home = tmp_path / "cl-credit-first"
    _write_claude_login(
        home,
        access_token="at-a",
        org="org-a",
        account_uuid="uid-a",
        email="alice@example.test",
    )
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(home)),
        cfg,
        command=lambda h: (["/bin/false"], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
    )

    _load_claude_credits(adapter, claims_path, "grant-a")
    credits_a = adapter.metadata().reset_credits
    assert credits_a is not None
    assert credits_a.next_credit_id == "grant-a"

    _write_claude_login(
        home,
        access_token="at-b",
        org="org-b",
        account_uuid="uid-b",
        email="bob@example.test",
    )
    adapter.issue_credential()
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("bob@example.test", "org-b")
    assert meta.reset_credits is None

    _write_claude_login(
        home,
        access_token="at-c",
        org="org-c",
        account_uuid="uid-c",
        email="carol@example.test",
    )
    _load_claude_credits(adapter, claims_path, "grant-c")
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("carol@example.test", "org-c")
    assert meta.reset_credits is not None
    assert meta.reset_credits.next_credit_id == "grant-c"

    adapter.issue_credential()
    meta = adapter.metadata()
    assert (meta.email, meta.org) == ("carol@example.test", "org-c")
    assert meta.reset_credits is not None
    assert meta.reset_credits.next_credit_id == "grant-c"

    (home / ".claude.json").write_text("{corrupt", encoding="utf-8")
    adapter.issue_credential()
    assert adapter.metadata().reset_credits is None
