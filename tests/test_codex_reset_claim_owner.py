"""Regression tests for Codex reset-claim owner stability across token refreshes."""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

import pytest
from _contribute_helpers import codex_jwt, write_codex_auth
from _reset_credit_helpers import (
    NOW,
    codex_command,
    codex_credit,
    codex_state,
    seed_codex_home,
)

from cliproxycli.config import parse_config
from cliproxycli.providers import codex
from cliproxycli.providers.base import run_lock, token_hash
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.reset_claims import ResetClaims


def _codex_adapter(tmp_path: Path, *modes: str) -> CodexAdapter:
    offered = [codex_credit(f"c{i}", NOW + 1e6) for i in range(1, 5)]
    cmd = codex_command(tmp_path, offered, *(modes or ("lost_reset",) * 4))
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "accounts": [{"id": "cx-1", "provider": "codex"}],
        }
    )
    return CodexAdapter(
        cfg.accounts[0],
        cfg,
        command=cmd,
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )


def test_issuance_preserves_newer_login_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = _codex_adapter(tmp_path)
    write_codex_auth(Path(adapter.home), email="old@example.test")

    @contextmanager
    def switch_login_on_unlock(home: str) -> Generator[int, None, None]:
        with run_lock(home) as fd:
            yield fd
        monkeypatch.setattr(codex, "run_lock", run_lock)
        seed_codex_home(Path(home))
        assert adapter.read_usage().health == "healthy"

    monkeypatch.setattr(codex, "run_lock", switch_login_on_unlock)
    assert adapter.issue_credential().email == "old@example.test"
    meta = adapter.metadata()
    assert meta.email == "cx@example.test"
    assert meta.plan == "pro"
    assert meta.reset_credits is not None
    assert meta.reset_credits.available_count == 4


def _write_tokens(home: Path, tokens: Mapping[str, object]) -> None:
    (home / "auth.json").write_text(json.dumps({"tokens": tokens}), encoding="utf-8")


@pytest.mark.parametrize(
    ("initial_tokens", "refreshed_tokens"),
    [
        (
            {
                "access_token": codex_jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_account_id": "acct-1",
                            "chatgpt_user_id": "user-a",
                        }
                    }
                )
            },
            {
                "access_token": codex_jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_account_id": "acct-1",
                        }
                    }
                )
            },
        ),
        (
            {
                "account_id": "acct-1",
                "access_token": codex_jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_user_id": "user-a",
                        }
                    }
                ),
            },
            {
                "account_id": "acct-1",
                "access_token": codex_jwt({}),
            },
        ),
        (
            {
                "account_id": "acct-1",
                "id_token": codex_jwt(
                    {
                        "https://api.openai.com/auth": {
                            "chatgpt_user_id": "user-a",
                        }
                    }
                ),
                "access_token": codex_jwt({}),
            },
            {
                "account_id": "acct-1",
                "id_token": codex_jwt({}),
                "access_token": codex_jwt({}),
            },
        ),
    ],
)
def test_unconfirmed_member_reset_blocks_after_refresh_omits_member_id(
    tmp_path: Path,
    initial_tokens: dict[str, object],
    refreshed_tokens: dict[str, object],
) -> None:
    adapter = _codex_adapter(tmp_path)
    claims = ResetClaims(str(tmp_path / "state"))

    _write_tokens(Path(adapter.home), initial_tokens)
    first = adapter.consume_reset_credit(claims)
    assert not first.ok and first.error == "unconfirmed"

    _write_tokens(Path(adapter.home), refreshed_tokens)
    second = adapter.consume_reset_credit(claims)
    assert not second.ok and second.error == "unconfirmed"
    assert len(codex_state(tmp_path)["consume_calls"]) == 1


def test_workspace_click_does_not_clear_another_members_undelivered_reset(
    tmp_path: Path,
) -> None:
    adapter = _codex_adapter(tmp_path, "reset", "reset")
    claims = ResetClaims(str(tmp_path / "state"))
    member_tokens = {
        "access_token": codex_jwt(
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": "acct-1",
                    "chatgpt_user_id": "user-a",
                }
            }
        )
    }
    workspace_tokens = {
        "access_token": codex_jwt(
            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
        )
    }

    _write_tokens(Path(adapter.home), member_tokens)
    first = adapter.consume_reset_credit(claims)
    assert first.ok and first.outcome == "reset"
    assert first.request_id is not None
    assert first.used_by == adapter.credit_owner()

    _write_tokens(Path(adapter.home), workspace_tokens)
    held = adapter.consume_reset_credit(claims)
    assert not held.ok and held.error == "unconfirmed"
    assert held.request_id is None
    assert len(codex_state(tmp_path)["consume_calls"]) == 1

    _write_tokens(Path(adapter.home), member_tokens)
    again = adapter.consume_reset_credit(claims)
    assert again.ok and again.outcome == "already_redeemed"
    assert again.request_id == first.request_id
    assert len(codex_state(tmp_path)["consume_calls"]) == 1

    claims.heard(first.request_id)
    third = adapter.consume_reset_credit(claims)
    assert third.ok and third.outcome == "reset"
    assert len(codex_state(tmp_path)["consume_calls"]) == 2


def test_workspace_reset_still_blocks_when_refresh_adds_member_id(
    tmp_path: Path,
) -> None:
    adapter = _codex_adapter(tmp_path)
    claims = ResetClaims(str(tmp_path / "state"))

    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
            )
        },
    )
    assert adapter.consume_reset_credit(claims).error == "unconfirmed"

    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "acct-1",
                        "chatgpt_user_id": "user-a",
                    }
                }
            )
        },
    )
    assert adapter.consume_reset_credit(claims).error == "unconfirmed"
    assert len(codex_state(tmp_path)["consume_calls"]) == 1


@pytest.mark.parametrize("known", ["open", "used"])
def test_legacy_member_only_record_still_blocks_same_member(
    tmp_path: Path, known: str
) -> None:
    adapter = _codex_adapter(tmp_path)
    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "acct-1",
                        "chatgpt_user_id": "user-a",
                    }
                }
            )
        },
    )
    record = tmp_path / "state" / "reset-claims"
    record.write_text(
        f"r-legacy\tcodex:{token_hash('acct-1/user-a')}\t{known}\n",
        encoding="utf-8",
    )
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert (held.error, held.outcome, held.request_id) == (
        ("unconfirmed", None, None)
        if known == "open"
        else (None, "already_redeemed", "r-legacy")
    )
    assert codex_state(tmp_path)["consume_calls"] == []


def test_access_token_members_and_other_workspaces_stay_isolated(
    tmp_path: Path,
) -> None:
    adapter = _codex_adapter(tmp_path)
    claims = ResetClaims(str(tmp_path / "state"))

    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "acct-1",
                        "chatgpt_user_id": "user-a",
                    }
                }
            )
        },
    )
    assert adapter.consume_reset_credit(claims).error == "unconfirmed"

    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "acct-1",
                        "chatgpt_user_id": "user-b",
                    }
                }
            )
        },
    )
    assert adapter.consume_reset_credit(claims).error == "unconfirmed"

    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-2"}}
            )
        },
    )
    assert adapter.consume_reset_credit(claims).error == "unconfirmed"
    assert len(codex_state(tmp_path)["consume_calls"]) == 3


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_workspace_only_click_prefers_open_claim_over_used_claim(
    tmp_path: Path, newline: str
) -> None:
    adapter = _codex_adapter(tmp_path)
    workspace = token_hash("acct-1")
    member_b = token_hash("acct-1/user-b")
    record = tmp_path / "state" / "reset-claims"
    record.write_bytes(
        (
            f"r-used\tcodex:{workspace}\tused{newline}"
            f"r-open\tcodex:{workspace}/{member_b}\topen{newline}"
        ).encode()
    )
    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
            )
        },
    )
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert not held.ok and held.error == "unconfirmed"
    assert codex_state(tmp_path)["consume_calls"] == []


@pytest.mark.parametrize(
    "damage", ["open\textra\n", "open\ngarbage\n", "open\nr-2\tco"]
)
def test_damaged_member_record_still_fails_closed_for_workspace_click(
    tmp_path: Path, damage: str
) -> None:
    adapter = _codex_adapter(tmp_path)
    workspace = token_hash("acct-1")
    member = token_hash("acct-1/user-a")
    record = tmp_path / "state" / "reset-claims"
    record.write_text(f"r-1\tcodex:{workspace}/{member}\t{damage}", encoding="utf-8")
    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
            )
        },
    )
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert (held.error, held.http_status) == ("claims_unavailable", 503)
    assert codex_state(tmp_path)["consume_calls"] == []


def test_member_click_cannot_steal_or_clear_workspace_only_used_claim(
    tmp_path: Path,
) -> None:
    """Member B must not redeem Member A's workspace-only used claim."""
    adapter = _codex_adapter(tmp_path, "reset", "reset")
    claims = ResetClaims(str(tmp_path / "state"))
    workspace_tokens = {
        "access_token": codex_jwt(
            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
        )
    }
    member_b_tokens = {
        "access_token": codex_jwt(
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": "acct-1",
                    "chatgpt_user_id": "user-b",
                }
            }
        )
    }

    # Member A (token lacks chatgpt_user_id) consumes and disconnects before heard().
    _write_tokens(Path(adapter.home), workspace_tokens)
    first = adapter.consume_reset_credit(claims)
    assert first.ok and first.outcome == "reset"
    assert first.request_id is not None

    # Member B (token has chatgpt_user_id) clicks reset: blocked, not redeemable.
    _write_tokens(Path(adapter.home), member_b_tokens)
    member_b = adapter.consume_reset_credit(claims)
    assert (member_b.ok, member_b.error, member_b.outcome, member_b.request_id) == (
        False,
        "unconfirmed",
        None,
        None,
    )

    # Member A retries: workspace claim is still on disk, so no second reset is sent.
    _write_tokens(Path(adapter.home), workspace_tokens)
    retry_a = adapter.consume_reset_credit(claims)
    assert (retry_a.ok, retry_a.error, retry_a.outcome, retry_a.request_id) == (
        False,
        "unconfirmed",
        None,
        None,
    )
    assert len(codex_state(tmp_path)["consume_calls"]) == 1
    assert (
        (tmp_path / "state" / "reset-claims")
        .read_text(encoding="utf-8")
        .startswith(f"{first.request_id}\tcodex:{token_hash('acct-1')}\tused\n")
    )


def test_two_workspace_only_members_cannot_redeem_shared_workspace_used_claim(
    tmp_path: Path,
) -> None:
    """Two workspace-only logins sharing codex:<W> stay conservatively blocked."""
    adapter = _codex_adapter(tmp_path, "reset", "reset")
    claims = ResetClaims(str(tmp_path / "state"))
    workspace_tokens = {
        "access_token": codex_jwt(
            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}
        )
    }

    # Workspace-only Member A consumes and disconnects before heard().
    _write_tokens(Path(adapter.home), workspace_tokens)
    first = adapter.consume_reset_credit(claims)
    assert first.ok and first.outcome == "reset"
    assert first.request_id is not None

    # Workspace-only Member B clicks reset on the same workspace key: blocked.
    second = adapter.consume_reset_credit(claims)
    assert (second.ok, second.error, second.outcome, second.request_id) == (
        False,
        "unconfirmed",
        None,
        None,
    )
    assert len(codex_state(tmp_path)["consume_calls"]) == 1
    assert (
        (tmp_path / "state" / "reset-claims")
        .read_text(encoding="utf-8")
        .startswith(f"{first.request_id}\tcodex:{token_hash('acct-1')}\tused\n")
    )


def test_member_click_prefers_open_workspace_claim_over_own_used_claim(
    tmp_path: Path,
) -> None:
    adapter = _codex_adapter(tmp_path)
    workspace = token_hash("acct-1")
    member_a = token_hash("acct-1/user-a")
    record = tmp_path / "state" / "reset-claims"
    record.write_text(
        f"r-used\tcodex:{workspace}/{member_a}\tused\n"
        f"r-open\tcodex:{workspace}\topen\n",
        encoding="utf-8",
    )
    _write_tokens(
        Path(adapter.home),
        {
            "access_token": codex_jwt(
                {
                    "https://api.openai.com/auth": {
                        "chatgpt_account_id": "acct-1",
                        "chatgpt_user_id": "user-a",
                    }
                }
            )
        },
    )
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert (held.ok, held.error, held.outcome, held.request_id) == (
        False,
        "unconfirmed",
        None,
        None,
    )
    assert codex_state(tmp_path)["consume_calls"] == []
