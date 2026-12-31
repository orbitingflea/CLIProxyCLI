"""A finished reset request must not overwrite newer account state."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    claude_balance,
    claude_daemon,
    claude_home,
    codex_credit,
    codex_daemon,
    codex_home,
    codex_state,
    mark_limited,
    post_consume,
    set_claude_usage,
)

from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.model import UsageSnapshot
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.proxy.limits import UpstreamObservation

Change = Callable[[PoolEngine, Path], None]


def _consume_while(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Change, *, during: str
) -> dict[str, Any]:
    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["g"])
        set_claude_usage(tmp_path, 0.0)
        if during == "claim":
            change(engine, tmp_path)
        return 200, '{"result":"reset"}'

    read = ClaudeAdapter.read_usage

    def read_usage(adapter: ClaudeAdapter, *, force: bool = False) -> UsageSnapshot:
        snap = read(adapter, force=force)
        if during == "refresh":
            change(engine, tmp_path)
        return snap

    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        mark_limited(engine, "cl-1", "claude")
        monkeypatch.setattr(ClaudeAdapter, "read_usage", read_usage)
        code, res = post_consume(daemon, "cl-1", "g")
        assert (code, res["outcome"]) == (200, "reset")
        return account_usage(daemon, "cl-1") | {"refreshed": res["refreshed"]}


def _switch_login(engine: PoolEngine, tmp_path: Path) -> None:
    path = claude_home(tmp_path) / ".claude.json"
    path.write_text(path.read_text().replace("user-of-", "other-user-of-"))


def _break_usage(engine: PoolEngine, tmp_path: Path) -> None:
    (tmp_path / "claude_usage.json").write_text("{}")


def _drop_windows(engine: PoolEngine, tmp_path: Path) -> None:
    set_claude_usage(tmp_path, None)


def _limit_again(engine: PoolEngine, tmp_path: Path) -> None:
    mark_limited(engine, "cl-1", "claude", NOW + 60.0)


@pytest.mark.parametrize(
    ("change", "during", "later"),
    [
        (_switch_login, "claim", 0.0),
        (_switch_login, "refresh", 0.0),
        (_break_usage, "claim", 0.0),
        (_drop_windows, "claim", 0.0),
        (_limit_again, "refresh", 60.0),
    ],
)
def test_reset_leaves_limits_it_does_not_answer_for(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Change,
    during: str,
    later: float,
) -> None:
    acct = _consume_while(tmp_path, monkeypatch, change, during=during)
    assert acct["health"] == "rate_limited"
    assert acct["refreshed"] == (change is _limit_again)
    assert acct["limited_until"] == pytest.approx(NOW + later + 600.0, abs=1.0)
    assert acct["cooldown_until"] == pytest.approx(NOW + later + 120.0, abs=1.0)


def test_reset_clears_the_limits_it_was_used_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing(engine: PoolEngine, tmp_path: Path) -> None:
        pass

    acct = _consume_while(tmp_path, monkeypatch, nothing, during="claim")
    assert acct["health"] == "healthy"
    assert acct["limited_until"] is None and acct["cooldown_until"] is None


def test_reset_keeps_a_newer_wait_that_ends_sooner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(engine: PoolEngine, tmp_path: Path) -> None:
        engine.observe_upstream_status(
            UpstreamObservation(
                account_id="cl-1",
                provider="claude",
                client_name="admin",
                lease_id="lease-1",
                status_code=503,
                retry_after_s=None,
                host="api.anthropic.com",
                observed_at=NOW,
                ticket=engine.snapshots.ticket(),
            )
        )

    acct = _consume_while(tmp_path, monkeypatch, fail, during="refresh")
    assert acct["health"] == "healthy"
    assert acct["cooldown_until"] == pytest.approx(NOW + 60.0, abs=1.0)


@pytest.mark.parametrize("reply", ["read", "other_login", "no_windows"])
def test_codex_reset_clears_only_the_limits_it_read_for_its_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    read = CodexAdapter.read_usage

    def read_usage(adapter: CodexAdapter, *, force: bool = False) -> UsageSnapshot:
        if reply == "no_windows":
            codex_state(tmp_path, used5=None)
        if reply == "other_login":
            auth = codex_home(tmp_path) / "auth.json"
            auth.write_text(auth.read_text().replace('"acct-cx-1"', '"acct-cx-2"'))
        return read(adapter, force=force)

    offered = [codex_credit("c1", NOW + 1e6)]
    with codex_daemon(tmp_path, [NOW], offered, "reset") as (engine, daemon):
        engine.tick()
        mark_limited(engine, "cx-1", "codex")
        monkeypatch.setattr(CodexAdapter, "read_usage", read_usage)
        code, res = post_consume(daemon, "cx-1", "c1")
        assert (code, res["outcome"]) == (200, "reset")
        acct = account_usage(daemon, "cx-1")
        assert res["refreshed"] == (reply == "read")
        assert acct["health"] == ("healthy" if reply == "read" else "rate_limited")
        assert (acct["cooldown_until"] is None) == (reply == "read")
