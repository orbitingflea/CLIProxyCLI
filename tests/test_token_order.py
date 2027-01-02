"""Which token the pool holds when several requests bring one."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import codex_jwt
from test_daemon_pool import SIGN_KEY, FakeAdapter, FakeClock, _install_fakes
from test_pool_refresh import pool
from test_providers import NOW, _acct
from test_refresh_account_issues import _pool_cfg

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.pool_state import AccountRead, IssueFailure
from cliproxycli.model import AcquireRequest, Provider
from cliproxycli.providers import make_adapter
from cliproxycli.providers.agy import TOKEN_FILE
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.proxy.types import ProxyLeaseContext

__all__ = ["pool"]

type Issued = tuple[AccountRead, IssuedCredential | IssueFailure]


def _overlap(
    monkeypatch: pytest.MonkeyPatch, when: str, other: Callable[[], object]
) -> None:
    """Run `other` just before or just after the next request has its turn."""
    issue = AccountRead.issue

    def overlapped(
        read: AccountRead,
        engine: PoolEngine,
        ctx: LeaseContext,
        *,
        catch_resource_error: bool = False,
    ) -> Issued:
        monkeypatch.setattr(AccountRead, "issue", issue)
        if when == "before":
            other()
        issued = issue(read, engine, ctx, catch_resource_error=catch_resource_error)
        if when == "after":
            other()
        return issued

    monkeypatch.setattr(AccountRead, "issue", overlapped)


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("request_", ["acquire", "refresh"])
def test_the_token_that_was_read_last_is_held(
    pool: tuple[PoolEngine, FakeAdapter],
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    request_: str,
) -> None:
    engine, adapter = pool
    engine.tick()
    ask = AcquireRequest("codex", "long", "px")
    lease = engine.acquire("px", "live", ask).lease
    assert lease is not None

    def other() -> None:
        adapter.token_ver += when == "after"
        assert engine.acquire("px", "second", ask).ok
        adapter.token_ver += when == "before"

    _overlap(monkeypatch, when, other)
    if request_ == "acquire":
        assert engine.acquire("px", "first", ask).ok
    else:
        engine.refresh_account("cx")
    live = engine.resolve_proxy_lease("px", "live", lease.lease_epoch)
    assert isinstance(live, ProxyLeaseContext) and live.access_token == "real-cx-v2"


@pytest.fixture(name="claude_pool")
def _claude_pool(tmp_path: Path) -> Iterator[tuple[PoolEngine, FakeAdapter]]:
    clock = FakeClock()
    engine = PoolEngine(
        parse_config(_pool_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    try:
        yield engine, _install_fakes(engine, clock)["cl-1"]
    finally:
        engine.close()


_CLAUDE = AcquireRequest("claude", "long", "px")


def test_an_older_request_does_not_replace_the_newer_lease_of_its_session(
    claude_pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = claude_pool

    def newer() -> None:
        adapter.token_ver += 1
        assert engine.acquire("px", "same", _CLAUDE).ok

    _overlap(monkeypatch, "after", newer)
    assert not engine.acquire("px", "same", _CLAUDE).ok
    (lease,) = engine.active_leases()
    assert lease.lease_epoch == 2


def test_an_older_request_gets_no_lease_after_a_newer_one_failed(
    claude_pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _ = claude_pool

    def newer() -> None:
        nowhere = replace(
            _CLAUDE, request_seq=2, exclude_account_ids=frozenset({"cl-1"})
        )
        assert not engine.acquire("px", "same", nowhere).ok

    _overlap(monkeypatch, "after", newer)
    assert not engine.acquire("px", "same", replace(_CLAUDE, request_seq=1)).ok
    assert engine.active_leases() == []


def test_a_proxy_session_does_not_read_the_login_again(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    ask = AcquireRequest("codex", "long", "px")

    def newer() -> None:
        adapter.token_ver += 1
        assert engine.acquire("px", "second", ask).ok

    _overlap(monkeypatch, "after", newer)
    assert engine.acquire("px", "first", ask).ok
    assert adapter.issue_calls == 2


_LATER = "2099-01-01T00:00:00Z"
_LOGINS: dict[Provider, tuple[str, Callable[[str], dict[str, Any]]]] = {
    "claude": (
        ".credentials.json",
        lambda at: {"claudeAiOauth": {"accessToken": at, "refreshToken": "test-rt"}},
    ),
    "codex": (
        "auth.json",
        lambda at: {"tokens": {"access_token": at, "refresh_token": "test-rt"}},
    ),
    "agy": (
        TOKEN_FILE,
        lambda at: {
            "token": {
                "access_token": at,
                "refresh_token": "test-rt",
                "expiry": _LATER,
            }
        },
    ),
}


@pytest.mark.parametrize("provider", _LOGINS)
def test_a_turn_begins_with_the_home_held_and_not_yet_read(
    tmp_path: Path, provider: Provider
) -> None:
    name, login = _LOGINS[provider]
    path = tmp_path / "home" / name
    path.parent.mkdir(parents=True)

    def write(version: int) -> str:
        token = codex_jwt({"exp": NOW + 86400, "version": version})
        path.write_text(json.dumps(login(token)), encoding="utf-8")
        path.chmod(0o600)
        return token

    written = [write(1)]

    def on_turn() -> None:
        with (
            open(os.path.realpath(tmp_path / "home") + ".run.lock", "rb") as other,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        written.append(write(2))

    account = _acct("a", provider, tmp_path / "home")
    adapter = make_adapter(account, parse_config({}), clock=lambda: NOW)
    ctx = LeaseContext(on_turn=on_turn)
    issued = adapter.issue_credential(ctx)
    assert len(written) == 2
    assert issued.access_token == written[1]
