"""The lease core gets the real eligibility and capacity of every lease."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    _install_fakes,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest, Lease
from cliproxycli.providers.base import IssuedCredential, LeaseContext

CLAUDE = AcquireRequest("claude", "long", "runner")
CODEX = AcquireRequest("codex", "long", "runner")


def _config(
    path: Path,
    *,
    client: dict[str, object] | None = None,
    account: dict[str, object] | None = None,
) -> Config:
    return parse_config(
        {
            "state_dir": str(path / "state"),
            "clients": [
                {
                    "name": "runner",
                    "key": KEY_A,
                    "role": "runner",
                    **(client or {}),
                }
            ],
            "accounts": [
                {"id": "cl", "provider": "claude", **(account or {})},
                {"id": "cx", "provider": "codex"},
            ],
        }
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def pool(tmp_path: Path, clock: FakeClock) -> Iterator[PoolEngine]:
    with closing(_pool(_config(tmp_path), clock)) as engine:
        yield engine


def _pool(cfg: Config, clock: FakeClock) -> PoolEngine:
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(engine, clock)
    return engine


def _acquire(
    engine: PoolEngine, name: str, request: AcquireRequest = CLAUDE
) -> tuple[Lease, str]:
    result = engine.acquire("runner", name, request)
    assert result.lease is not None and result.lease_token is not None
    return result.lease, result.lease_token


@pytest.mark.parametrize(
    ("change", "kept", "reason"),
    [
        ({"client": {"max_concurrent_leases": 1}}, ["ok"], "scope_changed"),
        ({"account": {"max_concurrent_leases": 1}}, ["ok"], "scope_changed"),
        ({"account": {"disabled": True}}, [], "account_disabled"),
        ({"client": {"allowed_providers": ["codex"]}}, [], "scope_changed"),
    ],
)
def test_a_lease_that_no_longer_fits_must_leave_after_a_restart(
    tmp_path: Path,
    clock: FakeClock,
    change: dict[str, dict[str, object]],
    kept: list[str],
    reason: str,
) -> None:
    with closing(_pool(_config(tmp_path), clock)) as before:
        tokens = [_acquire(before, name)[1] for name in ("first", "second")]
    changed = _config(
        tmp_path, client=change.get("client"), account=change.get("account")
    )
    with closing(_pool(changed, clock)) as engine:
        entries = engine.sync("runner", [SyncItem(token) for token in tokens])
        switches = [e.forced_switch for e in entries if e.forced_switch is not None]
        assert [e.status for e in entries if e.forced_switch is None] == kept
        assert {switch.reason for switch in switches} == {reason}


def test_acquire_does_not_install_when_the_last_place_is_taken(
    tmp_path: Path, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, client={"max_concurrent_leases": 1})
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as engine:
        adapter = _install_fakes(engine, clock)["cl"]
        issue = adapter.issue_credential

        def take_place(ctx: LeaseContext) -> IssuedCredential:
            _acquire(engine, "faster", CODEX)
            return issue(ctx)

        monkeypatch.setattr(adapter, "issue_credential", take_place)
        result = engine.acquire("runner", "slower", CLAUDE)
        assert not result.ok
        assert result.no_account_reason == "concurrency_limited"
        assert ("runner", "slower") not in engine.held


def test_one_sync_ends_only_the_leases_above_a_lowered_limit(
    pool: PoolEngine, tmp_path: Path
) -> None:
    tokens = [_acquire(pool, name)[1] for name in ("a", "b", "c", "d")]
    pool.reload(_config(tmp_path, account={"max_concurrent_leases": 2}))
    items = [SyncItem(token) for token in (*tokens, tokens[0], tokens[3])]
    statuses = [entry.status for entry in pool.sync("runner", items)]
    left = "restart_required"
    assert statuses == [left, left, "ok", "ok", "stale", "ok"]
