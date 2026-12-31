"""Account reads across reloads and re-logins."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from test_daemon_pool import SIGN_KEY, FakeAdapter, FakeClock, _install_fakes
from test_refresh_account_issues import _pool_cfg

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.types import LeaseReport, SyncItem
from cliproxycli.model import AcquireRequest, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import IssuedCredential, LeaseContext, RefreshError
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.providers.probes import ProbeScheduler, ProbeTarget
from cliproxycli.proxy.types import ProxyLeaseContext
from cliproxycli.reset_claims import ResetClaims
from cliproxycli.reset_credits import ConsumeResult


@pytest.fixture
def pool(tmp_path: Path) -> Iterator[tuple[PoolEngine, FakeAdapter]]:
    clock = FakeClock()
    accounts = [{"id": "cx", "provider": "codex", "home": str(tmp_path / "old")}]
    cfg = parse_config(_pool_cfg(tmp_path, accounts=accounts, probe_s=0))
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    try:
        yield engine, _install_fakes(engine, clock)["cx"]
    finally:
        engine.close()


@pytest.mark.parametrize("source", ["poll", "probe"])
def test_replaced_account_is_polled_immediately(
    pool: tuple[PoolEngine, FakeAdapter],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    engine, old = pool
    if source == "probe":
        engine.reload(replace(engine.config, probe_s=60))
    accounts = [{"id": "cx", "provider": "codex", "home": str(tmp_path / "new")}]
    replacement = parse_config(_pool_cfg(tmp_path, accounts=accounts, probe_s=0))
    read = old.read_usage

    def swap_during_read(*, force: bool = False) -> UsageSnapshot:
        snap = read(force=force)
        if old.usage_calls == (1 if source == "poll" else 2):
            engine.reload(replacement)
            _install_fakes(engine, old.clock)["cx"].used_5h = 0.7
        return snap

    def run_probe(
        self: ProbeScheduler, targets: Sequence[ProbeTarget], now: float
    ) -> None:
        targets[0].run()

    monkeypatch.setattr(ProbeScheduler, "step", run_probe)
    monkeypatch.setattr(old, "read_usage", swap_during_read)
    engine.tick()
    assert engine.snapshot().snapshots["cx"].health == "unknown"
    engine.tick()
    window = engine.snapshot().snapshots["cx"].windows.five_hour
    assert window is not None and window.used_fraction == 0.7


@pytest.mark.parametrize("source", ["refresh", "acquire", "background"])
def test_old_login_failure_cannot_revoke_a_relogin(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    engine, adapter = pool
    adapter.expires_in_s = 60
    request = AcquireRequest("codex", "long", "px")
    lease = engine.acquire("px", "live", request).lease
    assert lease is not None
    issue = adapter.issue_credential

    def relogin_then_fail(ctx: LeaseContext | None = None) -> IssuedCredential:
        monkeypatch.setattr(adapter, "issue_credential", issue)
        adapter.token_ver = 2
        adapter.expires_in_s = 3600
        engine.refresh_account("cx")
        raise RefreshError("old login revoked", needs_login=True)

    monkeypatch.setattr(adapter, "issue_credential", relogin_then_fail)
    if source == "refresh":
        with pytest.raises(RuntimeError, match="credential refresh failed"):
            engine.refresh_account("cx")
    elif source == "acquire":
        assert engine.acquire("px", "second", request).ok
    else:
        engine.tick()
    assert engine.snapshot().snapshots["cx"].health == "healthy"
    live = engine.resolve_proxy_lease("px", "live", lease.lease_epoch)
    assert isinstance(live, ProxyLeaseContext) and live.access_token == "real-cx-v2"


def test_relogin_retries_credentials_even_when_usage_is_unknown(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    issue, read = adapter.issue_credential, adapter.read_usage

    def fail(ctx: LeaseContext | None = None) -> IssuedCredential:
        raise RefreshError("login revoked", needs_login=True)

    monkeypatch.setattr(adapter, "issue_credential", fail)
    with pytest.raises(RuntimeError, match="credential refresh failed"):
        engine.refresh_account("cx")
    monkeypatch.setattr(
        adapter, "read_usage", lambda **kw: UsageSnapshot("cx", "codex", "unknown")
    )
    with pytest.raises(RuntimeError, match="credential refresh failed"):
        engine.refresh_account("cx")
    assert engine.snapshot().snapshots["cx"].health == "needs_login"
    monkeypatch.setattr(adapter, "issue_credential", issue)
    with pytest.raises(RuntimeError, match="credential refresh failed"):
        engine.refresh_account("cx")
    assert not engine.acquire(
        "px", "rejected", AcquireRequest("codex", "long", "px")
    ).ok
    monkeypatch.setattr(adapter, "read_usage", read)
    assert engine.refresh_account("cx").health == "healthy"
    assert engine.acquire("px", "new", AcquireRequest("codex", "long", "px")).ok


def test_old_usage_failure_does_not_revoke_a_relogin(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    lease = engine.acquire("px", "live", AcquireRequest("codex", "long", "px")).lease
    assert lease is not None
    read = adapter.read_usage

    def relogin_before_return(*, force: bool = False) -> UsageSnapshot:
        monkeypatch.setattr(adapter, "read_usage", read)
        adapter.token_ver = 2
        engine.refresh_account("cx")
        return UsageSnapshot("cx", "codex", "needs_login")

    monkeypatch.setattr(adapter, "read_usage", relogin_before_return)
    with pytest.raises(RuntimeError):
        engine.refresh_account("cx")
    live = engine.resolve_proxy_lease("px", "live", lease.lease_epoch)
    assert isinstance(live, ProxyLeaseContext) and live.access_token == "real-cx-v2"


def test_new_lease_with_unchanged_token_keeps_a_concurrent_poll(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    request = AcquireRequest("codex", "long", "px")
    assert engine.acquire("px", "live", request).ok
    read = adapter.read_usage

    def acquire_before_return(*, force: bool = False) -> UsageSnapshot:
        assert engine.acquire("px", "second", request).ok
        return read(force=force)

    monkeypatch.setattr(adapter, "read_usage", acquire_before_return)
    engine.tick()
    assert engine.snapshot().snapshots["cx"].health == "healthy"


@pytest.mark.parametrize("new_version", [1, 2])
def test_old_credential_result_cannot_replace_a_relogin(
    pool: tuple[PoolEngine, FakeAdapter],
    monkeypatch: pytest.MonkeyPatch,
    new_version: int,
) -> None:
    engine, adapter = pool
    lease = engine.acquire("px", "live", AcquireRequest("codex", "long", "px")).lease
    assert lease is not None
    issue = adapter.issue_credential

    def relogin(ctx: LeaseContext | None = None) -> IssuedCredential:
        old = issue(ctx)
        monkeypatch.setattr(adapter, "issue_credential", issue)
        adapter.token_ver = new_version
        engine.refresh_account("cx")
        if new_version == 1:
            raise RefreshError("old login revoked", needs_login=True)
        return old

    monkeypatch.setattr(adapter, "issue_credential", relogin)
    with pytest.raises(RuntimeError):
        engine.refresh_account("cx")
    live = engine.resolve_proxy_lease("px", "live", lease.lease_epoch)
    assert (
        isinstance(live, ProxyLeaseContext)
        and live.access_token == f"real-cx-v{new_version}"
    )


def test_explicit_usage_rejection_cannot_report_login_success(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, adapter = pool
    monkeypatch.setattr(
        adapter, "read_usage", lambda **kw: UsageSnapshot("cx", "codex", "needs_login")
    )
    with pytest.raises(RuntimeError, match="credential refresh failed"):
        engine.refresh_account("cx")
    assert engine.snapshot().snapshots["cx"].health == "needs_login"


@pytest.mark.parametrize("source", ["poll", "report", "disabled"])
def test_login_preserves_newer_account_observations(
    pool: tuple[PoolEngine, FakeAdapter], monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    engine, adapter = pool
    lease = engine.acquire("px", "live", AcquireRequest("codex", "long", "px")).lease
    assert lease is not None
    issue = adapter.issue_credential

    def observe(ctx: LeaseContext | None = None) -> IssuedCredential:
        adapter.used_5h = 0.8
        if source == "poll":
            engine.tick()
        else:
            report = (
                LeaseReport(error_kind="disabled")
                if source == "disabled"
                else LeaseReport(five_hour=WindowUsage(0.8, adapter.clock() + 3600))
            )
            engine.report("px", "live", lease.lease_epoch, report)
        return issue(ctx)

    monkeypatch.setattr(adapter, "issue_credential", observe)
    if source == "disabled":
        with pytest.raises(RuntimeError):
            engine.refresh_account("cx")
        assert engine.snapshot().snapshots["cx"].persistent_error
    else:
        window = engine.refresh_account("cx").windows.five_hour
        assert window is not None and window.used_fraction == 0.8


@pytest.mark.parametrize("failure", [True, False])
def test_sync_rechecks_proxy_lease_after_loading_token(
    pool: tuple[PoolEngine, FakeAdapter],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: bool,
) -> None:
    engine, adapter = pool
    adapter.expires_in_s = 1
    lease = engine.acquire("px", "live", AcquireRequest("codex", "long", "px"))
    assert lease.lease_token is not None
    adapter.clock.advance(2)
    issue = adapter.issue_credential

    def swap(ctx: LeaseContext | None = None) -> IssuedCredential:
        accounts = [{"id": "cx", "provider": "codex", "home": str(tmp_path / "new")}]
        engine.reload(parse_config(_pool_cfg(tmp_path, accounts=accounts)))
        if failure:
            raise LookupError("removed login")
        return issue(ctx)

    monkeypatch.setattr(adapter, "issue_credential", swap)
    (entry,) = engine.sync("px", [SyncItem(lease.lease_token)])
    assert entry.status == "stale"


def test_reset_cannot_refresh_a_replacement_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = parse_config(_pool_cfg(tmp_path))
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY))

    def redeem(
        self: CodexAdapter, claims: ResetClaims, credit_id: str | None
    ) -> ConsumeResult:
        accounts = [{"id": "cx-1", "provider": "codex", "home": str(tmp_path / "new")}]
        engine.reload(parse_config(_pool_cfg(tmp_path, accounts=accounts)))
        _install_fakes(engine, FakeClock())
        return ConsumeResult(True, self.account_id, "codex", "reset")

    monkeypatch.setattr(CodexAdapter, "consume_reset_credit", redeem)
    try:
        result = engine.consume_reset_credit("cx-1")
        assert result.ok and not result.refreshed
        assert engine.snapshot().snapshots["cx-1"].health == "unknown"
    finally:
        engine.close()
