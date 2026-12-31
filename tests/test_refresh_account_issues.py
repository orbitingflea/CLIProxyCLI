"""Regression tests for refresh_account credential failure handling (#265, #272)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import (
    MGMT_KEY,
    make_test_settings,
    scratch_dir,
    write_claude_login,
    write_pool_config,
)
from _http_helpers import http_json
from test_daemon_pool import KEY_A, KEY_B, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.contribute.registry import Registry
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.types import PoolEvent
from cliproxycli.model import AcquireRequest, ForcedSwitch, UsageSnapshot
from cliproxycli.providers.base import IssuedCredential, LeaseContext, RefreshError
from cliproxycli.proxy.types import ProxyLeaseContext


def _pool_cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "lease_ttl_s": 3600.0,
        "refresh_margin_s": 300.0,
        "clients": [
            {"name": "px", "key": KEY_A, "role": "runner"},
            {"name": "dr", "key": KEY_B, "role": "runner"},
        ],
        "accounts": [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
        ],
    }
    raw.update(extra)
    return raw


def _proxy_token(engine: PoolEngine, lease_id: str, epoch: int) -> str:
    """Return the token that the proxy sends for a lease of client px."""
    context = engine.resolve_proxy_lease("px", lease_id, epoch)
    assert isinstance(context, ProxyLeaseContext)
    return context.access_token


@pytest.mark.parametrize(
    "exc",
    [
        RefreshError("temporary provider outage", needs_login=False),
        OSError("transient socket timeout"),
    ],
)
def test_refresh_account_transient_issue_failure_preserves_proxy_token_and_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    """#265 + #272: transient issue failure keeps cached token, backs off, raises."""
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_pool_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    fakes = _install_fakes(eng, clock)
    events: list[PoolEvent] = []
    eng.subscribe(lambda ev: (events.append(ev), True)[1])
    try:
        acq_cx = eng.acquire("px", "l-cx", AcquireRequest("codex", "long", "px"))
        acq_cl = eng.acquire("px", "l-cl", AcquireRequest("claude", "long", "px"))
        assert acq_cx.ok and acq_cx.lease is not None
        assert acq_cl.ok and acq_cl.lease is not None

        def _fail(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise exc

        monkeypatch.setattr(fakes["cx-1"], "issue_credential", _fail)
        monkeypatch.setattr(fakes["cl-1"], "issue_credential", _fail)

        with pytest.raises(RuntimeError, match="credential refresh failed"):
            eng.refresh_account("cx-1")
        with pytest.raises(RuntimeError, match="credential refresh failed"):
            eng.refresh_account("cl-1")

        # Active proxy leases still resolve the previously cached valid tokens.
        assert _proxy_token(eng, "l-cx", acq_cx.lease.lease_epoch) == "real-cx-1-v1"
        assert _proxy_token(eng, "l-cl", acq_cl.lease.lease_epoch) == "real-cl-1-v1"

        # Account stays healthy, no forced switches emitted, refresh backs off.
        snap = eng.snapshot()
        assert snap.snapshots["cx-1"].health == "healthy"
        assert snap.snapshots["cl-1"].health == "healthy"
        assert not [e for e in events if isinstance(e, ForcedSwitch)]
        with eng.lock:
            assert eng.snapshots.login_due("cx-1") == clock() + 30.0
            assert eng.snapshots.login_due("cl-1") == clock() + 30.0
    finally:
        eng.close()


@pytest.mark.parametrize(
    "exc",
    [
        RefreshError("token revoked", needs_login=True),
        LookupError("credential file missing"),
    ],
)
def test_refresh_account_needs_login_evicts_token_marks_unhealthy_and_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    """#265 + #272: needs_login failure evicts token, revokes leases, raises."""
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_pool_cfg(tmp_path)), options=PoolOptions(SIGN_KEY, clock=clock)
    )
    fakes = _install_fakes(eng, clock)
    events: list[PoolEvent] = []
    eng.subscribe(lambda ev: (events.append(ev), True)[1])
    try:
        acq = eng.acquire("px", "l-cx", AcquireRequest("codex", "long", "px"))
        assert acq.ok and acq.lease is not None
        assert eng.resolve_proxy_lease("px", "l-cx", acq.lease.lease_epoch) is not None

        def _fail_login(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise exc

        monkeypatch.setattr(fakes["cx-1"], "issue_credential", _fail_login)

        with pytest.raises(RuntimeError, match="credential refresh failed"):
            eng.refresh_account("cx-1")

        with eng.lock:
            assert "cx-1" not in eng.token_cache
        assert eng.snapshot().snapshots["cx-1"].health == "needs_login"
        assert eng.resolve_proxy_lease("px", "l-cx", acq.lease.lease_epoch) is None
        restarts = [e for e in events if isinstance(e, ForcedSwitch)]
        assert len(restarts) == 1
        assert restarts[0].account_id == "cx-1"
        assert restarts[0].reason == "needs_login"
    finally:
        eng.close()


def test_refresh_account_reload_guard_skips_stale_needs_login_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent reload changing account home prevents stale eviction/health write."""
    clock = FakeClock()
    raw = _pool_cfg(
        tmp_path,
        accounts=[{"id": "cx-1", "provider": "codex", "home": str(tmp_path / "h1")}],
    )
    eng = PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    try:
        acq = eng.acquire("px", "l1", AcquireRequest("codex", "long", "px"))
        assert acq.ok

        def _reload_then_fail(_ctx: LeaseContext | None = None) -> IssuedCredential:
            eng.reload(
                parse_config(
                    _pool_cfg(
                        tmp_path,
                        accounts=[
                            {
                                "id": "cx-1",
                                "provider": "codex",
                                "home": str(tmp_path / "h2"),
                            }
                        ],
                    )
                )
            )
            new_fakes = _install_fakes(eng, clock)
            new_fakes["cx-1"].token_ver = 9
            eng.refresh_account("cx-1")
            raise RefreshError("old home revoked", needs_login=True)

        monkeypatch.setattr(fakes["cx-1"], "issue_credential", _reload_then_fail)
        with pytest.raises(RuntimeError, match="credential refresh failed"):
            eng.refresh_account("cx-1")

        with eng.lock:
            cached = eng.token_cache.get("cx-1")
            assert cached is not None
            assert cached.access_token == "real-cx-1-v9"
        assert eng.snapshot().snapshots["cx-1"].health == "healthy"
    finally:
        eng.close()


def _build_live_claude_daemon(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, PoolEngine, CLIProxyDaemon, list[Exception | None]]:
    home = root / "intake/accounts/cl/home"
    write_claude_login(
        home,
        uuid="u-live",
        email="cl@example.invalid",
        token="FAKE-v1",
        expires_at=int((time.time() + 7200) * 1000),
    )
    pool_cfg = write_pool_config(
        root / "config.toml",
        root / "pool",
        top_extra="probe_s = 0\n",
        extra=(
            '[[clients]]\nname = "px"\n'
            f'key = "{KEY_A}"\nrole = "runner"\n'
            '[[accounts]]\nid = "cl"\nprovider = "claude"\n'
            f"home = {json.dumps(str(home))}\n"
        ),
    )
    engine = PoolEngine(
        ConfigStore.load(pool_cfg), options=PoolOptions(signing_key=SIGN_KEY)
    )
    adapter = engine.adapters["cl"]
    monkeypatch.setattr(
        adapter,
        "read_usage",
        lambda *, force=False: UsageSnapshot("cl", "claude", "healthy", time.time()),
    )
    orig_issue = adapter.issue_credential
    injected_error: list[Exception | None] = [None]

    def _guarded_issue(ctx: LeaseContext | None = None) -> IssuedCredential:
        if injected_error[0] is not None:
            raise injected_error[0]
        return orig_issue(ctx)

    monkeypatch.setattr(adapter, "issue_credential", _guarded_issue)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    ).start()
    return pool_cfg, engine, daemon, injected_error


def test_management_refresh_and_contribute_relogin_fail_closed_and_recover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live management endpoint returns 502 on issue failure; contribute recovers."""
    with scratch_dir("refresh-fail-") as name:
        root = Path(name)
        pool_cfg, engine, daemon, injected_error = _build_live_claude_daemon(
            root, monkeypatch
        )
        try:
            assert daemon.management_url is not None
            engine.refresh_account("cl")
            acq = engine.acquire("px", "l1", AcquireRequest("claude", "long", "px"))
            assert acq.ok and acq.lease is not None
            epoch = acq.lease.lease_epoch
            assert _proxy_token(engine, "l1", epoch) == "FAKE-v1-access"

            settings = make_test_settings(root, management_url=daemon.management_url)
            registry = Registry(
                pool_cfg,
                root / "intake",
                settings.reload,
                refresh_account=settings.refresh_account,
                validate_config=settings.validate_pool_config,
            )

            # Transient outage during relogin refresh: HTTP 502, keep old token,
            # record refresh-failed so Registry.recover() retries later.
            injected_error[0] = RefreshError("temporary outage", needs_login=False)
            code, body = http_json(
                daemon.management_url,
                "POST",
                "/v1/management/accounts/cl/refresh",
                MGMT_KEY,
                {},
            )
            assert code == 502 and body == {"error": "refresh_failed"}
            assert _proxy_token(engine, "l1", epoch) == "FAKE-v1-access"

            pending = registry.accounts / ".pending-relogin/home"
            write_claude_login(
                pending,
                uuid="u-live",
                email="cl@example.invalid",
                token="FAKE-v2",
                expires_at=int((time.time() + 10800) * 1000),
            )
            assert registry.save("g@example.invalid", "test.invalid", pending) == (
                "refresh-failed",
                "cl@example.invalid",
            )
            assert _proxy_token(engine, "l1", epoch) == "FAKE-v1-access"
            with sqlite3.connect(registry.database) as db:
                assert db.execute("select phase from contributions").fetchall() == [
                    ("refresh-failed",)
                ]

            # Once the outage clears, Registry.recover() succeeds and loads FAKE-v2.
            injected_error[0] = None
            registry.recover()
            assert _proxy_token(engine, "l1", epoch) == "FAKE-v2-access"
            with sqlite3.connect(registry.database) as db:
                assert db.execute("select phase from contributions").fetchall() == [
                    ("relogin",)
                ]

            # Permanent needs_login issue failure: HTTP 502, evict token, revoke lease.
            injected_error[0] = RefreshError("revoked", needs_login=True)
            code2, body2 = http_json(
                daemon.management_url,
                "POST",
                "/v1/management/accounts/cl/refresh",
                MGMT_KEY,
                {},
            )
            assert code2 == 502 and body2 == {"error": "refresh_failed"}
            assert engine.resolve_proxy_lease("px", "l1", epoch) is None
            assert engine.snapshot().snapshots["cl"].health == "needs_login"
        finally:
            daemon.stop()
            engine.close()


def test_proxy_lease_uses_configured_account_home(tmp_path: Path) -> None:
    home = tmp_path / "private"
    write_claude_login(
        home,
        uuid="u-test",
        email="cl@example.invalid",
        token="FAKE-v1",
        expires_at=int((time.time() + 7200) * 1000),
    )
    alias = tmp_path / "alias"
    alias.symlink_to(home, target_is_directory=True)
    accounts = [{"id": "cl", "provider": "claude", "home": str(alias)}]
    cfg = parse_config(_pool_cfg(tmp_path, accounts=accounts))
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY))
    try:
        request = AcquireRequest("claude", "long", "px")
        lease = engine.acquire("px", "live", request).lease
        assert lease is not None
        assert engine.resolve_proxy_lease("px", "live", lease.lease_epoch) is not None
    finally:
        engine.close()


def test_management_finds_an_account_id_with_two_dots(tmp_path: Path) -> None:
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "clients": [{"name": "px", "key": KEY_A, "role": "runner"}],
            "accounts": [
                {"id": "team..prod", "provider": "agy", "home": str(tmp_path / "home")}
            ],
            "management": {"key": MGMT_KEY},
        }
    )
    clock = FakeClock()
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(engine, clock)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    ).start()
    try:
        assert daemon.management_url is not None
        account = "/v1/management/accounts/team..prod"
        code, refreshed = http_json(
            daemon.management_url, "POST", f"{account}/refresh", MGMT_KEY
        )
        assert (code, refreshed.get("account_id")) == (200, "team..prod")
        code, used = http_json(
            daemon.management_url,
            "POST",
            f"{account}/reset-credits/consume",
            MGMT_KEY,
            {},
        )
        assert (code, used.get("error")) == (400, "unsupported_provider")
    finally:
        daemon.stop()
        engine.close()
