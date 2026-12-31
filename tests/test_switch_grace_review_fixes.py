"""Regression tests for the switch grace period."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_daemon_events_switch_dedup import _forced_switches
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _install_fakes,
)
from test_daemon_server import PROXY_KEY, _http_json, _proxy_https_request
from test_forced_switch_proxy import _open_tls_tunnel
from test_switch_grace import (
    _acq_lease,
    _assert_tunnel_closed,
    _live_daemon,
    _make_cfg,
    _raw_cfg,
)

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.pool_ops import refresh_due_credentials
from cliproxycli.daemon.pool_state import next_wake_time, record_poll
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
)
from cliproxycli.model import AccountHealth, ForcedSwitch, UsageSnapshot, WindowUsage


def test_hot_reload_tightening_grace_logs_the_new_deadline(
    tmp_path: Path,
) -> None:
    """Each tighter deadline is logged once more."""
    clock = FakeClock()
    eng = PoolEngine(
        _make_cfg(tmp_path, lease_ttl_s=200.0, switch_grace_s=120.0),
        options=PoolOptions(SIGN_KEY, clock=clock),
    )
    _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    eng.refresh_account("cl-2")
    ep, _ = _acq_lease(eng, "l-tight", "cl-1")
    t0 = clock()
    eng.report(
        "sbx", "l-tight", ep, LeaseReport(five_hour=WindowUsage(0.95, t0 + 3600.0))
    )

    # Raising switch_grace_s does not move the deadline.
    clock.advance(10.0)
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=200.0, switch_grace_s=300.0))
    clock.advance(10.0)
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=200.0, switch_grace_s=60.0))
    eng.reload(_make_cfg(tmp_path, lease_ttl_s=200.0, switch_grace_s=0.0))
    eng.tick()

    rows = _forced_switches(tmp_path / "state", "l-tight")
    assert [row["reason"] for row in rows] == ["cutoff_reached"] * 3
    assert [row["deadline_at"] for row in rows[:2]] == pytest.approx(
        [t0 + 120.0, t0 + 80.0], abs=1e-3
    )
    assert rows[2]["deadline_at"] is None
    eng.close()


@pytest.mark.parametrize(
    ("trigger", "health", "expected_reason"),
    [
        ("account_disabled", "needs_login", "needs_login"),
        ("account_disabled", "error", "account_error"),
        ("account_disabled", "rate_limited", "rate_limited"),
        ("scope_changed", "needs_login", "needs_login"),
        ("scope_changed", "error", "account_error"),
        ("scope_changed", "rate_limited", "rate_limited"),
    ],
)
def test_account_failure_overrides_disable_and_scope_grace_at_zero_seconds(
    tmp_path: Path,
    trigger: str,
    health: AccountHealth,
    expected_reason: str,
) -> None:
    """Account failures immediately revoke active disable/scope grace leases."""
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    eng.refresh_account("cl-2")
    events: list[PoolEvent] = []
    waker = RecordingWaker(eng)
    eng.subscribe(events.append)
    eng.set_tunnel_waker(waker)

    ep, _ = _acq_lease(eng, "l-ovr", "cl-1")
    raw = _raw_cfg(tmp_path)
    if trigger == "account_disabled":
        raw["accounts"][0]["disabled"] = True
    else:
        raw["clients"][0]["allowed_groups"] = ["g2"]
    eng.reload(parse_config(raw))
    assert eng.resolve_proxy_lease("sbx", "l-ovr", ep) is not None
    assert waker.closed == []

    now = clock()
    if health == "rate_limited":
        with eng.lock:
            eng.snapshots["cl-1"] = UsageSnapshot(
                "cl-1", "claude", "rate_limited", now, limited_until=now + 300.0
            )
        # Before tick(), proxy authorization already denies immediately.
        assert eng.resolve_proxy_lease("sbx", "l-ovr", ep) is None
        eng.tick()
    else:
        snap = UsageSnapshot("cl-1", "claude", health, now)
        record_poll(eng, eng.account_read_locked("cl-1"), snap, now, reach="account")

    assert eng.resolve_proxy_lease("sbx", "l-ovr", ep) is None
    assert ("sbx", "l-ovr", ep) in waker.closed
    ev = [e for e in events if isinstance(e, ForcedSwitch)][-1]
    assert ev.reason == expected_reason
    assert ev.deadline_at is None
    eng.close()


def test_disabled_account_token_refreshes_during_active_proxy_grace(
    tmp_path: Path,
) -> None:
    """Disabled account with active proxy grace refreshes expiring token."""
    clock = FakeClock()
    eng = PoolEngine(
        _make_cfg(tmp_path, refresh_margin_s=60.0),
        options=PoolOptions(SIGN_KEY, clock=clock),
    )
    fakes = _install_fakes(eng, clock)
    eng.refresh_account("cl-1")
    eng.refresh_account("cl-2")
    ep, _ = _acq_lease(eng, "l-ref", "cl-1")

    t0 = clock()
    with eng.lock:
        tok = eng.token_cache["cl-1"]
        eng.token_cache["cl-1"] = replace(tok, expires_at=t0 + 90.0)
    raw_dis = _raw_cfg(tmp_path, refresh_margin_s=60.0)
    raw_dis["accounts"][0]["disabled"] = True
    eng.reload(parse_config(raw_dis))

    # Wake schedules token refresh at (t0 + 90) - 60 = t0 + 30 while in grace.
    assert next_wake_time(eng, t0, None) == pytest.approx(t0 + 30.0, abs=1e-6)
    clock.advance(40.0)
    calls_before = fakes["cl-1"].issue_calls
    refresh_due_credentials(eng, clock())
    assert fakes["cl-1"].issue_calls == calls_before + 1
    assert eng.resolve_proxy_lease("sbx", "l-ref", ep) is not None

    # After grace expires, disabled account no longer refreshes.
    clock.advance(270.0)
    eng.tick()
    with eng.lock:
        tok = eng.token_cache["cl-1"]
        eng.token_cache["cl-1"] = replace(tok, expires_at=clock() + 10.0)
    calls_after = fakes["cl-1"].issue_calls
    refresh_due_credentials(eng, clock())
    assert fakes["cl-1"].issue_calls == calls_after
    eng.close()


def test_reload_revokes_without_redundant_lease_close_or_stranded_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client revocation closes each lease once, even if a later step fails."""
    clock = FakeClock()
    eng = PoolEngine(_make_cfg(tmp_path), options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    waker = RecordingWaker(eng)
    eng.set_tunnel_waker(waker)

    _acq_lease(eng, "l-rot", "cl-1")
    raw_rot = _raw_cfg(tmp_path)
    raw_rot["clients"][0]["key"] = KEY_A
    eng.reload(parse_config(raw_rot))
    assert waker.closed == [("sbx", "l-rot", 1)]

    # Even if reset_credits.on_config_changed raises, revoked lease tunnels are closed.
    eng.reload(_make_cfg(tmp_path))
    _install_fakes(eng, clock)
    ep2, _ = _acq_lease(eng, "l-boom", "cl-1")

    def _boom(_engine: Any) -> None:
        raise RuntimeError("boom")

    try:
        monkeypatch.setattr(eng.reset_credits, "on_config_changed", _boom)
        raw_rm = _raw_cfg(tmp_path)
        raw_rm["accounts"] = [raw_rm["accounts"][1]]
        with pytest.raises(RuntimeError, match="boom"):
            eng.reload(parse_config(raw_rm))
        assert ("sbx", "l-boom", ep2) in waker.closed
    finally:
        monkeypatch.undo()
        eng.close()


def test_proxy_hot_reload_applies_before_reset_credits_blocks_or_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proxy config updates before reset_credits blocks or raises."""
    init_proxy = {
        "allowed_domains": {"claude": ["api.anthropic.com", "extra.anthropic.com"]},
    }
    with _live_daemon(tmp_path, proxy=init_proxy) as (daemon, eng, ca, _clk, _seen):
        ac, body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=PROXY_KEY,
            body={
                "lease_id": "px-reload",
                "provider": "claude",
                "lane": "long",
                "current_account_id": "cl-1",
            },
        )
        assert ac == 200
        url = body["proxy"]["url"]

        # Both domains and /v1/blocked work before reload.
        assert (
            _proxy_https_request(url, ca.cert_path, "api.anthropic.com", "/v1/blocked")[
                0
            ]
            == 200
        )
        extra_tls = _open_tls_tunnel(url, ca.cert_path, "extra.anthropic.com")
        checked = False

        def _check_during_cb(_engine: Any) -> None:
            nonlocal checked
            # While reset_credits is running, proxy already enforces new config.
            _assert_tunnel_closed(extra_tls, timeout_s=2.0)
            status, _ = _proxy_https_request(
                url, ca.cert_path, "api.anthropic.com", "/v1/blocked"
            )
            assert status == 403
            checked = True

        monkeypatch.setattr(eng.reset_credits, "on_config_changed", _check_during_cb)
        raw_tight = _raw_cfg(
            tmp_path,
            proxy={
                "allowed_domains": {"claude": ["api.anthropic.com"]},
                "denied_path_prefixes": {"claude": ["/v1/blocked"]},
            },
        )
        try:
            eng.reload(parse_config(raw_tight))
            assert checked
        finally:
            extra_tls.close()

        # Even if reset_credits raises, proxy still receives the reloaded config.
        def _boom(_engine: Any) -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(eng.reset_credits, "on_config_changed", _boom)
        raw_deny_msgs = _raw_cfg(
            tmp_path,
            proxy={
                "allowed_domains": {"claude": ["api.anthropic.com"]},
                "denied_path_prefixes": {"claude": ["/v1/messages"]},
            },
        )
        with pytest.raises(RuntimeError, match="boom"):
            eng.reload(parse_config(raw_deny_msgs))
        status, _ = _proxy_https_request(
            url, ca.cert_path, "api.anthropic.com", "/v1/messages"
        )
        assert status == 403
