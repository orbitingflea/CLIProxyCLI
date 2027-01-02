"""PoolEngine integration tests for usage-read auth and account-disabled failover."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from _reset_credit_helpers import NOW, seed_claude_home, seed_codex_home
from test_daemon_pool import SIGN_KEY, FakeClock, _cfg
from test_provider_auth_failover import _claude_script, _codex_script

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolEvent, PoolOptions
from cliproxycli.model import AcquireRequest, ForcedSwitch
from cliproxycli.providers.base import ProviderCommands


def test_pool_fails_over_on_usage_poll_auth_and_disabled_errors(tmp_path: Path) -> None:
    clock = FakeClock(NOW)
    h1, h2 = tmp_path / "cl-1", tmp_path / "cl-2"
    seed_claude_home(h1)
    seed_claude_home(h2)
    s1, s2 = tmp_path / "s1.json", tmp_path / "s2.json"
    s1.write_text(json.dumps({}), encoding="utf-8")
    s2.write_text(json.dumps({}), encoding="utf-8")
    script1 = _claude_script(tmp_path, s1, "fake_claude_1.py")
    script2 = _claude_script(tmp_path, s2, "fake_claude_2.py")

    def cl_cmd(home: str) -> tuple[list[str], dict[str, str]]:
        script = script1 if home == str(h1.resolve()) else script2
        return [str(script)], {"CLAUDE_CONFIG_DIR": home}

    raw = _cfg(
        tmp_path,
        lease_ttl_s=600.0,
        usage_ttl_s=60.0,
        accounts=[
            {"id": "cl-1", "provider": "claude", "home": str(h1)},
            {"id": "cl-2", "provider": "claude", "home": str(h2)},
        ],
    )
    opts = PoolOptions(
        SIGN_KEY,
        clock=clock,
        commands=ProviderCommands(claude=cl_cmd),
    )
    with closing(PoolEngine(parse_config(raw), options=opts)) as engine:
        events: list[PoolEvent] = []
        engine.subscribe(events.append)

        engine.tick()
        acq = engine.acquire(
            "px",
            "l1",
            AcquireRequest("claude", "long", "px", current_account_id="cl-1"),
        )
        assert acq.ok and acq.lease is not None and acq.lease.account_id == "cl-1"
        assert engine.resolve_proxy_lease("px", "l1", acq.lease.lease_epoch) is not None

        s1.write_text(json.dumps({"usage_error": "invalid_grant"}), encoding="utf-8")
        clock.advance(61.0)
        engine.tick()

        assert engine.snapshot().snapshots["cl-1"].health == "needs_login"
        assert "cl-1" not in engine.token_cache
        assert engine.resolve_proxy_lease("px", "l1", acq.lease.lease_epoch) is None
        switches = [e for e in events if isinstance(e, ForcedSwitch)]
        assert any(
            sw.account_id == "cl-1" and sw.reason == "needs_login" for sw in switches
        )

        acq2 = engine.acquire("px", "l2", AcquireRequest("claude", "long", "px"))
        assert acq2.ok and acq2.lease is not None and acq2.lease.account_id == "cl-2"

        s2.write_text(json.dumps({"usage_error": "account_on_hold"}), encoding="utf-8")
        clock.advance(61.0)
        engine.tick()
        snap2 = engine.snapshot().snapshots["cl-2"]
        assert snap2.health == "error" and snap2.persistent_error is True
        assert engine.resolve_proxy_lease("px", "l2", acq2.lease.lease_epoch) is None
        switches2 = [e for e in events if isinstance(e, ForcedSwitch)]
        assert any(
            sw.account_id == "cl-2" and sw.reason == "account_error" for sw in switches2
        )


def test_pool_refresh_account_surfaces_codex_usage_auth_failure(tmp_path: Path) -> None:
    clock = FakeClock(NOW)
    cx_home = tmp_path / "cx-1"
    seed_codex_home(cx_home)
    cx_state = tmp_path / "cx_state.json"
    cx_state.write_text(json.dumps({}), encoding="utf-8")
    cx_script = _codex_script(tmp_path, cx_state, "fake_codex_1.py")
    raw = _cfg(
        tmp_path,
        lease_ttl_s=600.0,
        usage_ttl_s=60.0,
        accounts=[{"id": "cx-1", "provider": "codex", "home": str(cx_home)}],
    )
    opts = PoolOptions(
        SIGN_KEY,
        clock=clock,
        commands=ProviderCommands(
            codex=lambda h: ([str(cx_script)], {"CODEX_HOME": h}),
        ),
    )
    with closing(PoolEngine(parse_config(raw), options=opts)) as engine:
        engine.tick()
        cx_acq = engine.acquire("px", "l3", AcquireRequest("codex", "long", "px"))
        assert cx_acq.ok and cx_acq.lease is not None
        assert "cx-1" in engine.token_cache
        cx_state.write_text(
            json.dumps({"usage_error": {"code": 401, "message": "unauthorized"}}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="credential refresh failed"):
            engine.refresh_account("cx-1")
        assert engine.snapshot().snapshots["cx-1"].health == "needs_login"
        assert "cx-1" not in engine.token_cache
