"""Regression tests for refresh and provider issues (#35, #37, #41, #46, #51)."""

from __future__ import annotations

import json
import os
import sys
from contextlib import closing
from pathlib import Path

import pytest
from test_daemon_pool import SIGN_KEY, FakeClock, _cfg, _install_fakes

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import next_wake_time
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import AccountSpec, AcquireRequest
from cliproxycli.providers.agy import (
    DROPPED_PROBE_ENV,
    AgyAdapter,
    agy_command,
)
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.base import IssuedCredential, LeaseContext, RefreshError
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter


def test_background_refresh_checks_provider_before_caching_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#35: reload changing provider while keeping id/home must not cache old token."""
    clock = FakeClock()
    home1 = tmp_path / "shared-home"
    raw = _cfg(
        tmp_path,
        accounts=[{"id": "acct-1", "provider": "claude", "home": str(home1)}],
    )
    eng = PoolEngine(parse_config(raw), options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    fakes["acct-1"].expires_in_s = 100.0
    acq = eng.acquire("px", "p1", AcquireRequest("claude", "long", "px"))
    assert acq.ok

    orig = fakes["acct-1"].issue_credential

    def _swap_provider(ctx: LeaseContext | None = None) -> IssuedCredential:
        cred = orig(ctx)
        eng.reload(
            parse_config(
                _cfg(
                    tmp_path,
                    accounts=[
                        {"id": "acct-1", "provider": "codex", "home": str(home1)}
                    ],
                )
            )
        )
        return cred

    monkeypatch.setattr(fakes["acct-1"], "issue_credential", _swap_provider)
    eng.tick()
    with eng.lock:
        assert "acct-1" not in eng.token_cache
    eng.close()


def test_proxy_refresh_backs_off_when_token_remains_near_expiry(
    tmp_path: Path,
) -> None:
    """#41: proxy refresh returning near-expiry token backs off instead of looping."""
    clock = FakeClock()
    eng = PoolEngine(
        parse_config(_cfg(tmp_path, refresh_margin_s=600.0)),
        options=PoolOptions(SIGN_KEY, clock=clock),
    )
    fakes = _install_fakes(eng, clock)
    fakes["cl-1"].expires_in_s = 100.0
    acq = eng.acquire(
        "px", "p1", AcquireRequest("claude", "long", "px", current_account_id="cl-1")
    )
    assert acq.ok
    calls_after_acq = fakes["cl-1"].issue_calls

    eng.tick()
    assert fakes["cl-1"].issue_calls == calls_after_acq + 1
    with eng.lock:
        assert eng.snapshots.login_due("cl-1") == clock() + 30.0

    clock.advance(10.0)
    eng.tick()
    assert fakes["cl-1"].issue_calls == calls_after_acq + 1

    clock.advance(30.0)
    fakes["cl-1"].expires_in_s = 7200.0
    eng.tick()
    assert fakes["cl-1"].issue_calls == calls_after_acq + 2
    with eng.lock:
        assert eng.snapshots.login_due("cl-1") <= clock()
    eng.close()


def test_a_missing_proxy_token_is_retried_before_the_next_poll(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path, poll_interval_s=500.0, lease_ttl_s=3600.0))
    options = PoolOptions(SIGN_KEY, clock=clock)
    request = AcquireRequest("claude", "long", "px", current_account_id="cl-1")
    with closing(PoolEngine(cfg, options=options)) as eng:
        _install_fakes(eng, clock)
        assert eng.acquire("px", "p1", request).ok

    with closing(PoolEngine(cfg, options=options)) as eng:
        fake = _install_fakes(eng, clock)["cl-1"]
        fake.fail_issue = True
        eng.tick()
        assert (fake.issue_calls, "cl-1" in eng.token_cache) == (1, False)
        assert next_wake_time(eng, clock(), None) == clock() + 30.0

        clock.advance(30.0)
        fake.fail_issue = False
        eng.tick()
        assert "cl-1" in eng.token_cache


def test_agy_usage_poll_strips_auth_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#46: regular Agy usage polls and agy_command drop daemon auth env vars."""
    for var in DROPPED_PROBE_ENV:
        monkeypatch.setenv(var, f"leak-{var}")
    _, default_env = agy_command(str(tmp_path))
    for var in DROPPED_PROBE_ENV:
        assert var not in default_env

    home = tmp_path / "agy-home"
    tok_path = home / AGY_TOKEN_FILE
    tok_path.parent.mkdir(parents=True, mode=0o700)
    tok_path.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at",
                    "refresh_token": "rt",
                    "expiry": "2030-01-01T00:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok_path, 0o600)
    seen_file = tmp_path / "seen_env.json"
    script = tmp_path / "fake_agy.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        f"leaked = [k for k in {list(DROPPED_PROBE_ENV)!r} if k in os.environ]\n"
        f"open({str(seen_file)!r}, 'w').write(json.dumps(leaked))\n"
        "bucket = {'id': 'gemini-5h', 'window': '5h',\n"
        "          'remaining_fraction': 0.9, 'reset_time': None}\n"
        "data = {'groups': [{'name': 'Gemini', 'buckets': [bucket]}]}\n"
        "print(json.dumps({'command': {'name': 'usage', 'data': data}}))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag-1", "agy"), str(home)),
        parse_config({}),
        command=lambda h: ([str(script)], dict(os.environ, HOME=h)),
        clock=lambda: 1_750_000_000.0,
    )
    snap = adapter.read_usage(force=False)
    assert snap.health == "healthy"
    assert json.loads(seen_file.read_text(encoding="utf-8")) == []


def test_temporary_refresh_failure_recovers_on_next_poll(tmp_path: Path) -> None:
    """#51: transient RefreshError does not stick needs_login; next poll recovers."""
    clock = FakeClock()
    home_cl = tmp_path / "cl-home"
    home_cl.mkdir(mode=0o700)
    (home_cl / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-1",
                    "refreshToken": "rt-1",
                    "expiresAt": int((clock() + 10) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    cl_adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(home_cl)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: (["/nonexistent/claude-missing"], {"CLAUDE_CONFIG_DIR": h}),
        clock=clock,
    )
    with pytest.raises(RefreshError) as cl_exc:
        cl_adapter.issue_credential()
    assert cl_exc.value.needs_login is False

    home_cx = tmp_path / "cx-home"
    home_cx.mkdir(mode=0o700)
    (home_cx / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "cx-at", "refresh_token": "cx-rt"}}),
        encoding="utf-8",
    )
    cx_adapter = CodexAdapter(
        AccountConfig(AccountSpec("cx-1", "codex"), str(home_cx)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: (["/nonexistent/codex-missing"], {"CODEX_HOME": h}),
        clock=clock,
    )
    with pytest.raises(RefreshError) as cx_exc:
        cx_adapter.issue_credential(LeaseContext(force_refresh=True))
    assert cx_exc.value.needs_login is False

    claude = [
        {"id": aid, "provider": "claude", "home": str(tmp_path / aid)}
        for aid in ("cl-1", "cl-2")
    ]
    cfg = parse_config(_cfg(tmp_path, accounts=claude))
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    fakes["cl-1"].fail_issue = True
    out = eng.acquire(
        "px", "l1", AcquireRequest("claude", "long", "px", current_account_id="cl-1")
    )
    assert out.ok and out.lease is not None and out.lease.account_id == "cl-2"
    assert eng.snapshot().snapshots["cl-1"].health == "error"

    fakes["cl-1"].fail_issue = False
    eng.tick()
    assert eng.snapshot().snapshots["cl-1"].health == "healthy"
    eng.close()
