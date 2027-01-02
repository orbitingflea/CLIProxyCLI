"""Tests for provider usage-read auth/disabled failover and post-refresh checks."""

from __future__ import annotations

import json
import os
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import codex_jwt
from _reset_credit_helpers import NOW, seed_claude_home, seed_codex_home, write_script
from test_daemon_pool import SIGN_KEY, FakeClock, _cfg

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import PoolEvent, PoolOptions
from cliproxycli.model import AccountSpec, AcquireRequest, ForcedSwitch
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import (
    LOGIN,
    LeaseContext,
    ProviderCommands,
    RefreshError,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.reset_claims import ResetClaims


def _write_agy_token(
    home: Path,
    *,
    access: str,
    refresh: str,
    email: str,
    expires_at: float = NOW + 3600.0,
) -> Path:
    tok = home / AGY_TOKEN_FILE
    tok.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": access,
                    "refresh_token": refresh,
                    "expiry": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires_at)
                    ),
                },
                "id_token_email": email,
                "auth_method": "consumer",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok, 0o600)
    return tok


def _claude_script(
    tmp_path: Path, state_path: Path, name: str = "fake_claude_failover.py"
) -> Path:
    return write_script(
        tmp_path / name,
        f"""
import json, os, sys
home = os.environ["CLAUDE_CONFIG_DIR"]
state = json.loads(open({str(state_path)!r}, encoding="utf-8").read())
def emit(obj):
    print(json.dumps(obj), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") != "control_request":
        continue
    rid = msg["request_id"]
    sub = msg["request"]["subtype"]
    if sub == "initialize":
        if "init_error" in state:
            emit({{"type": "control_response", "response": {{
                "request_id": rid, "subtype": "error", "error": state["init_error"]
            }}}})
            for frame in state.get("frames", []):
                emit(frame)
            continue
        if "refresh_token" in state:
            p = os.path.join(home, ".credentials.json")
            doc = json.loads(open(p, encoding="utf-8").read())
            doc["claudeAiOauth"]["accessToken"] = state["refresh_token"]
            doc["claudeAiOauth"]["expiresAt"] = state["refresh_expires_ms"]
            open(p, "w", encoding="utf-8").write(json.dumps(doc))
        emit({{"type": "control_response", "response": {{
            "request_id": rid, "subtype": "success", "response": {{}}
        }}}})
    elif sub == "get_usage":
        if state.get("clear_creds"):
            p = os.path.join(home, ".credentials.json")
            open(p, "w", encoding="utf-8").write(json.dumps({{}}))
        for frame in state.get("frames", []):
            emit(frame)
        if "usage_error" in state:
            emit({{"type": "control_response", "response": {{
                "request_id": rid, "subtype": "error", "error": state["usage_error"]
            }}}})
        elif state.get("usage_unavailable"):
            emit({{"type": "control_response", "response": {{
                "request_id": rid,
                "subtype": "success",
                "response": {{"rate_limits_available": False}},
            }}}})
        else:
            emit({{"type": "control_response", "response": {{
                "request_id": rid,
                "subtype": "success",
                "response": {{
                    "rate_limits_available": True,
                    "rate_limits": {{
                        "five_hour": {{
                            "utilization": 10.0,
                            "resets_at": "2026-07-01T00:00:00Z",
                        }},
                    }},
                }},
            }}}})
""",
    )


def _codex_script(
    tmp_path: Path, state_path: Path, name: str = "fake_codex_failover.py"
) -> Path:
    return write_script(
        tmp_path / name,
        f"""
import json, os, sys
home = os.environ["CODEX_HOME"]
state = json.loads(open({str(state_path)!r}, encoding="utf-8").read())
def emit(obj):
    print(json.dumps(obj), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    rid, meth = msg["id"], msg["method"]
    if meth == "initialize":
        if "init_error" in state:
            emit({{"id": rid, "error": state["init_error"]}})
        else:
            emit({{"id": rid, "result": {{}}}})
    elif meth == "account/rateLimits/read":
        if state.get("clear_auth"):
            p = os.path.join(home, "auth.json")
            if os.path.exists(p):
                os.unlink(p)
        if "swap_auth" in state:
            p = os.path.join(home, "auth.json")
            open(p, "w", encoding="utf-8").write(json.dumps(state["swap_auth"]))
        if "usage_error" in state:
            emit({{"id": rid, "error": state["usage_error"]}})
        else:
            emit({{"id": rid, "result": {{
                "rateLimits": {{
                    "limitId": "codex",
                    "primary": {{
                        "usedPercent": 15,
                        "resetsAt": {NOW + 3600},
                        "windowDurationMins": 300,
                    }},
                }}
            }}}})
    elif meth == "account/read":
        if "refresh_access" in state:
            p = os.path.join(home, "auth.json")
            doc = json.loads(open(p, encoding="utf-8").read())
            doc["tokens"]["access_token"] = state["refresh_access"]
            open(p, "w", encoding="utf-8").write(json.dumps(doc))
            emit({{"id": rid, "result": {{"ok": True}}}})
        else:
            err = state.get("refresh_error", {{"code": -1, "message": "err"}})
            emit({{"id": rid, "error": err}})
""",
    )


@pytest.mark.parametrize(
    ("state", "expected_health", "expected_persistent", "expected_detail"),
    [
        (
            {"usage_error": "invalid_grant"},
            "needs_login",
            False,
            "authentication required",
        ),
        (
            {"init_error": "HTTP 401 unauthorized"},
            "needs_login",
            False,
            "authentication required",
        ),
        (
            {
                "usage_unavailable": True,
                "frames": [
                    {"type": "result", "is_error": True, "api_error_status": 401}
                ],
            },
            "needs_login",
            False,
            "api_error_status 401",
        ),
        (
            {
                "usage_unavailable": True,
                "frames": [{"type": "assistant", "error": "authentication_failed"}],
            },
            "needs_login",
            False,
            "error authentication_failed",
        ),
        (
            {
                "usage_error": "account_on_hold",
                "frames": [
                    {"type": "result", "is_error": True, "api_error_status": 401}
                ],
            },
            "error",
            True,
            "error account_on_hold",
        ),
        (
            {
                "usage_unavailable": True,
                "frames": [{"type": "assistant", "error": "oauth_org_not_allowed"}],
            },
            "error",
            True,
            "error oauth_org_not_allowed",
        ),
        ({"usage_error": "timeout"}, "unknown", False, None),
        (
            {"usage_error": "transient", "clear_creds": True},
            "needs_login",
            False,
            "credentials cleared",
        ),
    ],
)
def test_claude_read_usage_classifies_auth_disabled_and_transient_errors(
    tmp_path: Path,
    state: dict[str, Any],
    expected_health: str,
    expected_persistent: bool,
    expected_detail: str | None,
) -> None:
    home = tmp_path / "cl"
    seed_claude_home(home)
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    script = _claude_script(tmp_path, state_path)
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(home)),
        parse_config({}),
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )
    snap = adapter.read_usage()
    assert snap.health == expected_health
    assert snap.persistent_error is expected_persistent
    assert snap.error_detail == expected_detail


def test_codex_read_usage_and_init_errors_propagate_needs_login(tmp_path: Path) -> None:
    home = tmp_path / "cx"
    seed_codex_home(home)
    state_path = tmp_path / "state.json"
    script = _codex_script(tmp_path, state_path)
    adapter = CodexAdapter(
        AccountConfig(AccountSpec("cx-1", "codex"), str(home)),
        parse_config({}),
        command=lambda h: ([str(script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    state_path.write_text(
        json.dumps(
            {
                "usage_error": {
                    "code": -32000,
                    "message": "chatgpt authentication required to read rate limits",
                }
            }
        ),
        encoding="utf-8",
    )
    snap = adapter.read_usage()
    assert snap.health == "needs_login"
    assert snap.error_detail == "authentication required"

    state_path.write_text(
        json.dumps({"usage_error": {"code": -32000, "message": "timeout"}}),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "unknown"

    state_path.write_text(
        json.dumps({"init_error": {"code": 401, "message": "invalid_grant"}}),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "needs_login"
    outcome, psnap, why = adapter.probe()
    assert outcome == LOGIN
    assert psnap is not None and psnap.health == "needs_login"
    assert why == "initialize unauthorized"

    with pytest.raises(RefreshError) as exc:
        adapter.issue_credential(LeaseContext(force_refresh=True))
    assert exc.value.needs_login is True

    claim = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "claims.sqlite")))
    assert claim.error == "needs_login"

    state_path.write_text(
        json.dumps(
            {
                "clear_auth": True,
                "usage_error": {"code": -32000, "message": "transient"},
            }
        ),
        encoding="utf-8",
    )
    cleared = adapter.read_usage()
    assert cleared.health == "needs_login"
    assert cleared.error_detail == "credentials cleared"

    seed_codex_home(home)
    swapped_at = codex_jwt(
        {
            "exp": int(NOW + 7200),
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct-new",
                "chatgpt_user_id": "user-new",
            },
        }
    )
    state_path.write_text(
        json.dumps(
            {
                "swap_auth": {
                    "tokens": {
                        "access_token": swapped_at,
                        "refresh_token": "rt-new",
                        "account_id": "acct-new",
                    }
                },
                "usage_error": {"code": 401, "message": "unauthorized"},
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "unknown"


def test_agy_read_usage_detects_rc0_auth_error_and_guards_login_swap(
    tmp_path: Path,
) -> None:
    home = tmp_path / "ag"
    tok = _write_agy_token(home, access="at-1", refresh="rt-1", email="a@example.test")
    mode = tmp_path / "mode.txt"
    script = write_script(
        tmp_path / "fake_agy_rc0.py",
        f"""
import json, os, pathlib
m = open({str(mode)!r}, encoding="utf-8").read().strip()
if m == "swap":
    p = pathlib.Path({str(tok)!r})
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["token"]["refresh_token"] = "rt-2"
    doc["id_token_email"] = "b@example.test"
    p.write_text(json.dumps(doc), encoding="utf-8")
    os.chmod(p, 0o600)
print(json.dumps({{"status": "ERROR", "error": "invalid_grant"}}))
""",
    )
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag-1", "agy"), str(home)),
        parse_config({}),
        command=lambda h: ([str(script)], {"HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    mode.write_text("rc0", encoding="utf-8")
    assert adapter.read_usage().health == "needs_login"

    mode.write_text("swap", encoding="utf-8")
    assert adapter.read_usage().health == "unknown"


def test_claude_and_codex_refresh_reject_already_expired_tokens(tmp_path: Path) -> None:
    cl_home = tmp_path / "cl-exp"
    seed_claude_home(cl_home)
    cl_state = tmp_path / "cl_state.json"
    cl_state.write_text(
        json.dumps(
            {
                "refresh_token": "real-claude-at-expired",
                "refresh_expires_ms": int((NOW - 30.0) * 1000),
            }
        ),
        encoding="utf-8",
    )
    cl_script = _claude_script(tmp_path, cl_state)
    cl = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-exp", "claude"), str(cl_home)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(cl_script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )
    with pytest.raises(RefreshError, match="expired") as cl_exc:
        cl.issue_credential(LeaseContext(force_refresh=True))
    assert cl_exc.value.needs_login is False

    cx_home = tmp_path / "cx-exp"
    seed_codex_home(cx_home)
    expired_jwt = codex_jwt(
        {
            "exp": int(NOW - 30.0),
            "https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"},
        }
    )
    cx_state = tmp_path / "cx_state.json"
    cx_state.write_text(
        json.dumps({"refresh_access": expired_jwt}),
        encoding="utf-8",
    )
    cx_script = _codex_script(tmp_path, cx_state)
    cx = CodexAdapter(
        AccountConfig(AccountSpec("cx-exp", "codex"), str(cx_home)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(cx_script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )
    with pytest.raises(RefreshError, match="expired") as cx_exc:
        cx.issue_credential(LeaseContext(force_refresh=True))
    assert cx_exc.value.needs_login is False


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
