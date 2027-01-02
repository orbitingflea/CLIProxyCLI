"""Tests for provider usage-read auth/disabled failover and post-refresh checks."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import codex_jwt
from _reset_credit_helpers import NOW, seed_claude_home, seed_codex_home, write_script

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import (
    LOGIN,
    LeaseContext,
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
        if state.get("corrupt_creds"):
            p = os.path.join(home, ".credentials.json")
            open(p, "w", encoding="utf-8").write("{{bad")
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
        if state.get("corrupt_auth"):
            p = os.path.join(home, "auth.json")
            open(p, "w", encoding="utf-8").write("{{bad")
        if "swap_auth" in state:
            p = os.path.join(home, "auth.json")
            open(p, "w", encoding="utf-8").write(json.dumps(state["swap_auth"]))
        if "usage_error" in state:
            emit({{"id": rid, "error": state["usage_error"]}})
        elif state.get("empty_result"):
            emit({{"id": rid, "result": {{}}}})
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
            {"clear_creds": True},
            "needs_login",
            False,
            "credentials cleared",
        ),
        (
            {"usage_error": "transient", "clear_creds": True},
            "needs_login",
            False,
            "credentials cleared",
        ),
        (
            {"usage_error": "transient", "corrupt_creds": True},
            "unknown",
            False,
            None,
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
        json.dumps(
            {
                "usage_error": {
                    "code": -32000,
                    "message": (
                        "failed to read rate limits: GET https://chatgpt.com/usage "
                        "failed: 502 Bad Gateway: unauthorized"
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "unknown"

    state_path.write_text(
        json.dumps(
            {
                "usage_error": {
                    "code": -32000,
                    "message": (
                        "failed to read rate limits: GET https://chatgpt.com/usage "
                        "failed: 401 Unauthorized"
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "needs_login"

    state_path.write_text(
        json.dumps(
            {
                "usage_error": {
                    "code": -32000,
                    "message": (
                        "failed to refresh: POST https://auth.openai.com/oauth/token "
                        "failed: 400 Bad Request: invalid_grant"
                    ),
                }
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "needs_login"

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
    state_path.write_text(
        json.dumps({"clear_auth": True, "empty_result": True}),
        encoding="utf-8",
    )
    cleared_empty = adapter.read_usage()
    assert cleared_empty.health == "needs_login"
    assert cleared_empty.error_detail == "credentials cleared"

    seed_codex_home(home)
    state_path.write_text(
        json.dumps(
            {
                "corrupt_auth": True,
                "usage_error": {"code": -32000, "message": "transient"},
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "unknown"

    seed_codex_home(home)
    state_path.write_text(
        json.dumps(
            {
                "swap_auth": {
                    "tokens": {
                        "access_token": "",
                        "refresh_token": "",
                        "account_id": "acct-cx-1",
                    }
                },
                "usage_error": {"code": 401, "message": "unauthorized"},
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "needs_login"

    seed_codex_home(home)
    state_path.write_text(
        json.dumps(
            {
                "swap_auth": {
                    "tokens": {
                        "access_token": "opaque-new-at",
                        "refresh_token": "opaque-new-rt",
                    }
                },
                "usage_error": {"code": 401, "message": "unauthorized"},
            }
        ),
        encoding="utf-8",
    )
    assert adapter.read_usage().health == "unknown"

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
if m == "empty_and_error":
    print(json.dumps({{"command": {{"name": "usage", "data": {{"groups": []}}}}}}))
if m in ("swap", "swap_with_usage"):
    p = pathlib.Path({str(tok)!r})
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["token"]["refresh_token"] = "rt-2"
    doc["id_token_email"] = "b@example.test"
    p.write_text(json.dumps(doc), encoding="utf-8")
    os.chmod(p, 0o600)
if m == "swap_with_usage":
    b = {{
        "id": "b1",
        "window": "5h",
        "remaining_fraction": 0.9,
        "reset_time": "2026-07-01T00:00:00Z",
    }}
    print(json.dumps({{"command": {{"name": "usage", "data": {{"groups": [
        {{"name": "claude", "buckets": [b]}}
    ]}}}}}}))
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

    mode.write_text("empty_and_error", encoding="utf-8")
    assert adapter.read_usage().health == "needs_login"

    mode.write_text("swap", encoding="utf-8")
    assert adapter.read_usage().health == "unknown"

    _write_agy_token(home, access="at-1", refresh="rt-1", email="a@example.test")
    mode.write_text("swap_with_usage", encoding="utf-8")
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
