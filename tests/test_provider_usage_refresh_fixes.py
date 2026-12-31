"""Regression tests for provider usage, refresh, login, and home-path fixes."""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest
from _contribute_helpers import codex_jwt
from _reset_credit_helpers import NOW, seed_codex_home, write_script

import cliproxycli.providers.agy as agy_mod
import cliproxycli.providers.base as base_mod
import cliproxycli.providers.codex as codex_mod
from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec, Provider
from cliproxycli.providers._claude_stream import ClaudeStream
from cliproxycli.providers._codex_rpc import CodexServer, run_codex_turn
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter, _json_lines
from cliproxycli.providers.base import (
    LOGIN,
    LeaseContext,
    RefreshError,
    rpc_refresh_needs_login,
    token_hash,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.providers.login_files import AgyToken, CodexAuth
from cliproxycli.providers.normalize import AgyBucket, AgyUsage, normalize_agy_usage

SIGN_KEY = b"0123456789abcdef0123456789abcdef"


def _write_agy_token(home: Path, *, access: str, plan: str) -> Path:
    tok = home / AGY_TOKEN_FILE
    tok.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": access,
                    "refresh_token": "fake-rt-unique-value",
                    "expiry": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 3600.0)
                    ),
                },
                "id_token_email": "user@test.invalid",
                "auth_method": plan,
            }
        ),
        encoding="utf-8",
    )
    tok.chmod(0o600)
    return tok


def test_claude_adapter_rejects_dot_claude_before_touching_fs(tmp_path: Path) -> None:
    cfg = parse_config({})
    missing = tmp_path / ".claude"
    with pytest.raises(ValueError, match="\\.claude"):
        ClaudeAdapter(AccountConfig(AccountSpec("cl", "claude"), str(missing)), cfg)
    assert not missing.exists()

    existing = tmp_path / "existing" / ".claude"
    existing.mkdir(parents=True)
    existing.chmod(0o755)
    with pytest.raises(ValueError, match="\\.claude"):
        ClaudeAdapter(AccountConfig(AccountSpec("cl", "claude"), str(existing)), cfg)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755

    alias = tmp_path / "alias"
    alias.symlink_to(existing)
    with pytest.raises(ValueError, match="\\.claude"):
        ClaudeAdapter(AccountConfig(AccountSpec("cl", "claude"), str(alias)), cfg)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o755


def test_unreadable_installation_id_is_replaced(tmp_path: Path) -> None:
    home = tmp_path / "agy-1"
    token = _write_agy_token(home, access="at-original", plan="consumer")
    id_file = token.parent / "installation_id"
    id_file.write_bytes(b"\xff")
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        parse_config({}),
        clock=lambda: NOW,
    )
    machine_ids = adapter.issue_credential().machine_ids
    assert machine_ids == {"agy_installation_id": id_file.read_text(encoding="ascii")}


def test_agy_force_refresh_rejects_unchanged_token(tmp_path: Path) -> None:
    cfg = parse_config({})
    ctx = LeaseContext(force_refresh=True)
    home = tmp_path / "agy-1"
    tok = _write_agy_token(home, access="at-original", plan="consumer")
    orig_bytes = tok.read_bytes()

    failing = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        cfg,
        command=lambda h: (["/bin/false"], {"HOME": h}),
        clock=lambda: NOW,
    )
    before = failing.issue_credential()
    assert before.access_token == "at-original"
    with pytest.raises(RefreshError) as err_fail:
        failing.issue_credential(ctx)
    assert err_fail.value.needs_login is False
    assert tok.read_bytes() == orig_bytes

    no_rotate = write_script(
        tmp_path / "agy_no_rotate.py",
        """
import json
print(json.dumps({
    "status": "SUCCESS",
    "command": {"name": "usage", "data": {"groups": []}},
}))
""",
    )
    near = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        cfg,
        command=lambda h: ([str(no_rotate)], {"HOME": h}),
        clock=lambda: NOW + 3120.0,
    )
    with pytest.raises(RuntimeError, match="remains near expiry"):
        near.issue_credential()

    revoked = write_script(
        tmp_path / "agy_revoked.py",
        """
import json, sys
print(json.dumps({"status": "ERROR", "error": "invalid_grant"}))
sys.exit(1)
""",
    )
    logged_out = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        cfg,
        command=lambda h: ([str(revoked)], {"HOME": h}),
        clock=lambda: NOW,
    )
    with pytest.raises(RefreshError) as err_login:
        logged_out.issue_credential(ctx)
    assert err_login.value.needs_login is True


@pytest.mark.parametrize(
    ("error", "message", "needs_login"),
    [
        ("invalid_grant", None, True),
        ("timeout", None, False),
        (None, {"type": "assistant", "error": "authentication_failed"}, True),
        (None, {"type": "result", "is_error": True, "api_error_status": 401}, True),
        (None, {"type": "system", "subtype": "init", "note": "invalid_grant"}, False),
    ],
)
def test_claude_refresh_classifies_auth_vs_transient_errors(
    tmp_path: Path, error: str | None, message: dict[str, Any] | None, needs_login: bool
) -> None:
    script = f"""
import json, sys
request = json.loads(sys.stdin.readline())
error, message = {error!r}, {message!r}
reply = {{"request_id": request["request_id"], "error": error, "response": {{}},
         "subtype": "error" if error else "success"}}
print(json.dumps({{"type": "control_response", "response": reply}}), flush=True)
if message:
    print(json.dumps(message), flush=True)
"""
    home = tmp_path / "cl"
    home.mkdir(mode=0o700)
    orig_exp = int((NOW + 3600.0) * 1000)
    cred = home / ".credentials.json"
    cred.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "fake-at",
                    "refreshToken": "fake-rt",
                    "expiresAt": orig_exp,
                }
            }
        ),
        encoding="utf-8",
    )
    cred.chmod(0o600)
    ctx = LeaseContext(force_refresh=True)
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(home)),
        parse_config({}),
        command=lambda h: ([sys.executable, "-c", script], {"HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=2.0,
    )
    with pytest.raises(RefreshError) as exc_info:
        adapter.issue_credential(ctx)
    assert exc_info.value.needs_login is needs_login
    assert (
        json.loads(cred.read_text(encoding="utf-8"))["claudeAiOauth"]["expiresAt"]
        == orig_exp
    )


def test_rpc_refresh_needs_login_ignores_codex_login_command_prose() -> None:
    for msg in (
        "timeout contacting Codex login service",
        "Codex login service unavailable",
        "Could not run `codex login status`",
        "Failed to run codex login -c analytics.enabled=false: timeout",
        "Run `codex login` to continue",
    ):
        assert rpc_refresh_needs_login({"error": {"message": msg}}) is False

    for msg in (
        "invalid_grant",
        "Your refresh token was revoked. Please log out and sign in again.",
        "chatgpt authentication required to read rate limits",
        "Login required: please run codex login",
    ):
        assert rpc_refresh_needs_login({"error": {"message": msg}}) is True


def test_fallback_plan_updates_across_providers_until_authoritative(
    tmp_path: Path,
) -> None:
    cfg = parse_config({})

    ag_home = tmp_path / "ag"
    ag_tier = tmp_path / "ag_tier.txt"
    ag_tier.write_text("", encoding="utf-8")
    ag_script = write_script(
        tmp_path / "fake_ag.py",
        f"""
import json
tier = open({str(ag_tier)!r}).read().strip()
data = {{"groups": [{{"name": "Gemini", "buckets": [{{
    "id": "gemini-5h",
    "window": "5h",
    "remaining_fraction": 0.9,
    "reset_time": "2099-01-01T00:00:00Z",
}}]}}]}}
if tier:
    data["current_tier"] = {{"name": tier}}
print(json.dumps({{"status": "SUCCESS", "command": {{"name": "usage", "data": data}}}}))
""",
    )
    ag = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(ag_home)),
        cfg,
        command=lambda h: ([str(ag_script)], {"HOME": h}),
        clock=lambda: NOW,
    )
    _write_agy_token(ag_home, access="at-1", plan="first")
    ag.issue_credential()
    assert ag.metadata().plan == "first"
    _write_agy_token(ag_home, access="at-1", plan="second")
    ag.issue_credential()
    assert ag.metadata().plan == "second"
    ag_tier.write_text("Ultra", encoding="utf-8")
    assert ag.read_usage().health == "healthy"
    assert ag.metadata().plan == "Ultra"
    _write_agy_token(ag_home, access="at-1", plan="third")
    ag.issue_credential()
    assert ag.metadata().plan == "Ultra"

    cx_home = tmp_path / "cx"
    cx_plan = tmp_path / "cx_plan.txt"
    cx_plan.write_text("", encoding="utf-8")
    cx_script = write_script(
        tmp_path / "fake_cx.py",
        f"""
import json, sys
plan = open({str(cx_plan)!r}).read().strip()
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        print(json.dumps({{"id": msg["id"], "result": {{}}}}), flush=True)
    elif msg["method"] == "account/rateLimits/read":
        rl = {{"limitId": "codex", "primary": {{
            "usedPercent": 10, "resetsAt": 1750018000, "windowDurationMins": 300
        }}}}
        if plan:
            rl["planType"] = plan
        out = {{"id": msg["id"], "result": {{"rateLimits": rl}}}}
        print(json.dumps(out), flush=True)
""",
    )
    cx = CodexAdapter(
        AccountConfig(AccountSpec("cx", "codex"), str(cx_home)),
        cfg,
        command=lambda h: ([str(cx_script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
    )
    seed_codex_home(cx_home, plan="plus")
    assert cx.read_usage().health == "healthy"
    assert cx.metadata().plan == "plus"
    seed_codex_home(cx_home, plan="pro")
    assert cx.read_usage().health == "healthy"
    assert cx.metadata().plan == "pro"
    cx_plan.write_text("team", encoding="utf-8")
    assert cx.read_usage().health == "healthy"
    assert cx.metadata().plan == "team"
    seed_codex_home(cx_home, plan="free")
    cx.issue_credential()
    assert cx.metadata().plan == "team"


def test_claude_refresh_account_error_not_login_and_shutdown_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = parse_config({})
    home = tmp_path / "cl"
    home.mkdir(mode=0o700)
    (home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "old-tok",
                    "refreshToken": "old-rt",
                    "expiresAt": int((NOW - 10) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    disabled_script = write_script(
        tmp_path / "cl_disabled.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request":
        rid = msg["request_id"]
        ok = {"subtype": "success", "request_id": rid, "response": {}}
        print(json.dumps({"type": "control_response", "response": ok}), flush=True)
        print(
            json.dumps({"type": "assistant", "error": "oauth_org_not_allowed"}),
            flush=True,
        )
        res = {"type": "result", "is_error": True, "api_error_status": 401}
        print(json.dumps(res), flush=True)
        break
""",
    )
    cl = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(home)),
        cfg,
        command=lambda h: ([str(disabled_script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
    )
    with pytest.raises(RefreshError) as exc:
        cl.issue_credential()
    assert not exc.value.needs_login

    shutdown_script = write_script(
        tmp_path / "cl_shutdown.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request":
        rid = msg["request_id"]
        err = {"subtype": "error", "request_id": rid, "error": "transient"}
        print(json.dumps({"type": "control_response", "response": err}), flush=True)
for _ in sys.stdin:
    pass
print(json.dumps({"type": "error", "error": "invalid_grant"}), flush=True)
""",
    )
    receive = ClaudeStream._on_message

    def delayed_receive(stream: ClaudeStream, msg: dict[str, Any]) -> None:
        if msg.get("type") == "error":
            stream.proc.wait(timeout=2)
            time.sleep(0.2)
        receive(stream, msg)

    monkeypatch.setattr(ClaudeStream, "_on_message", delayed_receive)
    cl2 = ClaudeAdapter(
        AccountConfig(AccountSpec("cl2", "claude"), str(home)),
        cfg,
        command=lambda h: ([str(shutdown_script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
    )
    with pytest.raises(RefreshError) as exc2:
        cl2.issue_credential()
    assert exc2.value.needs_login

    ag_home = tmp_path / "ag_ws"
    ag = AgyAdapter(
        AccountConfig(AccountSpec("agws", "agy"), str(ag_home)),
        cfg,
        clock=lambda: NOW,
    )
    _write_agy_token(ag_home, access="at-1", plan="Pro")
    ag.issue_credential()
    _write_agy_token(ag_home, access="at-1", plan="   ")
    ag.issue_credential()
    assert ag.metadata().plan == "Pro"


def test_agy_force_refresh_requires_new_access_token(tmp_path: Path) -> None:
    tok = _write_agy_token(tmp_path, access="original", plan="consumer")
    script = f"""
import json, pathlib
path = pathlib.Path({str(tok)!r})
doc = json.loads(path.read_text())
doc["token"]["expiry"] = "2099-01-01T00:00:00Z"
path.write_text(json.dumps(doc))
"""
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(tmp_path)),
        parse_config({}),
        command=lambda h: ([sys.executable, "-c", script], {"HOME": h}),
        clock=lambda: NOW,
    )
    ctx = LeaseContext(force_refresh=True)
    with pytest.raises(RefreshError) as exc:
        adapter.issue_credential(ctx)
    assert not exc.value.needs_login


def test_codex_send_failure_has_no_reply(tmp_path: Path) -> None:
    script = """
import json, os, sys
request = json.loads(sys.stdin.readline())
os.close(0)
print(json.dumps({"id": request["id"], "result": {}}), flush=True)
"""
    server = CodexServer([sys.executable, "-c", script], {}, str(tmp_path), None)
    end = time.monotonic() + 3
    try:
        assert server.call("initialize", {}, end) == {}
        assert server.call("account/read", {"refreshToken": True}, end) is None
        assert server.last_reply is None
    finally:
        server.close(end)


@pytest.mark.parametrize(
    ("init_error", "result", "outcome", "reason"),
    [
        ("invalid_grant", {}, "login", "authentication required"),
        ("timeout", {}, "failed", "did not start"),
        (None, {"error": "invalid_grant"}, "login", "authentication required"),
        (None, {"api_error_status": 401}, "login", "api_error_status 401"),
    ],
)
def test_claude_probe_reports_only_observed_auth_status(
    tmp_path: Path,
    init_error: str | None,
    result: dict[str, Any],
    outcome: str,
    reason: str,
) -> None:
    script = f"""
import json, sys
request = json.loads(sys.stdin.readline())
error = {init_error!r}
reply = {{"request_id": request["request_id"], "error": error,
         "subtype": "error" if error else "success"}}
print(json.dumps({{"type": "control_response", "response": reply}}), flush=True)
if not error:
    sys.stdin.readline()
    print(json.dumps(dict({result!r}, type="result", is_error=True)), flush=True)
"""
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(tmp_path)),
        parse_config({}),
        command=lambda h: ([sys.executable, "-c", script], {"HOME": h}),
        run_timeout_s=3,
    )
    status, snapshot, why = adapter.probe()
    assert (status, why) == (outcome, reason)
    if outcome == "login":
        assert snapshot is not None and snapshot.health == "needs_login"
        assert snapshot.error_detail == reason


def test_normalize_agy_usage_empty_returns_unknown_and_json_lines_recursion() -> None:
    empty = normalize_agy_usage("ag", AgyUsage(buckets=(), read_at=NOW))
    assert empty.health == "unknown"
    other = AgyBucket("Gemini", "gemini-1d", "daily", 0.5, None)
    only_other = normalize_agy_usage("ag", AgyUsage(buckets=(other,), read_at=NOW))
    assert only_other.health == "unknown"

    deep = "[" * 5000 + "]" * 5000
    assert list(_json_lines(f'{deep}\n{{"ok": true}}\n')) == [{"ok": True}]


def test_agy_token_read_restore_fifo_symlink_and_surrogate_sha(tmp_path: Path) -> None:
    home = tmp_path / "ag-fifo"
    tok_path = home / AGY_TOKEN_FILE
    tok_path.parent.mkdir(parents=True, mode=0o700)
    os.mkfifo(tok_path)
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(home)),
        parse_config({}),
        clock=lambda: NOW,
    )
    with pytest.raises(OSError):
        adapter._read_token()

    orig = AgyToken(b"{}", {"token": {"access_token": "a", "refresh_token": "r\ud800"}})
    assert len(orig.refresh_sha) == 12
    assert orig.who == orig.refresh_sha
    adapter._restore_if_unchanged_locked(str(tok_path), "2020-01-01T00:00:00Z", orig)

    real_tok = tmp_path / "real-agy-token"
    real_tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at-sym",
                    "refresh_token": "rt-sym",
                    "expiry": "2099-01-01T00:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    real_tok.chmod(0o600)
    tok_path.unlink()
    tok_path.symlink_to(real_tok)
    loaded = adapter._read_token()
    assert loaded is not None and loaded.access == "at-sym"


def test_agy_run_argv_suppresses_process_lookup_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(tmp_path)),
        parse_config({}),
        run_timeout_s=0.05,
    )

    def raise_lookup(_pid: int, _sig: int) -> None:
        raise ProcessLookupError("already gone")

    monkeypatch.setattr(os, "killpg", raise_lookup)
    with base_mod.run_lock(str(tmp_path)) as lock_fd:
        rc, out = adapter._run_argv(
            lock_fd,
            [sys.executable, "-c", "import time; time.sleep(0.2)"],
            {},
            cwd=str(tmp_path),
        )
    assert (rc, out) == (None, "")


def test_agy_and_codex_single_run_lock_per_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ag_home = tmp_path / "ag-lock"
    _write_agy_token(ag_home, access="at-1", plan="consumer")
    ag_script = write_script(
        tmp_path / "ag_lock.py",
        """
import json, sys
if "--print=hi" in sys.argv:
    print(json.dumps({"status": "SUCCESS"}))
else:
    b = {
        "id": "gemini-5h",
        "window": "5h",
        "remaining_fraction": 0.9,
        "reset_time": None,
    }
    data = {"groups": [{"name": "Gemini", "buckets": [b]}]}
    print(json.dumps({"command": {"name": "usage", "data": data}}))
""",
    )
    ag = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(ag_home)),
        parse_config({}),
        command=lambda h: ([str(ag_script)], {"HOME": h}),
        clock=lambda: NOW,
    )

    cx_home = tmp_path / "cx-lock"
    seed_codex_home(cx_home, plan="plus")
    cx_script = write_script(
        tmp_path / "cx_lock.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    rid, m = msg["id"], msg["method"]
    if m == "initialize":
        print(json.dumps({"id": rid, "result": {}}), flush=True)
    elif m == "account/rateLimits/read":
        prim = {"usedPercent": 10, "resetsAt": 1750018000, "windowDurationMins": 300}
        rl = {"limitId": "codex", "primary": prim}
        print(json.dumps({"id": rid, "result": {"rateLimits": rl}}), flush=True)
    elif m == "thread/start":
        print(json.dumps({"id": rid, "result": {"thread": {"id": "t1"}}}), flush=True)
    elif m == "turn/start":
        print(json.dumps({"id": rid, "result": {"turn": {"id": "u1"}}}), flush=True)
        done = {
            "method": "turn/completed",
            "params": {"threadId": "t1", "turn": {"id": "u1", "status": "completed"}},
        }
        print(json.dumps(done), flush=True)
""",
    )
    cx = CodexAdapter(
        AccountConfig(AccountSpec("cx", "codex"), str(cx_home)),
        parse_config({}),
        command=lambda h: ([str(cx_script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
    )

    locks = 0
    orig = base_mod.run_lock

    def count_lock(path: str) -> Any:
        nonlocal locks
        locks += 1
        return orig(path)

    monkeypatch.setattr(base_mod, "run_lock", count_lock)
    monkeypatch.setattr(agy_mod, "run_lock", count_lock)
    monkeypatch.setattr(codex_mod, "run_lock", count_lock)

    for call in (
        ag.read_usage,
        ag.issue_credential,
        cx.read_usage,
        cx.issue_credential,
        cx.probe,
    ):
        locks = 0
        call()
        assert locks == 1


def test_claude_corrupt_cfg_fails_closed_refresh_restores_and_disabled_exits_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "cl-fixes"
    home.mkdir(mode=0o700)
    (home / ".claude.json").write_text("{corrupt", encoding="utf-8")
    orig_exp = int((NOW + 7200.0) * 1000)
    cred_path = home / ".credentials.json"
    cred_path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "tok-1",
                    "refreshToken": "rt-1",
                    "expiresAt": orig_exp,
                }
            }
        ),
        encoding="utf-8",
    )
    invoked = 0

    def cmd(h: str) -> tuple[list[str], dict[str, str]]:
        nonlocal invoked
        invoked += 1
        return ["/bin/false"], {"CLAUDE_CONFIG_DIR": h}

    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(home)),
        parse_config({}),
        command=cmd,
        clock=lambda: NOW,
    )
    assert adapter.read_usage(force=True).health == "unknown"
    assert invoked == 0

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("stream exploded")

    monkeypatch.setattr(adapter, "_open_stream", boom)
    with pytest.raises(RuntimeError, match="stream exploded"):
        adapter.issue_credential(LeaseContext(force_refresh=True))
    restored = json.loads(cred_path.read_text(encoding="utf-8"))
    assert restored["claudeAiOauth"]["expiresAt"] == orig_exp

    disabled_script = write_script(
        tmp_path / "cl_disabled_hang.py",
        """
import json, sys, time
req = json.loads(sys.stdin.readline())
ok = {"subtype": "success", "request_id": req["request_id"], "response": {}}
print(json.dumps({"type": "control_response", "response": ok}), flush=True)
print(json.dumps({"type": "assistant", "error": "account_on_hold"}), flush=True)
time.sleep(5.0)
""",
    )
    stream = ClaudeStream([str(disabled_script)], {}, str(tmp_path), None)
    try:
        end = time.monotonic() + 4.0
        assert stream.init(end) == {}
        t0 = time.monotonic()
        stream.wait_until_changed(lambda: False, end)
        assert time.monotonic() - t0 < 1.5
        assert not stream.needs_login()
    finally:
        stream.close(time.monotonic() + 2.0)


def test_codex_jwt_fallback_owner_and_rpc_auth_errors_on_start(
    tmp_path: Path,
) -> None:
    at = codex_jwt(
        {"https://api.openai.com/auth": {"chatgpt_account_id": "jwt-acct-9"}}
    )
    idt = codex_jwt({"https://api.openai.com/auth": {"chatgpt_user_id": "jwt-user-7"}})
    auth = CodexAuth({"access_token": at, "id_token": idt})
    assert auth.chatgpt_account_id == "jwt-acct-9"
    assert auth.workspace == token_hash("jwt-acct-9")
    assert auth.owner == token_hash("jwt-acct-9/jwt-user-7")

    at_with_user = codex_jwt(
        {
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "jwt-acct-9",
                "chatgpt_user_id": "jwt-user-7",
            }
        }
    )
    auth_access_only = CodexAuth({"access_token": at_with_user})
    assert auth_access_only.owner == token_hash("jwt-acct-9/jwt-user-7")

    for fail_method in ("thread/start", "turn/start"):
        script = write_script(
            tmp_path / f"cx_auth_{fail_method.replace('/', '_')}.py",
            f"""
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    rid, m = msg["id"], msg["method"]
    if m == "initialize":
        print(json.dumps({{"id": rid, "result": {{}}}}), flush=True)
    elif m == {fail_method!r}:
        err = {{"code": 401, "message": "unauthorized"}}
        print(json.dumps({{"id": rid, "error": err}}), flush=True)
    elif m == "thread/start":
        res = {{"thread": {{"id": "t1"}}}}
        print(json.dumps({{"id": rid, "result": res}}), flush=True)
""",
        )
        server = CodexServer([str(script)], {}, str(tmp_path), None)
        end = time.monotonic() + 5.0
        try:
            assert server.start(end)
            outcome, why = run_codex_turn(server, str(tmp_path), None, end)
            assert outcome == LOGIN
            assert why == f"{fail_method} unauthorized"
        finally:
            server.close(end)


@pytest.mark.parametrize("provider", ["claude", "other"])
def test_installation_id_rejects_unsupported_provider(
    tmp_path: Path, provider: str
) -> None:
    home = str(tmp_path)
    with base_mod.run_lock(home), pytest.raises(ValueError, match="unsupported"):
        base_mod._ensure_installation_id_locked(cast(Provider, provider), home)


def test_in_place_relogin_resets_stale_metadata_across_providers(
    tmp_path: Path,
) -> None:
    cfg = parse_config({})

    ag_home = tmp_path / "ag-relogin"
    ag_tok = _write_agy_token(ag_home, access="at-1", plan="consumer")
    ag_script = write_script(
        tmp_path / "ag_relogin.py",
        """
import json
b = {
    "id": "gemini-5h",
    "window": "5h",
    "remaining_fraction": 0.8,
    "reset_time": None,
}
data = {
    "current_tier": {"name": "Ultra"},
    "groups": [{"name": "Gemini", "buckets": [b]}],
}
print(json.dumps({"command": {"name": "usage", "data": data}}))
""",
    )
    ag = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(ag_home)),
        cfg,
        command=lambda h: ([str(ag_script)], {"HOME": h}),
        clock=lambda: NOW,
    )
    assert ag.read_usage().health == "healthy"
    assert ag.metadata().email == "user@test.invalid"
    assert ag.metadata().plan == "Ultra"
    ag_tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at-2",
                    "refresh_token": "fake-rt-second-user",
                    "expiry": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 3600.0)
                    ),
                },
                "auth_method": "free",
            }
        ),
        encoding="utf-8",
    )
    ag_tok.chmod(0o600)
    ag.issue_credential()
    assert ag.metadata().email is None
    assert ag.metadata().plan == "free"

    cl_home = tmp_path / "cl-relogin"
    cl_home.mkdir(mode=0o700)
    (cl_home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "u1",
                    "organizationUuid": "o1",
                    "emailAddress": "alice@example.test",
                }
            }
        ),
        encoding="utf-8",
    )
    (cl_home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-1",
                    "refreshToken": "rt-1",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "subscriptionType": "max",
                    "rateLimitTier": "default_claude_max_20x",
                }
            }
        ),
        encoding="utf-8",
    )
    cl_script = write_script(
        tmp_path / "cl_relogin.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") != "control_request":
        continue
    rid = msg["request_id"]
    sub = msg["request"]["subtype"]
    acct = {"email": "alice@example.test", "subscriptionType": "team"}
    resp = {"account": acct} if sub == "initialize" else {"rate_limits_available": 0}
    out = {"request_id": rid, "subtype": "success", "response": resp}
    print(json.dumps({"type": "control_response", "response": out}), flush=True)
""",
    )
    cl = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(cl_home)),
        cfg,
        command=lambda h: ([str(cl_script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
    )
    cl.read_usage()
    assert (cl.metadata().email, cl.metadata().org, cl.metadata().plan) == (
        "alice@example.test",
        "o1",
        "team",
    )
    (cl_home / ".claude.json").write_text(
        json.dumps({"oauthAccount": {"accountUuid": "u2"}}), encoding="utf-8"
    )
    (cl_home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-2",
                    "refreshToken": "rt-2",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "subscriptionType": "pro",
                }
            }
        ),
        encoding="utf-8",
    )
    cl.issue_credential()
    assert (cl.metadata().email, cl.metadata().org, cl.metadata().plan) == (
        None,
        None,
        "pro",
    )

    cx_home = tmp_path / "cx-relogin"
    seed_codex_home(cx_home, plan="plus")
    cx_script = write_script(
        tmp_path / "cx_relogin.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    rid, m = msg["id"], msg["method"]
    if m == "initialize":
        print(json.dumps({"id": rid, "result": {}}), flush=True)
    elif m == "account/rateLimits/read":
        prim = {"usedPercent": 10, "resetsAt": 1750018000, "windowDurationMins": 300}
        rl = {"limitId": "codex", "planType": "team", "primary": prim}
        print(json.dumps({"id": rid, "result": {"rateLimits": rl}}), flush=True)
""",
    )
    cx = CodexAdapter(
        AccountConfig(AccountSpec("cx", "codex"), str(cx_home)),
        cfg,
        command=lambda h: ([str(cx_script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
    )
    assert cx.read_usage().health == "healthy"
    assert cx.metadata().plan == "team"
    new_at = codex_jwt(
        {
            "exp": int(NOW + 7200),
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct-other",
                "chatgpt_plan_type": "free",
            },
        }
    )
    (cx_home / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": new_at,
                    "id_token": codex_jwt({}),
                    "refresh_token": "rt-other",
                    "account_id": "acct-other",
                }
            }
        ),
        encoding="utf-8",
    )
    cx.issue_credential()
    assert cx.metadata().email is None
    assert cx.metadata().plan == "free"
