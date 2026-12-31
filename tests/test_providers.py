"""Unit tests for Claude, Codex, and Agy provider adapters and probes."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import codex_jwt
from _reset_credit_helpers import write_script

import cliproxycli.providers.base as base_mod
import cliproxycli.providers.claude as claude_mod
from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec, Provider
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import USAGE_ARGS, AgyAdapter
from cliproxycli.providers.base import (
    DISABLED,
    LIMITED,
    LOGIN,
    OK,
    LeaseContext,
    RefreshError,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.providers.probes import (
    ProbeResult,
    ProbeScheduler,
    ProbeSetup,
    ProbeTarget,
)

NOW = 1_750_000_000.0


def _acct(aid: str, provider: Provider, home: Path) -> AccountConfig:
    return AccountConfig(AccountSpec(aid, provider), str(home))


def test_claude_adapter_usage_proxy_refresh_and_probes(tmp_path: Path) -> None:
    home = tmp_path / "cl-1"
    home.mkdir(mode=0o700)
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acct-uuid-1",
                    "organizationUuid": "org-uuid-1",
                    "emailAddress": "alice@example.test",
                },
                "cachedUsageUtilization": {"fetchedAtMs": int((NOW - 5) * 1000)},
            }
        ),
        encoding="utf-8",
    )
    (home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "real-claude-at-1",
                    "refreshToken": "real-claude-rt-1",
                    "expiresAt": int((NOW + 100) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    mode_file = tmp_path / "claude_mode.txt"
    mode_file.write_text("ok", encoding="utf-8")
    script = write_script(
        tmp_path / "fake_claude.py",
        f"""
import json, os, sys
home = os.environ["CLAUDE_CONFIG_DIR"]
mode = open({str(mode_file)!r}).read().strip()
is_probe = "--model" in sys.argv
def emit(obj):
    print(json.dumps(obj), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request":
        req = msg["request"]
        rid = msg["request_id"]
        if req["subtype"] == "initialize":
            if not is_probe and mode == "refresh":
                p = os.path.join(home, ".credentials.json")
                doc = json.load(open(p))
                doc["claudeAiOauth"]["accessToken"] = "real-claude-at-2"
                doc["claudeAiOauth"]["expiresAt"] = int(({NOW} + 7200) * 1000)
                open(p, "w").write(json.dumps(doc))
            emit({{
                "type": "control_response",
                "response": {{
                    "request_id": rid, "subtype": "success", "response": {{}}
                }},
            }})
        elif req["subtype"] == "get_usage":
            resp = {{
                "rate_limits_available": True,
                "rate_limits": {{
                    "five_hour": {{
                        "utilization": 25.0, "resets_at": "2025-07-01T00:00:00Z"
                    }},
                    "seven_day": {{
                        "utilization": 40.0, "resets_at": "2025-07-07T00:00:00Z"
                    }},
                    "model_scoped": [{{
                        "display_name": "Sonnet",
                        "utilization": 60.0,
                        "resets_at": "2025-07-07T00:00:00Z",
                    }}],
                }},
            }}
            emit({{
                "type": "control_response",
                "response": {{
                    "request_id": rid, "subtype": "success", "response": resp
                }},
            }})
    elif msg.get("type") == "user":
        if mode == "ok":
            emit({{
                "type": "rate_limit_event",
                "rate_limit_info": {{
                    "status": "allowed",
                    "unifiedWindows": {{
                        "five_hour": {{"utilization": 0.2, "resetsAt": {NOW + 3600}}}
                    }},
                }},
            }})
            emit({{"type": "result", "subtype": "success", "is_error": False}})
        elif mode == "limited":
            emit({{
                "type": "rate_limit_event",
                "rate_limit_info": {{
                    "status": "rejected",
                    "resetsAt": {NOW + 900},
                    "rateLimitType": "five_hour",
                }},
            }})
            emit({{"type": "result", "subtype": "error", "is_error": True}})
        elif mode == "disabled":
            emit({{"type": "assistant", "error": "oauth_org_not_allowed"}})
            emit({{
                "type": "result",
                "subtype": "error",
                "is_error": True,
                "api_error_status": 401,
            }})
        elif mode == "login":
            emit({{
                "type": "result",
                "subtype": "error",
                "is_error": True,
                "api_error_status": 401,
            }})
        break
""",
    )
    cfg = parse_config({"refresh_margin_s": 600.0})
    adapter = ClaudeAdapter(
        _acct("cl-1", "claude", home),
        cfg,
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert snap.windows.five_hour is not None
    assert snap.windows.five_hour.used_fraction == pytest.approx(0.25)
    assert "sonnet" in snap.families
    assert adapter.metadata().email == "alice@example.test"
    assert adapter.metadata().org == "org-uuid-1"

    # Refresh succeeds when expiring within margin and emits placeholder tokens only
    mode_file.write_text("refresh", encoding="utf-8")
    pcred = adapter.issue_credential()
    assert pcred.access_token == "real-claude-at-2"
    assert "real-claude-at-2" not in json.dumps(pcred.payload)
    assert "real-claude-rt-1" not in json.dumps(pcred.payload)
    assert pcred.payload["oauth_account"]["accountUuid"] == "acct-uuid-1"
    assert "claude_user_id" in pcred.machine_ids
    assert "claude_machine_id" in pcred.machine_ids

    # Refresh failure restores expiresAt and raises RefreshError
    mode_file.write_text("norefresh", encoding="utf-8")
    short_adapter = ClaudeAdapter(
        _acct("cl-1", "claude", home),
        cfg,
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=0.15,
    )
    with pytest.raises(RefreshError):
        short_adapter.issue_credential(LeaseContext(force_refresh=True))
    restored = json.loads((home / ".credentials.json").read_text(encoding="utf-8"))
    assert restored["claudeAiOauth"]["expiresAt"] == int((NOW + 7200) * 1000)

    # Probes: ok, limited, disabled, login
    for name, expected in (
        ("ok", OK),
        ("limited", LIMITED),
        ("disabled", DISABLED),
        ("login", LOGIN),
    ):
        mode_file.write_text(name, encoding="utf-8")
        outc, psnap, _why = adapter.probe()
        assert outc == expected
        assert psnap is not None


def test_codex_adapter_usage_proxy_refresh_and_probes(tmp_path: Path) -> None:
    home = tmp_path / "cx-1"
    home.mkdir(mode=0o700)
    at1 = codex_jwt(
        {
            "exp": int(NOW + 100),
            "https://api.openai.com/auth": {"chatgpt_account_id": "chatgpt-acct-1"},
        }
    )
    at2 = codex_jwt(
        {
            "exp": int(NOW + 7200),
            "https://api.openai.com/auth": {"chatgpt_account_id": "chatgpt-acct-1"},
        }
    )
    id_tok = codex_jwt({"email": "bob@example.test"})
    (home / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": at1,
                    "id_token": id_tok,
                    "refresh_token": "real-codex-rt",
                    "account_id": "chatgpt-acct-1",
                }
            }
        ),
        encoding="utf-8",
    )
    mode_file = tmp_path / "codex_mode.txt"
    mode_file.write_text("ok", encoding="utf-8")
    script = write_script(
        tmp_path / "fake_codex.py",
        f"""
import json, os, sys
home = os.environ["CODEX_HOME"]
mode = open({str(mode_file)!r}).read().strip()
def emit(obj):
    print(json.dumps(obj), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    rid, meth = msg["id"], msg["method"]
    if meth == "initialize":
        emit({{"id": rid, "result": {{}}}})
    elif meth == "account/rateLimits/read":
        res = {{
            "rateLimits": {{
                "limitId": "codex",
                "primary": {{
                    "usedPercent": 30,
                    "resetsAt": {NOW + 3600},
                    "windowDurationMins": 300,
                }},
                "secondary": {{
                    "usedPercent": 50,
                    "resetsAt": {NOW + 86400},
                    "windowDurationMins": 10080,
                }},
            }}
        }}
        emit({{"id": rid, "result": res}})
    elif meth == "account/read":
        p = os.path.join(home, "auth.json")
        doc = json.load(open(p))
        doc["tokens"]["access_token"] = {at2!r}
        open(p, "w").write(json.dumps(doc))
        emit({{"id": rid, "result": {{"ok": True}}}})
    elif meth == "thread/start":
        emit({{"id": rid, "result": {{"thread": {{"id": "thr-1"}}}}}})
    elif meth == "turn/start":
        emit({{"id": rid, "result": {{"turn": {{"id": "trn-1"}}}}}})
        if mode == "ok":
            turn = {{"id": "trn-1", "status": "completed"}}
        elif mode == "limited":
            turn = {{
                "id": "trn-1",
                "status": "failed",
                "error": {{"codexErrorInfo": "rateLimitExceeded"}},
            }}
        else:
            turn = {{
                "id": "trn-1",
                "status": "failed",
                "error": {{
                    "codexErrorInfo": {{"unauthorized": {{"httpStatusCode": 401}}}}
                }},
            }}
        emit({{
            "method": "turn/completed",
            "params": {{"threadId": "thr-1", "turn": turn}},
        }})
""",
    )
    cfg = parse_config({"refresh_margin_s": 600.0})
    adapter = CodexAdapter(
        _acct("cx-1", "codex", home),
        cfg,
        command=lambda h: ([str(script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert snap.windows.five_hour is not None
    assert snap.windows.five_hour.used_fraction == pytest.approx(0.30)
    assert snap.windows.seven_day is not None
    assert snap.windows.seven_day.used_fraction == pytest.approx(0.50)

    # Refresh triggers and emits placeholder JWT with real non-secret account_id
    pcred = adapter.issue_credential()
    assert pcred.access_token == at2
    assert pcred.chatgpt_account_id == "chatgpt-acct-1"
    assert pcred.payload["tokens"]["account_id"] == "chatgpt-acct-1"
    assert at2 not in json.dumps(pcred.payload)
    assert id_tok not in json.dumps(pcred.payload)
    assert "real-codex-rt" not in json.dumps(pcred.payload)
    assert "codex_installation_id" in pcred.machine_ids

    # Probes
    for name, expected in (("ok", OK), ("limited", LIMITED), ("login", LOGIN)):
        mode_file.write_text(name, encoding="utf-8")
        outc, psnap, _why = adapter.probe("gpt-5-codex")
        assert outc == expected
        assert psnap is not None


def test_agy_adapter_usage_proxy_refresh_and_probes(tmp_path: Path) -> None:
    home = tmp_path / "agy-1"
    tok_path = home / AGY_TOKEN_FILE
    tok_path.parent.mkdir(parents=True, mode=0o700)
    near_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 120.0))
    fresh_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW + 3600.0))
    tok_path.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "real-agy-at-1",
                    "refresh_token": "real-agy-rt-1",
                    "expiry": near_iso,
                },
                "id_token_email": "carol@example.test",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok_path, 0o600)
    mode_file = tmp_path / "agy_mode.txt"
    mode_file.write_text("ok", encoding="utf-8")
    script = write_script(
        tmp_path / "fake_agy.py",
        f"""
import json, os, sys
home = os.environ["HOME"]
mode = open({str(mode_file)!r}).read().strip()
tok_p = os.path.join(home, {AGY_TOKEN_FILE!r})
if "--print=hi" in sys.argv:
    junk = os.path.join(home, ".gemini", "antigravity-cli", "brain_junk.txt")
    open(junk, "w").write("junk")
    if mode == "ok":
        print(json.dumps({{"status": "SUCCESS"}}))
        sys.exit(0)
    elif mode == "limited":
        print(json.dumps({{"status": "ERROR", "error": "429 RESOURCE_EXHAUSTED"}}))
        sys.exit(1)
    else:
        print(json.dumps({{"status": "ERROR", "error": "invalid_grant"}}))
        sys.exit(1)
doc = json.load(open(tok_p))
if doc["token"]["expiry"] < {near_iso!r}:
    doc["token"]["access_token"] = "real-agy-at-2"
    doc["token"]["expiry"] = {fresh_iso!r}
    open(tok_p, "w").write(json.dumps(doc))
    os.chmod(tok_p, 0o600)
if mode == "login":
    print(json.dumps({{"status": "ERROR", "error": "Verify your account"}}))
    sys.exit(1)
print(json.dumps({{
    "command": {{
        "name": "usage",
        "data": {{
            "groups": [
                {{
                    "name": "Gemini",
                    "buckets": [{{
                        "id": "gemini-5h",
                        "window": "5h",
                        "remaining_fraction": 0.7,
                        "reset_time": "2025-07-01T00:00:00Z",
                    }}],
                }},
                {{
                    "name": "3P",
                    "buckets": [{{
                        "id": "3p-5h",
                        "window": "5h",
                        "remaining_fraction": 0.0,
                        "reset_time": None,
                        "disabled": True,
                    }}],
                }},
            ]
        }},
    }}
}}))
""",
    )
    cfg = parse_config({})
    adapter = AgyAdapter(
        _acct("agy-1", "agy", home),
        cfg,
        command=lambda h: (
            [str(script), *USAGE_ARGS],
            {"HOME": h},
        ),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert snap.families["gemini"].five_hour is not None
    assert snap.families["gemini"].five_hour.used_fraction == pytest.approx(0.3)
    assert adapter.group_disabled("3p") is True
    assert adapter.group_disabled("gemini") is False

    # Issue triggers refresh and emits placeholder only, zero real tokens
    pcred = adapter.issue_credential()
    assert pcred.access_token == "real-agy-at-2"
    assert "real-agy-at-2" not in json.dumps(pcred.payload)
    assert "real-agy-rt-1" not in json.dumps(pcred.payload)

    # Probe runs in ephemeral workspace without polluting real home
    outc, psnap, _why = adapter.probe("gemini-2.5-pro", "gemini")
    assert outc == OK and psnap is not None
    assert not (home / ".gemini" / "antigravity-cli" / "brain_junk.txt").exists()

    # Login error -> needs_login
    mode_file.write_text("login", encoding="utf-8")
    assert adapter.read_usage(force=True).health == "needs_login"
    # Group/other perms rejected
    os.chmod(tok_path, 0o644)
    with pytest.raises(ValueError, match="mode"):
        adapter.issue_credential()


def test_probe_scheduler_spreads_and_runs_targets() -> None:
    ran: list[str] = []
    let_go = threading.Event()
    sched = ProbeScheduler(
        ProbeSetup(interval_s=100.0, jitter_s=0.0),
        logging.getLogger("test.probe"),
        "acct",
    )

    def make_run(key: str) -> Any:
        def _fn() -> ProbeResult:
            assert let_go.wait(10.0)
            ran.append(key)
            return ProbeResult(key, NOW, OK)

        return _fn

    def finish() -> None:
        assert sched.thread is not None
        let_go.set()
        sched.thread.join(timeout=10.0)
        let_go.clear()

    targets = [ProbeTarget("a", make_run("a")), ProbeTarget("b", make_run("b"))]
    assert sched.next_due([], NOW) is None
    assert sched.next_due(targets, NOW) == NOW
    sched.step(targets, NOW)
    assert sched.next_due(targets, NOW) == NOW + 1.0  # "a" runs
    finish()
    assert sched.next_due([], NOW) == NOW  # a result to take in
    sched.step(targets, NOW + 1.0)
    assert ran == ["a"]
    assert sched.next_due(targets, NOW + 1.0) == NOW + 50.0
    sched.step(targets, NOW + 60.0)
    finish()
    sched.step(targets, NOW + 61.0)
    assert ran == ["a", "b"]
    assert sched.next_due(targets, NOW + 61.0) == NOW + 100.0
    assert sched.next_due(targets[1:], NOW + 61.0) == NOW + 160.0


def test_probe_scheduler_next_due_is_pure_and_step_prunes_removed_targets() -> None:
    sched = ProbeScheduler(
        ProbeSetup(interval_s=100.0, jitter_s=10.0),
        logging.getLogger("test.probe.prune"),
        "acct",
    )
    a = ProbeTarget("a", lambda: ProbeResult("a", NOW, OK))
    b = ProbeTarget("b", lambda: ProbeResult("b", NOW, OK))
    c = ProbeTarget("c", lambda: ProbeResult("c", NOW, OK))

    assert sched.next_due([a, b], NOW) == NOW
    assert sched.base == {}
    assert sched.started_at == {}
    assert sched.jitter == {}

    sched.step([a, b], NOW)
    assert sched.thread is not None
    sched.thread.join(timeout=5.0)
    sched.step([a, b], NOW + 1.0)
    assert set(sched.base) == {"a", "b"}
    assert "a" in sched.started_at and "a" in sched.jitter

    base_before = dict(sched.base)
    assert sched.next_due([a, b, c], NOW + 2.0) == NOW + 2.0
    assert sched.base == base_before
    assert "c" not in sched.base

    sched.step([b], NOW + 3.0)
    assert set(sched.base) == {"b"}
    assert "a" not in sched.started_at
    assert "a" not in sched.jitter

    with sched._lock:
        sched.done.append(ProbeResult("a", NOW + 4.0, OK))
    assert sched.next_due([b], NOW + 4.0) == NOW + 4.0
    sched.step([b], NOW + 4.0)
    assert "a" not in sched.jitter

    sched.step([], NOW + 5.0)
    assert sched.base == {} and sched.started_at == {} and sched.jitter == {}
    assert sched.next_due([c], NOW + 10.0) == NOW + 10.0


def test_claude_adapter_single_lock_and_parse_per_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "cl-single"
    home.mkdir(mode=0o700)
    cfg_path = home / ".claude.json"
    cfg_path.write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "acct-1",
                    "organizationUuid": "org-1",
                    "emailAddress": "a@example.test",
                },
                "cachedUsageUtilization": {"fetchedAtMs": int((NOW - 5) * 1000)},
            }
        ),
        encoding="utf-8",
    )
    (home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "tok-1",
                    "refreshToken": "ref-1",
                    "expiresAt": int((NOW + 7200) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    script = write_script(
        tmp_path / "fake_claude_min.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") == "control_request":
        rid = msg["request_id"]
        sub = msg["request"]["subtype"]
        resp = {} if sub == "initialize" else {"rate_limits_available": False}
        print(json.dumps({
            "type": "control_response",
            "response": {"request_id": rid, "subtype": "success", "response": resp},
        }), flush=True)
    elif msg.get("type") == "user":
        res = {"type": "result", "subtype": "success", "is_error": False}
        print(json.dumps(res), flush=True)
        break
""",
    )
    adapter = ClaudeAdapter(
        _acct("cl-single", "claude", home),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )

    locks = reads = 0
    orig_lock = claude_mod.run_lock
    orig_base_lock = base_mod.run_lock
    orig_read = claude_mod.read_claude_config

    def count_lock(path: str) -> Any:
        nonlocal locks
        locks += 1
        return orig_lock(path)

    def count_base_lock(path: str) -> Any:
        nonlocal locks
        locks += 1
        return orig_base_lock(path)

    def count_read(path: str) -> dict[str, Any] | None:
        nonlocal reads
        reads += 1
        return orig_read(path)

    monkeypatch.setattr(claude_mod, "run_lock", count_lock)
    monkeypatch.setattr(base_mod, "run_lock", count_base_lock)
    monkeypatch.setattr(claude_mod, "read_claude_config", count_read)

    cred = adapter.issue_credential()
    assert locks == 1 and reads == 1
    assert "claude_user_id" in cred.machine_ids

    locks = reads = 0
    adapter.read_usage(force=True)
    assert locks == 1 and reads == 1
    assert "cachedUsageUtilization" not in json.loads(cfg_path.read_text())

    locks = reads = 0
    adapter.probe()
    assert locks == 1 and reads == 1

    cfg_path.write_text("{bad json", encoding="utf-8")
    assert adapter.issue_credential().machine_ids == {}
    assert cfg_path.read_text(encoding="utf-8") == "{bad json"
