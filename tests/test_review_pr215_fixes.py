"""Regression tests for reset credits, plans and telemetry settings."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from _reset_credit_helpers import seed_codex_home, write_script

from cliproxycli.config import parse_config
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.claude_bun import BunSender, BunWorker, _claude_version
from cliproxycli.providers.claude_credits import (
    ClaudeCredits,
    ClaudeResetCreditsService,
)
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.reset_claims import ResetClaims
from cliproxycli.reset_credits import ResetCreditsSummary

NOW = 1_750_000_000.0


def _seed_agy_home(home: Path) -> None:
    tok = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    tok.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "ya29.fake-ag",
                    "refresh_token": "1//fake-ag",
                    "expiry": "2099-01-01T00:00:00Z",
                },
                "auth_method": "consumer",
                "id_token_email": "ag@example.test",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(tok, 0o600)


def test_tilde_expansion_and_claude_version_telemetry_env(tmp_path: Path) -> None:
    # ~ expansion in config and BunSender
    cfg = parse_config(
        {
            "claude_reset_credits": {
                "enabled": True,
                "bun_path": "~/.bun/bin/bun",
                "claude_path": "~/.local/bin/claude",
            }
        }
    )
    assert cfg.claude_reset_credits.bun_path == os.path.expanduser("~/.bun/bin/bun")
    assert cfg.claude_reset_credits.claude_path == os.path.expanduser(
        "~/.local/bin/claude"
    )
    sender = BunSender("~/.bun/bin/bun", "~/.local/bin/claude")
    assert sender.bun == os.path.expanduser("~/.bun/bin/bun")
    assert sender.claude == os.path.expanduser("~/.local/bin/claude")

    # _claude_version sets DISABLE_TELEMETRY=1
    fake_cl = write_script(
        tmp_path / "fake_claude_ver.py",
        """
import os
if os.environ.get("DISABLE_TELEMETRY") == "1":
    print("2.1.77 (Claude Code)")
""",
    )
    assert _claude_version(str(fake_cl), 5.0) == "2.1.77"


def test_codex_and_agy_authoritative_plan_preserved_and_single_rpc(
    tmp_path: Path,
) -> None:
    # Codex plan preservation, single RPC, unreadable auth.json
    state_dir = tmp_path / "state"
    cx_home = state_dir / "accounts" / "cx-1" / "home"
    seed_codex_home(cx_home, plan="plus")
    cx_state = tmp_path / "cx_state.json"
    cx_state.write_text(json.dumps({"ok": True, "reads": 0}), encoding="utf-8")
    fake_cx = write_script(
        tmp_path / "fake_codex.py",
        f"""
import json, sys
p = {str(cx_state)!r}
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    st = json.load(open(p))
    if m == "initialize":
        out = {{"id": msg["id"], "result": {{"userAgent": "codex/1"}}}}
        print(json.dumps(out), flush=True)
    elif m == "account/rateLimits/read":
        st["reads"] += 1
        open(p, "w").write(json.dumps(st))
        if not st["ok"]:
            err = {{"code": -1, "message": "boom"}}
            print(json.dumps({{"id": msg["id"], "error": err}}), flush=True)
        else:
            prim = {{
                "usedPercent": 10,
                "resetsAt": 1750018000,
                "windowDurationMins": 300,
            }}
            cred = {{"id": "c1", "status": "available", "expiresAt": 1751000000}}
            res = {{
                "rateLimits": {{
                    "limitId": "codex",
                    "planType": "pro",
                    "primary": prim,
                }},
                "rateLimitResetCredits": {{
                    "availableCount": 1,
                    "credits": [cred],
                }},
            }}
            print(json.dumps({{"id": msg["id"], "result": res}}), flush=True)
""",
    )
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "accounts": [{"id": "cx-1", "provider": "codex"}],
        }
    )
    adapter = CodexAdapter(
        cfg.accounts[0],
        cfg,
        command=lambda h: ([str(fake_cx)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
    )
    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert adapter.metadata().plan == "pro"
    assert json.loads(cx_state.read_text(encoding="utf-8"))["reads"] == 1

    # Issuing credential or failing a subsequent read keeps authoritative "pro"
    adapter.issue_credential()
    assert adapter.metadata().plan == "pro"
    cx_state.write_text(json.dumps({"ok": False, "reads": 1}), encoding="utf-8")
    assert adapter.read_usage().health == "unknown"
    assert adapter.metadata().plan == "pro"

    # Unreadable non-regular auth.json does not raise
    os.unlink(cx_home / "auth.json")
    os.mkfifo(cx_home / "auth.json")
    assert adapter.read_usage().health == "unknown"

    # Agy /usage tier preserved across issue_credential & failed read
    ag_home = state_dir / "accounts" / "ag-1" / "home"
    _seed_agy_home(ag_home)
    ag_ok = tmp_path / "ag_ok"
    ag_ok.write_text("1", encoding="utf-8")
    fake_ag = write_script(
        tmp_path / "fake_agy.py",
        f"""
import json, sys
if open({str(ag_ok)!r}).read().strip() != "1":
    sys.exit(1)
bucket = {{
    "id": "gemini-5h",
    "window": "5h",
    "remaining_fraction": 0.8,
    "reset_time": "2099-01-01T00:00:00Z",
}}
print(json.dumps({{
    "status": "SUCCESS",
    "command": {{
        "name": "usage",
        "data": {{
            "current_tier": {{"name": "Ultra"}},
            "groups": [{{"name": "Gemini", "buckets": [bucket]}}],
        }},
    }},
}}))
""",
    )
    cfg_ag = parse_config(
        {
            "state_dir": str(state_dir),
            "accounts": [{"id": "ag-1", "provider": "agy"}],
        }
    )
    ag = AgyAdapter(
        cfg_ag.accounts[0],
        cfg_ag,
        command=lambda h: ([str(fake_ag)], {"HOME": h}),
        clock=lambda: NOW,
    )
    assert ag.read_usage().health == "healthy"
    assert ag.metadata().plan == "Ultra"
    ag.issue_credential()
    assert ag.metadata().plan == "Ultra"
    ag_ok.write_text("0", encoding="utf-8")
    assert ag.read_usage().health == "unknown"
    assert ag.metadata().plan == "Ultra"


def test_claude_open_request_and_expiry_pruning(tmp_path: Path) -> None:
    # An expired cached grant pruned & triggers fresh read before read_interval_s
    now = [NOW]
    reads = [0]
    sent_claims: list[dict[str, Any]] = []

    def fake_send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        del acct, url, token, begin_by
        if body is None:
            reads[0] += 1
            if reads[0] == 1:
                return 200, json.dumps(
                    {
                        "five_hour": {"utilization": 90.0},
                        "cedar_ember": {
                            "eligible": True,
                            "next_grant_id": "g_short",
                            "grants": [
                                {
                                    "id": "g_short",
                                    "resets_left": 1,
                                    "ends_at": "2025-06-15T17:50:00Z",
                                    "paused": False,
                                    "usable_now": True,
                                    "type": "session",
                                }
                            ],
                        },
                    }
                )
            usage: dict[str, Any] = {"five_hour": {"utilization": 90.0}}
            if reads[0] > 2:
                usable = {"resets_left": 1, "paused": False, "usable_now": True}
                grants = [{"id": grant, **usable} for grant in ("g_a", "g_b")]
                usage["cedar_ember"] = {"eligible": True, "grants": grants}
            return 200, json.dumps(usage)
        sent_claims.append(json.loads(body))
        return 500, "err"

    svc = ClaudeResetCreditsService(
        fake_send, lambda: now[0], ResetClaims(str(tmp_path))
    )
    account = ClaudeCredits("cl-1")
    login = account.bind("tok", NOW + 7200, "org-1", "user-1")
    assert svc.read_credits(login, NOW)
    s1 = login.account.cached(now[0])
    assert s1 is not None and s1.next_credit_id == "g_short"
    assert s1.next_expires_at is not None
    # Advance past expiry (well within 6h read_interval_s)
    now[0] = s1.next_expires_at + 10.0
    cached = login.account.cached(now[0])
    assert cached == ResetCreditsSummary(available_count=0)
    login = account.bind("tok", now[0] + 7200, "org-1", "user-1")
    assert svc.read_credits(login, now[0])
    s2 = login.account.cached(now[0])
    assert reads[0] == 2
    assert s2 is None

    for grant in ("g_a", "g_b", "g_a"):
        assert svc.claim(login, grant).error == "unconfirmed"
    assert [claim["grant_id"] for claim in sent_claims] == ["g_a"]


def test_bun_worker_stop_defers_close_while_call_inflight(tmp_path: Path) -> None:
    # A concurrent stop() during call() does not close stdout fd mid-read
    fake_bun = write_script(
        tmp_path / "fake_bun.py",
        """
import json, sys, time
for line in sys.stdin:
    time.sleep(0.15)
    print(json.dumps({"status": 200, "text": "ok"}), flush=True)
""",
    )
    worker = BunWorker(str(fake_bun), ("fake", 1, 1))
    result: list[dict[str, Any]] = []
    errors: list[Exception] = []

    def _run_call() -> None:
        try:
            result.append(worker.call({"x": 1}, timeout=3.0))
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_call)
    t.start()
    time.sleep(0.05)
    worker.stop(0.5)
    t.join(timeout=3.0)
    assert not errors
    assert result == [{"status": 200, "text": "ok"}]
    assert worker._p is None
