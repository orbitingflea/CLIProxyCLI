"""Regression tests for ClaudeAdapter authoritative plan preservation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from _reset_credit_helpers import write_script

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.model import AccountSpec
from cliproxycli.providers.claude import ClaudeAdapter

NOW = 1_750_000_000.0


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _reply_plan(path: Path, plan: str) -> None:
    account = {"email": "alice@example.test", "subscriptionType": plan}
    _write_state(path, {"init_response": {"account": account}})


def _seed_claude_home(home: Path, *, tier: str = "default_claude_max_20x") -> None:
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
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
                    "accessToken": "fake-claude-at-1",
                    "refreshToken": "fake-claude-rt-1",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "subscriptionType": "max",
                    "rateLimitTier": tier,
                }
            }
        ),
        encoding="utf-8",
    )


def _make_fake_claude(tmp_path: Path, state_file: Path) -> Path:
    return write_script(
        tmp_path / "fake_claude.py",
        f"""
import json, sys
state = json.load(open({str(state_file)!r}))
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("type") != "control_request":
        continue
    req = msg["request"]
    rid = msg["request_id"]
    if req["subtype"] == "initialize":
        if state.get("init_fail"):
            resp = {{"request_id": rid, "subtype": "error"}}
        else:
            resp = {{
                "request_id": rid,
                "subtype": "success",
                "response": state.get("init_response", {{}}),
            }}
        print(json.dumps({{"type": "control_response", "response": resp}}), flush=True)
    elif req["subtype"] == "get_usage":
        resp = {{
            "request_id": rid,
            "subtype": "success",
            "response": {{
                "rate_limits_available": True,
                "rate_limits": {{
                    "five_hour": {{
                        "utilization": 25.0,
                        "resets_at": "2025-07-01T00:00:00Z",
                    }},
                }},
            }},
        }}
        print(json.dumps({{"type": "control_response", "response": resp}}), flush=True)
""",
    )


def _make_adapter(home: Path, script: Path) -> ClaudeAdapter:
    cfg = parse_config({"refresh_margin_s": 600.0})
    return ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(home)),
        cfg,
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )


def test_claude_authoritative_plan_preserved_across_issue_and_failed_reads(
    tmp_path: Path,
) -> None:
    home = tmp_path / "cl-1"
    _seed_claude_home(home)
    state_file = tmp_path / "state.json"
    script = _make_fake_claude(tmp_path, state_file)
    adapter = _make_adapter(home, script)

    # Live initialize reply sets authoritative plan "pro" over stale local "max_20x".
    _reply_plan(state_file, "pro")
    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert adapter.metadata().plan == "pro"

    # Issuing credentials must not overwrite live plan with stale local metadata.
    adapter.issue_credential()
    assert adapter.metadata().plan == "pro"

    # Failed initialize (init_reply is None) must preserve authoritative plan.
    _write_state(state_file, {"init_fail": True})
    assert adapter.read_usage().health == "unknown"
    assert adapter.metadata().plan == "pro"

    # Successful initialize without subscriptionType must preserve authoritative plan.
    _write_state(
        state_file,
        {"init_response": {"account": {"email": "alice@example.test"}}},
    )
    assert adapter.read_usage().health == "healthy"
    assert adapter.metadata().plan == "pro"

    # Whitespace-only subscriptionType must not fall through to local rateLimitTier.
    _reply_plan(state_file, "   ")
    assert adapter.read_usage().health == "healthy"
    assert adapter.metadata().plan == "pro"

    # A new authoritative subscriptionType from initialize still updates plan.
    _reply_plan(state_file, "team")
    assert adapter.read_usage().health == "healthy"
    assert adapter.metadata().plan == "team"


def test_claude_local_plan_fallback_populates_empty_meta_and_yields_to_live(
    tmp_path: Path,
) -> None:
    home_issue = tmp_path / "cl-issue"
    _seed_claude_home(home_issue)
    state_file = tmp_path / "state.json"
    script = _make_fake_claude(tmp_path, state_file)
    adapter_issue = _make_adapter(home_issue, script)

    # Local metadata still populates plan before any live read_usage().
    adapter_issue.issue_credential()
    assert adapter_issue.metadata().plan == "max_20x"

    # Live initialize reply replaces the local fallback plan.
    _reply_plan(state_file, "pro")
    assert adapter_issue.read_usage().health == "healthy"
    assert adapter_issue.metadata().plan == "pro"

    # Failed initial read_usage() falls back to local metadata when meta.plan is None.
    home_fail = tmp_path / "cl-fail"
    _seed_claude_home(home_fail, tier="default_claude_max_5x")
    adapter_fail = _make_adapter(home_fail, script)
    _write_state(state_file, {"init_fail": True})
    assert adapter_fail.read_usage().health == "unknown"
    assert adapter_fail.metadata().plan == "max_5x"
