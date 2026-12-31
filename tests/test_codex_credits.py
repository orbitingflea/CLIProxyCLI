"""Regression tests for Codex reset-credit replies and retries."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import write_codex_auth

from cliproxycli.config import parse_config
from cliproxycli.providers.base import token_hash
from cliproxycli.providers.claude_credits import claude_claim_answer
from cliproxycli.providers.codex import CodexAdapter, codex_claim_answer
from cliproxycli.reset_claims import (
    FAILED,
    NEEDS_LOGIN,
    Answer,
    Ask,
    ResetClaims,
    http_reset_answer,
)
from cliproxycli.reset_credits import ConsumeResult

NOW = 1_750_000_000.0


def _http_error(status: str, body: str = "") -> dict[str, Any]:
    url = "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume"
    return {
        "code": -32603,
        "message": (
            f"failed to consume rate limit reset: POST {url} failed: {status}; "
            f"content-type=text/plain; body={body}"
        ),
    }


Rpc = Callable[[dict[str, Any]], tuple[Any, dict[str, Any] | None]]


def _consume(claims: ResetClaims, credit_id: str | None, rpc: Rpc) -> ConsumeResult:
    def send(request_id: str) -> Answer:
        return codex_claim_answer(*rpc({"idempotencyKey": request_id}))

    return claims.use(Ask("cx-1", "codex", "login", credit_id), send)


def _codex_adapter(tmp_path: Path, balance: object) -> CodexAdapter:
    state_dir = tmp_path / "state"
    cx_state = tmp_path / "cx_state.json"
    cx_state.write_text(json.dumps({"balance": balance, "calls": []}))
    script = tmp_path / "fake_codex.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        f"import json, sys\n"
        f"state_file = {str(cx_state)!r}\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    m = msg['method']\n"
        "    if m == 'initialize':\n"
        "        out = {'id': msg['id'], 'result': {'userAgent': 'codex/1'}}\n"
        "        print(json.dumps(out), flush=True)\n"
        "    elif m == 'account/rateLimits/read':\n"
        "        left = json.load(open(state_file))['balance']\n"
        "        res = {'rateLimits': {}, 'rateLimitResetCredits': left}\n"
        "        print(json.dumps({'id': msg['id'], 'result': res}), flush=True)\n"
        "    elif m == 'account/rateLimitResetCredit/consume':\n"
        "        st = json.load(open(state_file))\n"
        "        st['calls'].append(msg.get('params') or {})\n"
        "        open(state_file, 'w').write(json.dumps(st))\n"
        "        sys.exit(0)\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    home = state_dir / "accounts" / "cx-1" / "home"
    home.mkdir(parents=True)
    (home / "auth.json").write_text('{"tokens": {"account_id": "acct-1"}}')
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "accounts": [{"id": "cx-1", "provider": "codex"}],
        }
    )
    return CodexAdapter(
        cfg.accounts[0],
        cfg,
        command=lambda h: ([str(script)], {"CODEX_HOME": h}),
        clock=lambda: NOW,
        run_timeout_s=5.0,
    )


def test_codex_adapter_sends_once_when_the_reply_is_lost(tmp_path: Path) -> None:
    adapter = _codex_adapter(tmp_path, {"availableCount": 1})
    claims = ResetClaims(str(tmp_path / "state"))
    cx_state = tmp_path / "cx_state.json"

    for _ in range(2):
        lost = adapter.consume_reset_credit(claims, "cx_cred_1")
        assert not lost.ok and lost.error == "unconfirmed"
    state = json.loads(cx_state.read_text(encoding="utf-8"))
    cx_state.write_text(
        json.dumps({**state, "balance": {"availableCount": 0}}), encoding="utf-8"
    )
    assert adapter.consume_reset_credit(claims, "cx_cred_1").error == "unconfirmed"
    assert len(json.loads(cx_state.read_text(encoding="utf-8"))["calls"]) == 1


def test_codex_click_of_another_workspace_member_is_sent(tmp_path: Path) -> None:
    adapter = _codex_adapter(tmp_path, {"availableCount": 1})
    claims = ResetClaims(str(tmp_path / "state"))
    for user_id in ("user-a", "user-b"):
        write_codex_auth(Path(adapter.home), user_id=user_id)
        assert adapter.consume_reset_credit(claims).error == "unconfirmed"
    assert len(json.loads((tmp_path / "cx_state.json").read_text())["calls"]) == 2


@pytest.mark.parametrize("known", ["open", "used"])
def test_codex_request_recorded_for_the_whole_workspace_still_counts(
    tmp_path: Path, known: str
) -> None:
    adapter = _codex_adapter(tmp_path, {"availableCount": 1})
    write_codex_auth(Path(adapter.home), account_id="acct-1", user_id="user-a")
    record = tmp_path / "state" / "reset-claims"
    record.write_text(f"r-1\tcodex:{token_hash('acct-1')}\t{known}\n")
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert (held.ok, held.error, held.outcome, held.request_id) == (
        False,
        "unconfirmed",
        None,
        None,
    )
    assert json.loads((tmp_path / "cx_state.json").read_text())["calls"] == []


@pytest.mark.parametrize(
    "damage", ["used\textra\n", "used\ngarbage\n", "used\nr-2\tco"]
)
def test_codex_click_with_a_damaged_older_record_sends_nothing(
    tmp_path: Path, damage: str
) -> None:
    adapter = _codex_adapter(tmp_path, {"availableCount": 1})
    write_codex_auth(Path(adapter.home), account_id="acct-1", user_id="user-a")
    record = tmp_path / "state" / "reset-claims"
    record.write_text(f"r-1\tcodex:{token_hash('acct-1')}\t{damage}")
    held = adapter.consume_reset_credit(ResetClaims(str(tmp_path / "state")))
    assert (held.error, held.http_status) == ("claims_unavailable", 503)
    assert json.loads((tmp_path / "cx_state.json").read_text())["calls"] == []


@pytest.mark.parametrize(
    "balance", [None, [], {}, {"availableCount": None}, {"availableCount": -1}]
)
def test_codex_click_without_a_balance_sends_and_records_nothing(
    tmp_path: Path, balance: object
) -> None:
    adapter = _codex_adapter(tmp_path, balance)
    claims = ResetClaims(str(tmp_path / "state"))
    assert adapter.consume_reset_credit(claims, "cx_cred_1").error == "upstream_error"
    assert json.loads((tmp_path / "cx_state.json").read_text())["calls"] == []
    assert not (tmp_path / "state" / "reset-claims").exists()


def test_codex_click_with_an_empty_balance_sends_nothing(tmp_path: Path) -> None:
    adapter = _codex_adapter(tmp_path, {"availableCount": 0})
    claims = ResetClaims(str(tmp_path / "state"))
    for credit_id in (None, "cx_cred_1"):
        empty = adapter.consume_reset_credit(claims, credit_id)
        assert empty.ok and empty.outcome == "no_credit"
    assert json.loads((tmp_path / "cx_state.json").read_text())["calls"] == []


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"code": 401, "message": "unauthorized"}, "needs_login"),
        ({"code": -32600, "message": "invalid request"}, "upstream_error"),
        (_http_error("401 Unauthorized"), "needs_login"),
        (_http_error("403 Forbidden"), "upstream_error"),
        (_http_error("404 Not Found"), "upstream_error"),
        (_http_error("429 Too Many Requests"), "rate_limited"),
        (_http_error("408 Request Timeout"), "unconfirmed"),
        (_http_error("409 Conflict"), "unconfirmed"),
        (_http_error("502 Bad Gateway"), "unconfirmed"),
        (_http_error("502 Bad Gateway", "HTTP 404"), "unconfirmed"),
        (_http_error("502 Bad Gateway", "HTTP 429"), "unconfirmed"),
        (_http_error("502 Bad Gateway", "unauthorized"), "unconfirmed"),
        ({"code": -32603, "message": "request 404 timed out"}, "unconfirmed"),
        *(
            ({"code": -32000, "message": message}, "unconfirmed")
            for message in (
                "timeout consuming rate limit reset credit",
                "rate_limit_reset_credit timed out",
                "request timed out after 429 ms",
                "request timed out (rate_limited=false)",
                "request timed out (rate_limit_exceeded=false)",
            )
        ),
    ],
)
def test_only_a_final_refusal_allows_a_new_request(
    tmp_path: Path, error: dict[str, Any], expected: str
) -> None:
    claims = ResetClaims(str(tmp_path))
    keys: list[str] = []

    def rpc(params: dict[str, Any]) -> tuple[Any, dict[str, Any] | None]:
        keys.append(params["idempotencyKey"])
        return None, {"error": error}

    assert _consume(claims, None, rpc).error == expected
    _consume(claims, None, rpc)
    assert len(set(keys)) == len(keys) == (1 if expected == "unconfirmed" else 2)


def test_http_reset_answer_parameterizes_403_between_codex_and_claude() -> None:
    assert http_reset_answer(403) == FAILED
    assert http_reset_answer(403, forbidden_needs_login=True) == NEEDS_LOGIN
    assert codex_claim_answer(None, {"error": _http_error("403 Forbidden")}) == FAILED
    assert claude_claim_answer(403, "") == NEEDS_LOGIN
