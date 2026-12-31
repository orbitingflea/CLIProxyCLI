"""Synthetic upstream HTTPS reply handlers for Claude, Codex, and Agy."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl

from cliproxycli.tokens import PLACEHOLDER_CLAUDE_REFRESH_TOKEN
from e2e.wire_fuzz_pki import AGY_MODELS_RESP, make_codex_tokens

REPLY_TEXT = {
    "claude": "FUZZ_CLAUDE_OK",
    "codex": "FUZZ_CODEX_OK",
    "agy": "FUZZ_AGY_OK",
}


@dataclass
class FaultConfig:
    """Programmable synthetic upstream faults for differential testing."""

    reject_codex_jwt: str | None = None
    reject_claude_token: str | None = None
    block_connect_hosts: frozenset[str] = frozenset()


def _claude_sse(text: str) -> bytes:
    msg: dict[str, Any] = {
        "id": "msg_fuzz_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 8, "output_tokens": 1},
    }
    events = [
        ("message_start", {"type": "message_start", "message": msg}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 1},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(
        f"event: {ev}\ndata: {json.dumps(obj)}\n\n" for ev, obj in events
    ).encode("utf-8")


def _codex_sse(text: str) -> bytes:
    item = {
        "type": "message",
        "role": "assistant",
        "id": "msg_cx_fuzz",
        "content": [{"type": "output_text", "text": text}],
    }
    done = {
        "id": "resp_cx_fuzz",
        "usage": {
            "input_tokens": 4,
            "input_tokens_details": None,
            "output_tokens": 2,
            "output_tokens_details": None,
            "total_tokens": 6,
        },
    }
    events = [
        {"type": "response.created", "response": {"id": "resp_cx_fuzz"}},
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": done},
    ]
    return "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
    ).encode("utf-8")


def _agy_sse(text: str) -> bytes:
    chunk = {
        "response": {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 1,
                "totalTokenCount": 6,
            },
        }
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def json_reply(obj: dict[str, Any], status: int = 200) -> tuple[int, str, bytes]:
    """Encode a JSON response tuple `(status, content_type, body)`."""
    return status, "application/json", json.dumps(obj).encode("utf-8")


def _bearer_of(headers: dict[str, str]) -> str:
    auth = headers.get("authorization", "")
    return auth.split(" ", 1)[1].strip() if " " in auth else ""


def _reply_claude_oauth(raw: bytes) -> tuple[int, str, bytes]:
    form = (
        json.loads(raw)
        if raw.lstrip().startswith(b"{")
        else dict(parse_qsl(raw.decode("utf-8", "replace")))
    )
    rt = form.get("refresh_token", "") if isinstance(form, dict) else ""
    if not rt or rt == PLACEHOLDER_CLAUDE_REFRESH_TOKEN:
        return json_reply({"error": "invalid_grant"}, status=400)
    num = 2 if "cl-2" in str(rt) else 1
    return json_reply(
        {
            "access_token": f"sk-ant-oat-FAKE-fuzz-cl-{num}-refreshed",
            "refresh_token": f"sk-ant-ort-FAKE-fuzz-cl-{num}-refreshed",
            "token_type": "Bearer",
            "expires_in": 28800,
            "scope": "user:inference user:profile user:sessions:claude_code",
            "organization": {"uuid": f"org-uuid-fuzz-cl-{num}", "name": "fuzz"},
            "account": {
                "uuid": f"acct-uuid-fuzz-cl-{num}",
                "email_address": f"cl-{num}@example.invalid",
            },
        }
    )


def _reply_claude(
    path: str,
    headers: dict[str, str],
    raw: bytes,
    now: int,
    faults: FaultConfig,
) -> tuple[int, str, bytes] | None:
    res: tuple[int, str, bytes] | None = None
    if path == "/v1/messages":
        if (
            faults.reject_claude_token
            and _bearer_of(headers) == faults.reject_claude_token
        ):
            res = json_reply(
                {
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid bearer token",
                    },
                },
                status=401,
            )
        else:
            res = (200, "text/event-stream", _claude_sse(REPLY_TEXT["claude"]))
    elif path == "/v1/messages/count_tokens":
        res = json_reply({"input_tokens": 10})
    elif path == "/v1/oauth/token":
        res = _reply_claude_oauth(raw)
    elif path == "/api/oauth/usage":
        exp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 10800))
        res = json_reply({"five_hour": {"utilization": 10.0, "resets_at": exp}})
    elif path.startswith("/api/organizations/") and path.endswith("/reset_rate_limits"):
        res = json_reply({"result": "reset"})
    elif path == "/api/claude_code/policy_limits":
        res = json_reply({"restrictions": {}})
    elif path == "/api/claude_code/settings":
        res = json_reply(
            {
                "uuid": "fuzz-settings-uuid",
                "checksum": "fuzz-settings-checksum",
                "settings": {},
            }
        )
    return res


def _reply_codex(
    host: str,
    path: str,
    headers: dict[str, str],
    now: int,
    faults: FaultConfig,
) -> tuple[int, str, bytes] | None:
    res: tuple[int, str, bytes] | None = None
    if path == "/backend-api/codex/responses":
        if faults.reject_codex_jwt and _bearer_of(headers) == faults.reject_codex_jwt:
            res = json_reply({"detail": "Unauthorized"}, status=401)
        else:
            res = (200, "text/event-stream", _codex_sse(REPLY_TEXT["codex"]))
    elif path == "/oauth/token" and "openai" in host:
        toks = make_codex_tokens(1, now, exp_offset_s=32400, jti_suffix="-ref")
        res = json_reply(
            {
                "id_token": toks["id_token"],
                "access_token": toks["access_token"],
                "refresh_token": "rt-real-fuzz-cx-1-refreshed",
            }
        )
    elif path == "/backend-api/wham/accounts/check":
        accts = [
            {
                "id": f"acct-fuzz-cx-{n}",
                "workspace_backend_origin": "NO_CONSTRAINT",
                "account_routing_override": "NO_CONSTRAINT",
            }
            for n in (1, 2)
        ]
        res = json_reply({"accounts": accts})
    elif path == "/backend-api/wham/usage":
        res = json_reply(
            {
                "plan_type": "pro",
                "rate_limit": {
                    "allowed": True,
                    "limit_reached": False,
                    "primary_window": {
                        "used_percent": 15,
                        "limit_window_seconds": 18000,
                        "reset_after_seconds": 9000,
                        "reset_at": now + 9000,
                    },
                },
            }
        )
    elif path == "/backend-api/codex/models":
        res = json_reply({"models": []})
    return res


def _reply_agy(
    host: str, path: str, headers: dict[str, str], now: int
) -> tuple[int, str, bytes] | None:
    res: tuple[int, str, bytes] | None = None
    if path.startswith("/v1internal:streamGenerateContent"):
        res = (200, "text/event-stream", _agy_sse(REPLY_TEXT["agy"]))
    elif path.startswith("/v1internal:fetchAvailableModels"):
        res = json_reply(AGY_MODELS_RESP)
    elif path.startswith("/v1internal:loadCodeAssist"):
        proj = "fuzz-proj-ag-2" if "ag-2" in _bearer_of(headers) else "fuzz-proj-ag-1"
        res = json_reply(
            {
                "currentTier": {"id": "free-tier", "name": "Free"},
                "cloudaicompanionProject": proj,
            }
        )
    elif path.startswith("/v1internal:retrieveUserQuotaSummary"):
        exp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 10800))
        bucket = {
            "bucketId": "gemini-5h",
            "window": "5h",
            "remainingFraction": 0.85,
            "resetTime": exp,
        }
        res = json_reply(
            {"groups": [{"displayName": "Gemini Models", "buckets": [bucket]}]}
        )
    elif path == "/api/client/features":
        res = json_reply({"version": 1, "features": []})
    elif path == "/oauth2/v2/userinfo":
        res = json_reply({"id": "1", "verified_email": True})
    elif path == "/token" and "googleapis" in host:
        res = json_reply(
            {
                "access_token": "ya29.fuzz-ag-1-refreshed",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
        )
    return res


def extra_reply_headers(path: str, status: int, now: int) -> dict[str, str]:
    """Return synthetic upstream response headers needed by real CLI parsers."""
    if path == "/v1/messages" and status == 200:
        r5 = str(now + 10800)
        r7 = str(now + 400000)
        return {
            "anthropic-ratelimit-unified-status": "allowed",
            "anthropic-ratelimit-unified-reset": r5,
            "anthropic-ratelimit-unified-representative-claim": "five_hour",
            "anthropic-ratelimit-unified-5h-status": "allowed",
            "anthropic-ratelimit-unified-5h-utilization": "0.10",
            "anthropic-ratelimit-unified-5h-reset": r5,
            "anthropic-ratelimit-unified-7d-status": "allowed",
            "anthropic-ratelimit-unified-7d-utilization": "0.15",
            "anthropic-ratelimit-unified-7d-reset": r7,
        }
    return {}


def reply_for(
    target: tuple[str, str],
    headers: dict[str, str],
    raw: bytes,
    now: int,
    *,
    faults: FaultConfig,
) -> tuple[int, str, bytes]:
    """Return synthetic upstream HTTP reply for `(host, path)`."""
    host, path = target
    if headers.get("upgrade", "").lower() == "websocket":
        return json_reply({"error": "websocket_not_supported"}, status=426)
    return (
        _reply_claude(path, headers, raw, now, faults)
        or _reply_codex(host, path, headers, now, faults)
        or _reply_agy(host, path, headers, now)
        or json_reply({})
    )
