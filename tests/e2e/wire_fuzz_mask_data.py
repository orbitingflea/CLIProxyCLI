"""Path-pinned A-vs-A volatile field tables for Layer 2 wire comparison."""

from __future__ import annotations

import re

_AGY_PA = "POST daily-cloudcode-pa.googleapis.com/v1internal:"
_EP_AGY_GEN = f"{_AGY_PA}streamGenerateContent"
_EP_AGY_ACL = f"{_AGY_PA}writeTrajectoryAcls"
_EP_AGY_MODELS = f"{_AGY_PA}fetchAvailableModels"
_EP_AGY_EXP = f"{_AGY_PA}listExperiments"
_EP_AGY_LCA = f"{_AGY_PA}loadCodeAssist"
_EP_AGY_UINFO = f"{_AGY_PA}fetchUserInfo"
_EP_CL_MSG = "POST api.anthropic.com/v1/messages"
_EP_CX_RESP_GET = "GET chatgpt.com/backend-api/codex/responses"
_EP_CX_RESP_GUARDIAN = f"{_EP_CX_RESP_GET}[subagent=guardian]"
_EP_CX_RESP_POST = "POST chatgpt.com/backend-api/codex/responses"
_EP_CX_STATSIG = "POST chatgpt.com/backend-api/wham/statsig/bootstrap"

HEADER_ORDER_VOLATILE_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("codex", "POST chatgpt.com/backend-api/ps/mcp"),
    }
)

VOLATILE_COUNT_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("agy", "GET www.googleapis.com/oauth2/v2/userinfo"),
        ("agy", "POST play.googleapis.com/log[log_source=327]"),
        ("agy", f"{_AGY_PA}fetchAdminControls"),
        ("agy", _EP_AGY_EXP),
        ("agy", _EP_AGY_LCA),
        ("agy", _EP_AGY_MODELS),
        ("agy", _EP_AGY_UINFO),
        ("claude", "GET api.anthropic.com/api/directory/plugins"),
        ("codex", "GET chatgpt.com/backend-api/codex/models"),
        ("codex", _EP_CX_RESP_GUARDIAN),
        ("codex", "GET chatgpt.com/backend-api/ps/plugins/installed"),
        ("codex", "GET chatgpt.com/backend-api/ps/plugins/suggested/codex"),
        ("codex", "GET chatgpt.com/backend-api/wham/accounts/check"),
        ("codex", "POST chatgpt.com/backend-api/ps/mcp"),
        ("codex", _EP_CX_STATSIG),
    }
)

VARIABLE_LEN_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("agy", _EP_AGY_EXP),
        ("agy", _EP_AGY_GEN),
        ("agy", _EP_AGY_LCA),
        ("agy", "POST play.googleapis.com/log[log_source=2747]"),
        ("agy", "POST play.googleapis.com/log[log_source=2992]"),
        ("agy", "POST play.googleapis.com/log[log_source=327]"),
        ("codex", _EP_CX_RESP_POST),
    }
)

_TMD = "x-codex-turn-metadata<json>"
_CX_RESP_GET_VOLATILE = frozenset(
    {
        "header:sec-websocket-key",
        "header:session-id",
        "header:thread-id",
        "header:x-client-request-id",
        f"header:{_TMD}.context_window_id",
        f"header:{_TMD}.session_id",
        f"header:{_TMD}.thread_id",
        f"header:{_TMD}.window_id",
        "header:x-codex-window-id",
    }
)
NON_BULK_VOLATILE: dict[tuple[str, str], frozenset[str]] = {
    ("agy", _EP_AGY_GEN): frozenset(
        {
            "$.request.labels.cascade_id",
            "$.request.labels.last_execution_id",
            "$.request.labels.request_id",
            "$.request.labels.root_cascade_id",
            "$.request.labels.trajectory_id",
            "$.request.sessionId",
            "$.request.systemInstruction.parts[0].text<parts>.artifact_dir_uuid",
            "$.request.systemInstruction.parts[0].text<parts>.conversation_id",
            "$.requestId",
        }
    ),
    ("agy", _EP_AGY_ACL): frozenset({"$.trajectoryId"}),
    ("claude", _EP_CL_MSG): frozenset(
        {
            "$.metadata.user_id<json>.session_id",
            "$.system[0].text<parts>.cc_prompt_id",
            "$.system[0].text<parts>.cch",
            "header:x-claude-code-prompt-id",
            "header:x-claude-code-session-id",
            "header:x-client-request-id",
        }
    ),
    ("codex", _EP_CX_RESP_GET): _CX_RESP_GET_VOLATILE,
    ("codex", _EP_CX_RESP_GUARDIAN): _CX_RESP_GET_VOLATILE
    | frozenset(
        {
            "header:x-codex-parent-thread-id",
            f"header:{_TMD}.parent_thread_id",
        }
    ),
    ("codex", _EP_CX_RESP_POST): frozenset(
        {
            "$.client_metadata.root_turn_id",
            "$.client_metadata.session_id",
            "$.client_metadata.thread_id",
            "$.client_metadata.turn_id",
            f"$.client_metadata.{_TMD}.context_window_id",
            f"$.client_metadata.{_TMD}.root_turn_id",
            f"$.client_metadata.{_TMD}.sampling_request_id",
            f"$.client_metadata.{_TMD}.session_id",
            f"$.client_metadata.{_TMD}.thread_id",
            f"$.client_metadata.{_TMD}.turn_id",
            f"$.client_metadata.{_TMD}.turn_started_at_unix_ms",
            f"$.client_metadata.{_TMD}.window_id",
            "$.client_metadata.x-codex-window-id",
            "$.prompt_cache_key",
            "header:session-id",
            "header:thread-id",
            "header:x-client-request-id",
            f"header:{_TMD}.context_window_id",
            f"header:{_TMD}.root_turn_id",
            f"header:{_TMD}.session_id",
            f"header:{_TMD}.thread_id",
            f"header:{_TMD}.turn_id",
            f"header:{_TMD}.turn_started_at_unix_ms",
            f"header:{_TMD}.window_id",
            "header:x-codex-window-id",
        }
    ),
    ("codex", "GET chatgpt.com/backend-api/ps/plugins/installed"): frozenset(
        {"header:user-agent"}
    ),
}

EMBEDDED_JSON = {
    ("claude", _EP_CL_MSG): re.compile(r"^\$\.metadata\.user_id$"),
    ("codex", _EP_CX_RESP_GET): re.compile(r"^header:x-codex-turn-metadata$"),
    ("codex", _EP_CX_RESP_GUARDIAN): re.compile(r"^header:x-codex-turn-metadata$"),
    ("codex", _EP_CX_RESP_POST): re.compile(
        r"^(?:header:|\$\.client_metadata\.)x-codex-turn-metadata$"
    ),
}

AGY_CONTENTS_TS_RE = re.compile(
    r"^\$\.request\.contents\[\d+\]\.parts\[\d+\]\.text<parts>\."
    r"(additional_metadata_local_time|system_restart_notice_timestamp)$"
)
CODEX_INPUT_META_RE = re.compile(
    r"^\$\.input\[\d+\]\.(id|"
    r"internal_chat_message_metadata_passthrough\.(create_time|turn_id))$"
)
CODEX_UA_BASE_RE = re.compile(r"^([a-z0-9_.-]+)/([0-9][^\s/]*) .+")
CODEX_UA_ORIGINATOR_ENDPOINTS: frozenset[str] = frozenset(
    {
        "GET chatgpt.com/backend-api/wham/accounts/check",
        "GET chatgpt.com/backend-api/codex/models",
        _EP_CX_STATSIG,
    }
)


def strip_codex_ua_originator(ua: str) -> str:
    """Strip a matching trailing ` (<originator>; <version>)` suffix."""
    match = CODEX_UA_BASE_RE.match(ua)
    if not match:
        return ua
    suffix = f" ({match.group(1)}; {match.group(2)})"
    if not ua.endswith(suffix):
        return ua
    base = ua[: -len(suffix)]
    return base if CODEX_UA_BASE_RE.match(base) else ua
