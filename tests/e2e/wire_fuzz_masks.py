"""Path-pinned A-vs-A volatile matching and finalized A/B allowlist."""

from __future__ import annotations

import re
from typing import Any

from e2e.wire_fuzz_mask_agy import (
    AGY_327_VOLATILE,
    AGY_2747_EXACT,
    AGY_2747_REGEXES,
    AGY_2992_F16_RE,
    AGY_2992_VOLATILE,
)
from e2e.wire_fuzz_mask_data import (
    AGY_CONTENTS_TS_RE,
    CODEX_INPUT_META_RE,
    CODEX_UA_BASE_RE,
    CODEX_UA_ORIGINATOR_ENDPOINTS,
    HEADER_ORDER_VOLATILE_ENDPOINTS,
    NON_BULK_VOLATILE,
    VARIABLE_LEN_ENDPOINTS,
)
from e2e.wire_fuzz_spec import WireFuzzSpec

ALLOWLIST: dict[str, str] = {
    "claude_rollover_cold_cache": (
        "On Claude resume_switch rollover, Case 2 switches accounts (cl-1 -> "
        "cl-2) and clears client-data caches, whereas Case 1 runs both turns "
        "on cl-2; this drops only the cached if-none-match header on "
        "/api/claude_code/policy_limits."
    ),
}

_CX_TOOL_OVERRIDES_STATE_RE = re.compile(
    r"^\$\.tools\[\d+\]\.tools\[\d+\]\.description<parts>\.model_overrides_state$"
)
_CX_TOOL_OVERRIDES_MODELS_RE = re.compile(
    r"^\$\.tools\[\d+\]\.tools\[\d+\]\.description<parts>\.model_overrides_models$"
)
_AGY_OPT_PROJECT_FIELDS: dict[str, str] = {
    "POST daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist": (
        "$.cloudaicompanionProject"
    ),
    "POST daily-cloudcode-pa.googleapis.com/v1internal:listExperiments": "$.project",
}
_AGY_2747_TTFT_COUNT_LOC = "$.log_event.<count:code5:time_to_first_token>"
DAEMON_VOLATILE_COUNT_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("codex", "GET chatgpt.com/backend-api/codex/models"),
        ("codex", "POST chatgpt.com/backend-api/wham/statsig/bootstrap"),
    }
)
VOLATILE_ZERO_COUNT_ENDPOINTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("agy", "POST play.googleapis.com/log[log_source=327]"),
        ("claude", "GET api.anthropic.com/api/directory/plugins"),
        ("codex", "GET chatgpt.com/backend-api/codex/responses[subagent=guardian]"),
        ("codex", "GET chatgpt.com/backend-api/ps/plugins/installed"),
        ("codex", "GET chatgpt.com/backend-api/wham/accounts/check"),
    }
)


def _is_agy_clearcut_gzip_toggle(loc: str, vals: tuple[Any, Any] | None) -> bool:
    if vals is None:
        return False
    v1, v2 = vals
    if loc == "content_encoding":
        return {v1, v2} == {"", "gzip"}
    if loc == "header:content-encoding":
        return (v1 == ["gzip"] and v2 == "<MISSING>") or (
            v1 == "<MISSING>" and v2 == ["gzip"]
        )
    if loc == "header_keys_seq" and isinstance(v1, list) and isinstance(v2, list):
        has1 = "Content-Encoding" in v1
        has2 = "Content-Encoding" in v2
        return (has1 != has2) and (
            [k for k in v1 if k != "Content-Encoding"]
            == [k for k in v2 if k != "Content-Encoding"]
        )
    return False


def _is_agy_2992_volatile(loc: str, vals: tuple[Any, Any] | None) -> bool:
    if loc in AGY_2992_VOLATILE:
        return True
    if vals is None or type(vals[0]) is not int or type(vals[1]) is not int:
        return False
    if loc == "$.log_event[code?].source_extension.f10.f16.<len>":
        return vals[0] >= 1 and vals[1] >= 1
    return bool(AGY_2992_F16_RE.match(loc))


def _is_agy_2747_volatile(loc: str, vals: tuple[Any, Any] | None) -> bool:
    if (
        loc in AGY_2747_EXACT
        or any(rx.match(loc) for rx in AGY_2747_REGEXES)
        or _is_agy_clearcut_gzip_toggle(loc, vals)
    ):
        return True
    if loc == _AGY_2747_TTFT_COUNT_LOC and vals is not None:
        v1, v2 = vals
        return type(v1) is int and type(v2) is int and {v1, v2} == {0, 1}
    return False


def _is_agy_volatile(ep: str, loc: str, vals: tuple[Any, Any] | None = None) -> bool:
    if _AGY_OPT_PROJECT_FIELDS.get(ep) == loc and vals is not None:
        return bool(vals[0] == "<MISSING>" or vals[1] == "<MISSING>")
    if "v1internal:streamGenerateContent" in ep:
        return bool(AGY_CONTENTS_TS_RE.match(loc))
    if ep == "POST play.googleapis.com/log[log_source=2992]":
        return _is_agy_2992_volatile(loc, vals)
    if ep == "POST play.googleapis.com/log[log_source=327]":
        return (
            loc in AGY_327_VOLATILE
            or loc.startswith("$.log_event[*].source_extension.f3.f8.f1")
            or _is_agy_clearcut_gzip_toggle(loc, vals)
        )
    if ep == "POST play.googleapis.com/log[log_source=2747]":
        return _is_agy_2747_volatile(loc, vals)
    return False


def _is_codex_ua_originator_diff(vals: tuple[Any, Any] | None) -> bool:
    if vals is None:
        return False
    v1, v2 = vals
    if not isinstance(v1, str) or not isinstance(v2, str):
        return False
    short, full = (v1, v2) if len(v1) <= len(v2) else (v2, v1)
    match = CODEX_UA_BASE_RE.match(short)
    return bool(match and full == f"{short} ({match.group(1)}; {match.group(2)})")


def _is_codex_model_overrides_diff(loc: str, vals: tuple[Any, Any] | None) -> bool:
    if vals is None:
        return False
    v1, v2 = vals
    if _CX_TOOL_OVERRIDES_STATE_RE.match(loc):
        return {v1, v2} == {"empty", "loaded"}
    if _CX_TOOL_OVERRIDES_MODELS_RE.match(loc):
        return bool(v1 == "<MISSING>" or v2 == "<MISSING>")
    return False


def _is_codex_volatile(ep: str, loc: str, vals: tuple[Any, Any] | None = None) -> bool:
    if ep in CODEX_UA_ORIGINATOR_ENDPOINTS and loc == "header:user-agent":
        return _is_codex_ua_originator_diff(vals)
    if ep == "POST chatgpt.com/backend-api/codex/responses":
        return bool(CODEX_INPUT_META_RE.match(loc)) or (
            _is_codex_model_overrides_diff(loc, vals)
        )
    return False


def is_aa_volatile_field(
    prov: str,
    ep: str,
    loc: str,
    *,
    vals: tuple[Any, Any] | None = None,
) -> bool:
    """Return True iff `(prov, ep, loc)` is a proven A-vs-A volatile field."""
    if loc == "header_order":
        return (prov, ep) in HEADER_ORDER_VOLATILE_ENDPOINTS
    if loc in ("header:content-length", "body_decoded_len"):
        return (prov, ep) in VARIABLE_LEN_ENDPOINTS
    if loc in NON_BULK_VOLATILE.get((prov, ep), ()):
        return True
    if prov == "codex":
        return _is_codex_volatile(ep, loc, vals)
    return prov == "agy" and _is_agy_volatile(ep, loc, vals)


def _classify_claude_rollover(ep: str, loc: str, v1: Any, v2: Any) -> str | None:
    if ep == "GET api.anthropic.com/api/claude_code/policy_limits":
        if loc == "header:if-none-match" and v2 == "<MISSING>":
            return "claude_rollover_cold_cache"
        if (
            loc == "header_keys_seq"
            and isinstance(v1, list)
            and isinstance(v2, list)
            and [k for k in v1 if k.lower() != "if-none-match"] == v2
        ):
            return "claude_rollover_cold_cache"
    return None


def classify_ab_allowlist(
    spec: WireFuzzSpec,
    target: tuple[str, str, str],
    vals: tuple[Any, Any],
    *,
    stream_prefix: str = "",
) -> str | None:
    """Check ONLY the finalized A/B allowlist boundary."""
    kind, ep, loc = target
    v1, v2 = vals
    if spec.provider != "claude" or spec.mode != "host":
        return None
    if spec.driver == "resume_switch" and kind == "field" and not stream_prefix:
        return _classify_claude_rollover(ep, loc, v1, v2)
    return None
