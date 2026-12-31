"""Composite-text splitters, body parsers, and alignment keys for Layer 2."""

from __future__ import annotations

import base64
import contextlib
import json
import re
from typing import Any

from e2e.wire_fuzz_pb import decode_clearcut_log

_AGY_CONTENTS_TEXT_RE = re.compile(
    r"^\$\.request\.contents\[\d+\]\.parts\[\d+\]\.text$"
)
_CX_TOOL_DESC_RE = re.compile(r"^\$\.tools\[\d+\]\.tools\[\d+\]\.description$")
_CX_MODEL_OVERRIDES_RE = re.compile(
    r"(?:No picker-visible model overrides are currently loaded\.|"
    r"Available model overrides \(optional; inherited parent model is "
    r"preferred\):(?:\n- `[^\n]+)+)"
)
_AGY_LOCAL_TIME_RE = re.compile(
    r"(The current local time is: )" r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)(\.)"
)
_AGY_RESTART_TS_RE = re.compile(
    r"(\[Message\] timestamp=)"
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)"
    r"( sender=system priority=MESSAGE_PRIORITY_LOW content=\[Notice\])"
)
_STD_AGY_PERF_KEYS = frozenset(
    {
        "ideName",
        "ideVersion",
        "os",
        "subclientType",
        "environmentType",
        "executionMode",
        "surface",
        "machineId",
        "error_count",
        "sum_micros",
        "max_micros",
        "count",
    }
)


def sub_str(text: str, subs: list[tuple[str, str]]) -> str:
    """Apply harness-path substitutions only (zero regex masking)."""
    for old, new in subs:
        if old and old in text:
            text = text.replace(old, new)
    return text


def sub_obj(obj: Any, subs: list[tuple[str, str]]) -> Any:
    """Recursively apply harness-path substitutions to a JSON-like object."""
    if isinstance(obj, str):
        return sub_str(obj, subs)
    if isinstance(obj, list):
        return [sub_obj(x, subs) for x in obj]
    if isinstance(obj, dict):
        return {sub_str(str(k), subs): sub_obj(v, subs) for k, v in obj.items()}
    return obj


def parse_embedded_json(val: str) -> dict[str, Any] | list[Any] | None:
    """Parse a string field that holds a JSON object or array."""
    if val.strip()[:1] in ("{", "["):
        with contextlib.suppress(ValueError):
            return json.loads(val)
    return None


def endpoint_key(req: dict[str, Any]) -> str:
    """Return canonical endpoint key, splitting Clearcut and Codex guardian prewarm."""
    base = f"{req['method']} {req['host']}{req['path']}"
    if req.get("host") == "play.googleapis.com" and req.get("path") == "/log":
        b64 = req.get("body_b64")
        if isinstance(b64, str) and b64:
            try:
                dec = decode_clearcut_log(base64.b64decode(b64))
                return f"{base}[log_source={dec.get('log_source')}]"
            except ValueError:
                return f"{base}[log_source=parse_error]"
    if (
        req.get("method") == "GET"
        and req.get("host") == "chatgpt.com"
        and req.get("path") == "/backend-api/codex/responses"
        and (req.get("headers") or {}).get("x-openai-subagent") == "guardian"
    ):
        tmd = parse_embedded_json(
            str((req.get("headers") or {}).get("x-codex-turn-metadata") or "")
        )
        if isinstance(tmd, dict) and tmd.get("request_kind") == "prewarm":
            return f"{base}[subagent=guardian]"
    return base


def parse_req_body(req: dict[str, Any], subs: list[tuple[str, str]]) -> Any:
    """Parse request body (JSON, Clearcut protobuf, raw bytes, or text)."""
    if req.get("body_json") is not None:
        return sub_obj(req["body_json"], subs)
    if req.get("body_b64") is not None:
        raw = base64.b64decode(req["body_b64"])
        if req.get("host") == "play.googleapis.com" and req.get("path") == "/log":
            try:
                return sub_obj(decode_clearcut_log(raw), subs)
            except ValueError:
                return {"<raw_bytes_hex>": raw.hex()}
        return {"<raw_bytes_hex>": raw.hex()}
    if req.get("body_text"):
        return sub_str(str(req["body_text"]), subs)
    return None


def split_composite_text(
    prov: str, ep: str, path: str, text: str
) -> dict[str, Any] | None:
    """Split known composite prompt fields so non-volatile bytes stay exact."""
    if (
        prov == "claude"
        and ep == "POST api.anthropic.com/v1/messages"
        and path == "$.system[0].text"
        and text.startswith("x-anthropic-billing-header:")
    ):
        rest = text[len("x-anthropic-billing-header:") :].strip()
        out: dict[str, Any] = {
            "_prefix": "x-anthropic-billing-header:",
            "_order": [],
        }
        for part in [p.strip() for p in rest.split(";") if p.strip()]:
            if "=" in part:
                k, v = part.split("=", 1)
                out["_order"].append(k)
                out[k] = v
            else:
                out[f"_raw_{len(out)}"] = part
        return out
    if prov == "agy" and "v1internal:streamGenerateContent" in ep:
        return _split_agy_prompt(path, text)
    if prov == "codex" and ep == "POST chatgpt.com/backend-api/codex/responses":
        return _split_codex_tool_desc(path, text)
    return None


_CX_NO_OVERRIDES = "No picker-visible model overrides are currently loaded."


def _split_codex_tool_desc(path: str, text: str) -> dict[str, Any] | None:
    if not _CX_TOOL_DESC_RE.match(path):
        return None
    match = _CX_MODEL_OVERRIDES_RE.search(text)
    if not match:
        return None
    block = match.group(0)
    out: dict[str, Any] = {
        "model_overrides_state": "empty" if block == _CX_NO_OVERRIDES else "loaded",
        "template_text": text[: match.start()] + "<SLOT>" + text[match.end() :],
    }
    if block != _CX_NO_OVERRIDES:
        out["model_overrides_models"] = block.splitlines(keepends=True)[1:]
    return out


def _split_agy_prompt(path: str, text: str) -> dict[str, Any] | None:
    art_pfx = "Artifact Directory Path: <CFG>/antigravity-cli/brain/"
    if path == "$.request.systemInstruction.parts[0].text":
        conv: list[str] = []
        art: list[str] = []
        rest: list[str] = []
        for line in text.splitlines(keepends=True):
            ln = line.splitlines()[0]
            if ln.startswith("Conversation ID: "):
                conv.append(ln[len("Conversation ID: ") :])
                rest.append("Conversation ID: <SLOT>")
            elif ln.startswith(art_pfx):
                art.append(ln[len(art_pfx) :])
                rest.append(f"{art_pfx}<SLOT>")
            else:
                rest.append(ln)
            rest.append(line[len(ln) :])
        if conv or art:
            return {
                "conversation_id": conv[0] if len(conv) == 1 else conv,
                "artifact_dir_uuid": art[0] if len(art) == 1 else art,
                "template_text": "".join(rest),
            }
    if _AGY_CONTENTS_TEXT_RE.match(path):
        m1 = _AGY_LOCAL_TIME_RE.search(text)
        m2 = _AGY_RESTART_TS_RE.search(text)
        if m1 or m2:
            out: dict[str, Any] = {}
            cur = text
            if m1:
                out["additional_metadata_local_time"] = m1.group(2)
                cur = cur[: m1.start(2)] + "<SLOT>" + cur[m1.end(2) :]
            m2b = _AGY_RESTART_TS_RE.search(cur)
            if m2b:
                out["system_restart_notice_timestamp"] = m2b.group(2)
                cur = cur[: m2b.start(2)] + "<SLOT>" + cur[m2b.end(2) :]
            out["template_text"] = cur
            return out
    return None


def _agy_code5_key(code: Any, f6: dict[str, Any]) -> str:
    nm, kv = f6["event_name"], f6.get("kv", {})
    if nm == "hub_store_load_file_missing":
        return f"code{code}:{nm}({kv.get('file_type', '')})"
    if nm == "summary_store_perf":
        op = kv.get("operation") or kv.get("op") or kv.get("method") or ""
        if not op:
            non_std = {k: v for k, v in kv.items() if k not in _STD_AGY_PERF_KEYS}
            op = ",".join(f"{k}={v}" for k, v in sorted(non_std.items()))
        return f"code{code}:{nm}({op})"
    if nm == "summary_store_reconcile":
        return f"code{code}:{nm}({kv.get('trigger') or kv.get('outcome') or ''})"
    return f"code{code}:{nm}"


def agy_2747_event_key(ev: dict[str, Any]) -> str:
    """Natural identity key for aligning Agy Clearcut `log_source=2747` events."""
    code = ev.get("event_code", "?")
    se = ev.get("source_extension", {})
    if not isinstance(se, dict):
        return f"code{code}"
    f6 = se.get("f6")
    if isinstance(f6, dict) and "event_name" in f6:
        return _agy_code5_key(code, f6)
    if code == 2 and isinstance(se.get("f3"), dict):
        return f"code{code}(t={se['f3'].get('f5', '')})"
    if code == 11 and isinstance(se.get("f12"), dict):
        f1 = se["f12"].get("f1")
        st = f1.get("f1", "") if isinstance(f1, dict) else ""
        return f"code{code}(step={st})"
    return f"code{code}"


def canonical_loc(loc: str) -> str:
    """Normalize only occurrence indices `#N` and repeated span indices."""
    s = re.sub(r"#\d+\]", "]", loc)
    s = re.sub(r"\._kv_order\[\d+\]", "._kv_order[*]", s)
    s = re.sub(r"^\$\.log_event\[\d+\]", "$.log_event[*]", s)
    return re.sub(r"\[span:\d+:\d+\]", "[span]", s)
