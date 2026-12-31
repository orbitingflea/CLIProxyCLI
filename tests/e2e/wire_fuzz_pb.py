"""Pure-Python lossless protobuf and Clearcut LogRequest decoder for Layer 2."""

from __future__ import annotations

import contextlib
import json
from collections import defaultdict
from typing import Any


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        res |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return res, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def _printable_utf8(chunk: bytes) -> str | None:
    if not chunk:
        return ""
    try:
        text = chunk.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if all((ord(c) >= 32 and ord(c) != 127) or c in "\t\n\r" for c in text):
        return text
    return None


def _decode_len_field(
    fnum: int, chunk: bytes, depth: int, force_msg_fields: set[int] | None
) -> tuple[int, str, Any]:
    text = _printable_utf8(chunk)
    force = bool(force_msg_fields and fnum in force_msg_fields)
    if not force and text is not None:
        return (fnum, "str", text)
    with contextlib.suppress(ValueError):
        sub = decode_pb(chunk, depth=depth + 1)
        if sub:
            return (fnum, "msg", sub)
    if text is not None:
        return (fnum, "str", text)
    return (fnum, "bytes", chunk.hex())


def decode_pb(
    buf: bytes, *, depth: int = 0, force_msg_fields: set[int] | None = None
) -> list[tuple[int, str, Any]]:
    """Decode raw protobuf wire bytes into `(field_num, wire_kind, value)`."""
    if depth > 10:
        raise ValueError("max protobuf depth")
    pos = 0
    fields: list[tuple[int, str, Any]] = []
    while pos < len(buf):
        tag, pos = _decode_varint(buf, pos)
        fnum, wtype = tag >> 3, tag & 7
        if fnum == 0 or fnum > 536870911:
            raise ValueError(f"bad field number {fnum}")
        if wtype == 0:
            val, pos = _decode_varint(buf, pos)
            fields.append((fnum, "varint", val))
        elif wtype == 1:
            if pos + 8 > len(buf):
                raise ValueError("truncated f64")
            fields.append((fnum, "f64", buf[pos : pos + 8].hex()))
            pos += 8
        elif wtype == 2:
            ln, pos = _decode_varint(buf, pos)
            if pos + ln > len(buf):
                raise ValueError("truncated length-delimited")
            chunk = buf[pos : pos + ln]
            pos += ln
            fields.append(_decode_len_field(fnum, chunk, depth, force_msg_fields))
        elif wtype == 5:
            if pos + 4 > len(buf):
                raise ValueError("truncated f32")
            fields.append((fnum, "f32", buf[pos : pos + 4].hex()))
            pos += 4
        else:
            raise ValueError(f"bad wire type {wtype}")
    return fields


def _collapse(grouped: dict[str, list[Any]]) -> dict[str, Any]:
    return {k: vals[0] if len(vals) == 1 else vals for k, vals in grouped.items()}


def pb_to_structured(fields: list[tuple[int, str, Any]]) -> dict[str, Any]:
    """Convert decoded protobuf fields into a deterministic JSON-like dict."""
    grouped: dict[str, list[Any]] = defaultdict(list)
    for fnum, wt, val in fields:
        values = grouped[f"f{fnum}"]
        if wt == "msg":
            values.append(pb_to_structured(val))
        elif wt in ("f32", "f64", "bytes"):
            values.append(f"{wt}:{val}")
        else:
            values.append(val)
    return _collapse(grouped)


def _sort_flag_lists(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _sort_flag_lists(item)
        return
    if not isinstance(node, dict):
        return
    f43 = node.get("f43")
    if isinstance(f43, dict) and isinstance(f43.get("f1"), list):
        f43["f1"] = sorted(
            f43["f1"],
            key=lambda item: (
                str(item.get("f1", "")) if isinstance(item, dict) else "",
                json.dumps(item, sort_keys=True),
            ),
        )
    for val in node.values():
        _sort_flag_lists(val)


def _decode_source_ext(
    log_source: int | None, fields: list[tuple[int, str, Any]]
) -> dict[str, Any]:
    doc = pb_to_structured(fields)
    if log_source == 2992:
        f10 = doc.get("f10")
        if isinstance(f10, dict) and isinstance(f10.get("f16"), dict):
            f10["f16"] = [f10["f16"]]
        return doc
    if log_source != 2747:
        return doc
    f6 = doc.get("f6")
    if isinstance(f6, dict) and isinstance(f6.get("f1"), str):
        f6["event_name"] = f6.pop("f1")
        entries = f6.pop("f2", [])
        if not isinstance(entries, list):
            entries = [entries]
        grouped: dict[str, list[Any]] = defaultdict(list)
        extras: dict[str, list[Any]] = defaultdict(list)
        order: list[str] = []
        for entry in entries:
            match entry:
                case {"f1": str(key), **fields_by_name}:
                    order.append(key)
                    text = fields_by_name.pop("f2", None)
                    grouped[key].append(text)
                    integer = fields_by_name.get("f3")
                    if type(integer) is int and text == str(integer):
                        fields_by_name["f3"] = None
                    extras[key].append(fields_by_name)
                case _:
                    f6.setdefault("f2", []).append(entry)
        f6["kv"] = _collapse(grouped)
        f6["extra_entries"] = {k: v for k, v in extras.items() if any(v)}
        f6["_kv_order"] = order
    _sort_flag_lists(doc)
    return doc


def decode_clearcut_log(raw: bytes) -> dict[str, Any]:
    """Decode Google Clearcut `LogRequest` protobuf into structured form."""
    top = decode_pb(raw, force_msg_fields={1, 3})
    log_source: int | None = next(
        (val for fnum, wt, val in reversed(top) if fnum == 2 and wt == "varint"),
        None,
    )
    client_info: Any = None
    request_time_ms: int | None = None
    events: list[dict[str, Any]] = []
    other: list[tuple[int, str, Any]] = []
    for fnum, wt, val in top:
        if fnum == 1 and wt == "msg":
            client_info = pb_to_structured(val)
        elif fnum == 2 and wt == "varint":
            continue
        elif fnum == 4 and wt == "varint":
            request_time_ms = val
        elif fnum == 3 and wt == "msg":
            ev_doc: dict[str, Any] = {}
            unknown = []
            for ef, ewt, eval_ in val:
                if ef == 1 and ewt == "varint":
                    ev_doc["event_time_ms"] = eval_
                elif ef == 11 and ewt == "varint":
                    ev_doc["event_code"] = eval_
                elif ef == 6 and ewt == "msg":
                    ev_doc["source_extension"] = _decode_source_ext(log_source, eval_)
                else:
                    unknown.append((ef, ewt, eval_))
            ev_doc.update(pb_to_structured(unknown))
            events.append(ev_doc)
        else:
            other.append((fnum, wt, val))
    res: dict[str, Any] = {
        "log_source": log_source,
        "client_info": client_info,
        "request_time_ms": request_time_ms,
        "log_event": events,
    }
    if other:
        res["other"] = other
    return res
