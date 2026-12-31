"""Strict value/header diff helpers and decoded payload scanners for Layer 2."""

from __future__ import annotations

import base64
import contextlib
import difflib
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import groupby, zip_longest
from typing import Any

from e2e.wire_fuzz_codec import (
    parse_embedded_json,
    split_composite_text,
    sub_obj,
    sub_str,
)
from e2e.wire_fuzz_mask_data import (
    CODEX_UA_ORIGINATOR_ENDPOINTS,
    EMBEDDED_JSON,
    strip_codex_ua_originator,
)
from e2e.wire_fuzz_pb import decode_clearcut_log
from e2e.wire_fuzz_spec import WireFuzzSpec


@dataclass(frozen=True)
class Finding:
    """One wire, checksum, exit-code, leak, or filesystem discrepancy."""

    category: str
    endpoint: str
    detail: str
    allowlisted: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this finding to a plain dictionary."""
        return asdict(self)


def _short(val: Any, limit: int = 200) -> Any:
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    text = val if isinstance(val, str) else json.dumps(val, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "...<trunc>"


def with_hook_exec_subs(
    spec: WireFuzzSpec,
    c2_reqs: list[dict[str, Any]],
    subs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Append ephemeral `borrow-<hex>` container path subs after raw leak scan."""
    if spec.driver != "hook_exec" or not subs:
        return subs
    cfg_path_s = subs[0][0]
    subdir = os.path.basename(cfg_path_s)
    croot = os.path.dirname(os.path.dirname(cfg_path_s))
    pat = re.compile(re.escape(croot) + r"/(borrow-[0-9a-f]{12})/" + re.escape(subdir))
    found = sorted(set(pat.findall(json.dumps(c2_reqs))))
    prefix = [(f"{croot}/{bid}/{subdir}", "<CFG>") for bid in found]
    suffix = [(bid, "<SID>") for bid in found]
    return [*prefix, *subs, *suffix]


def decoded_req_blob(req: dict[str, Any]) -> str:
    """Serialize headers, query, and decoded body (incl. `body_b64`) for scan."""
    parts: list[str] = [
        json.dumps(req.get("headers") or {}),
        str(req.get("query") or ""),
    ]
    if req.get("body_json") is not None:
        parts.append(json.dumps(req["body_json"]))
    elif req.get("body_text"):
        parts.append(str(req["body_text"]))
    elif req.get("body_b64"):
        raw = base64.b64decode(req["body_b64"])
        if req.get("host") == "play.googleapis.com" and req.get("path") == "/log":
            with contextlib.suppress(ValueError):
                parts.append(json.dumps(decode_clearcut_log(raw)))
        parts.append(raw.decode("utf-8", "replace"))
    return "\n".join(parts)


def _diff_strings(
    ctx: tuple[str, str],
    vals: tuple[str, str],
    path: str,
    out: list[tuple[str, Any, Any]],
) -> None:
    prov, ep = ctx
    a, b = vals
    sa = split_composite_text(prov, ep, path, a)
    sb = split_composite_text(prov, ep, path, b)
    if sa is not None and sb is not None:
        diff_values(ctx, (sa, sb), f"{path}<parts>", out)
        return
    embedded = EMBEDDED_JSON.get(ctx)
    if embedded and embedded.match(path):
        ja, jb = parse_embedded_json(a), parse_embedded_json(b)
        if ja is not None and jb is not None:
            diff_values(ctx, (ja, jb), f"{path}<json>", out)
            return
    if len(a) > 260 or len(b) > 260:
        la, lb = a.splitlines(keepends=True), b.splitlines(keepends=True)
        if len(la) == len(lb) > 1:
            for i, (x, y) in enumerate(zip(la, lb, strict=True)):
                if x != y:
                    chars = enumerate(zip_longest(x, y))
                    pos = next(j for j, (u, v) in chars if u != v)
                    snippet = slice(max(0, pos - 30), pos + 30)
                    out.append((f"{path}[line:{i}]", x[snippet], y[snippet]))
            return
        sm = difflib.SequenceMatcher(None, a, b)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                ctx_a = a[max(0, i1 - 30) : min(len(a), i2 + 30)]
                ctx_b = b[max(0, j1 - 30) : min(len(b), j2 + 30)]
                out.append((f"{path}[span:{i1}:{i2}]", ctx_a, ctx_b))
        return
    out.append((path, a, b))


def diff_values(
    ctx: tuple[str, str],
    vals: tuple[Any, Any],
    path: str,
    out: list[tuple[str, Any, Any]],
) -> None:
    """Recursive exact value diff with composite-text and embedded-JSON unwrap."""
    a, b = vals
    if type(a) is not type(b):
        out.append(
            (
                path,
                f"<{type(a).__name__}>{_short(a, 140)}",
                f"<{type(b).__name__}>{_short(b, 140)}",
            )
        )
        return
    if isinstance(a, str):
        if a != b:
            _diff_strings(ctx, (a, b), path, out)
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append((f"{path}.{k}", "<MISSING>", _short(b[k])))
            elif k not in b:
                out.append((f"{path}.{k}", _short(a[k]), "<MISSING>"))
            else:
                diff_values(ctx, (a[k], b[k]), f"{path}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((f"{path}.<len>", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            diff_values(ctx, (x, y), f"{path}[{i}]", out)
    elif a != b:
        out.append((path, a, b))


def diff_headers_exact(
    prov: str,
    ep: str,
    h1: list[list[str]],
    h2: list[list[str]],
    subs: list[tuple[str, str]],
) -> list[tuple[str, Any, Any]]:
    """Compare exact header sequence, casing, duplicates, and values."""
    diffs: list[tuple[str, Any, Any]] = []
    n1 = [(k, sub_str(v, subs)) for k, v in h1]
    n2 = [(k, sub_str(v, subs)) for k, v in h2]
    k1_raw, k2_raw = [k for k, _ in n1], [k for k, _ in n2]
    k1_low, k2_low = [k.lower() for k, _ in n1], [k.lower() for k, _ in n2]
    if k1_raw != k2_raw:
        if Counter(k1_raw) == Counter(k2_raw):
            diffs.append(("header_order", k1_raw, k2_raw))
        elif k1_low == k2_low:
            diffs.append(("header_casing", k1_raw, k2_raw))
        else:
            diffs.append(("header_keys_seq", k1_raw, k2_raw))
    m1: dict[str, list[str]] = defaultdict(list)
    m2: dict[str, list[str]] = defaultdict(list)
    for k, v in n1:
        m1[k.lower()].append(v)
    for k, v in n2:
        m2[k.lower()].append(v)
    for hk in sorted(set(m1) | set(m2)):
        v1, v2 = m1.get(hk), m2.get(hk)
        if v1 != v2:
            if v1 is None:
                diffs.append((f"header:{hk}", "<MISSING>", v2))
            elif v2 is None:
                diffs.append((f"header:{hk}", v1, "<MISSING>"))
            elif len(v1) == 1 and len(v2) == 1:
                diff_values((prov, ep), (v1[0], v2[0]), f"header:{hk}", diffs)
            else:
                diff_values((prov, ep), (v1, v2), f"header:{hk}", diffs)
    return diffs


_CX_PLUGINS_EP = "GET chatgpt.com/backend-api/ps/plugins/installed"
_CX_PLUGINS_QUERIES = frozenset({"limit=200", "limit=200&includeDownloadUrls=true"})


def _pair_sort_key(
    prov: str, ep: str, req: dict[str, Any], subs: list[tuple[str, str]]
) -> tuple[str, str, str]:
    q = sub_str(str(req.get("query") or ""), subs)
    ua = str((req.get("headers") or {}).get("user-agent") or "")
    if prov == "codex" and ep in CODEX_UA_ORIGINATOR_ENDPOINTS:
        ua = strip_codex_ua_originator(ua)
    body = req.get("body_json")
    tag = ""
    if isinstance(body, dict):
        if "method" in body:
            tag = str(body["method"])
        elif "requestId" in body:
            tag = (
                "checkpoint"
                if str(body["requestId"]).startswith("checkpoint/")
                else "main"
            )
    return (q, ua, tag)


_CLAUDE_TURN1_ACCT_SUBS: list[tuple[str, str]] = [
    ("sk-ant-oat-FAKE-fuzz-cl-2", "sk-ant-oat-FAKE-fuzz-cl-1"),
    ("acct-uuid-fuzz-cl-2", "acct-uuid-fuzz-cl-1"),
    ("cl-2@example.invalid", "cl-1@example.invalid"),
    ("org-uuid-fuzz-cl-2", "org-uuid-fuzz-cl-1"),
]


def remap_claude_turn1_acct(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map Case 1 synthetic `cl-2` identities to `cl-1` for Claude Turn 1 diff."""
    mapped: list[dict[str, Any]] = []
    for req in reqs:
        out = dict(req)
        if "headers_list" in req:
            out["headers_list"] = [
                [k, sub_str(v, _CLAUDE_TURN1_ACCT_SUBS)] for k, v in req["headers_list"]
            ]
        if isinstance(req.get("headers"), dict):
            out["headers"] = {
                k: sub_str(v, _CLAUDE_TURN1_ACCT_SUBS)
                for k, v in req["headers"].items()
            }
        if req.get("query"):
            out["query"] = sub_str(str(req["query"]), _CLAUDE_TURN1_ACCT_SUBS)
        if req.get("body_json") is not None:
            out["body_json"] = sub_obj(req["body_json"], _CLAUDE_TURN1_ACCT_SUBS)
        if req.get("body_text") is not None:
            out["body_text"] = sub_str(str(req["body_text"]), _CLAUDE_TURN1_ACCT_SUBS)
        mapped.append(out)
    return mapped


_PairCostFn = Callable[[dict[str, Any], dict[str, Any]], tuple[int, ...]]


def _add_cost(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _pair_ordered(
    lx: list[dict[str, Any]],
    ly: list[dict[str, Any]],
    key: Callable[[dict[str, Any]], tuple[str, str, str]],
    extra_cost: _PairCostFn,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if not lx or not ly:
        return []
    if len(lx) == len(ly):
        return list(zip(lx, ly, strict=True))

    short, long = sorted((lx, ly), key=len)
    m, n = len(long), len(short)
    if n == 1:
        only = short[0]
        return [(r, only) if long is lx else (only, r) for r in long]

    long_k, short_k = [key(r) for r in long], [key(r) for r in short]
    slack = m - n
    dp: list[dict[int, tuple[int, ...]]] = []
    back: list[dict[int, int]] = []
    for i in range(m):
        row: dict[int, tuple[int, ...]] = {}
        prev_row: dict[int, int] = {}
        lo, hi = max(0, i - slack), min(i, n - 1)
        for j in range(lo, hi + 1):
            r1, r2 = (long[i], short[j]) if long is lx else (short[j], long[i])
            step = (int(long_k[i] != short_k[j]), *extra_cost(r1, r2))
            if i == 0:
                row[j] = step
                prev_row[j] = -1
            else:
                cands = [pj for pj in (j, j - 1) if pj in dp[i - 1]]
                best = min(cands, key=lambda pj: dp[i - 1][pj])
                row[j] = _add_cost(dp[i - 1][best], step)
                prev_row[j] = best
        dp.append(row)
        back.append(prev_row)
    chosen = [0] * m
    j = n - 1
    for i in range(m - 1, -1, -1):
        chosen[i] = j
        j = back[i][j]
    return [
        (long[i], short[chosen[i]]) if long is lx else (short[chosen[i]], long[i])
        for i in range(m)
    ]


def pair_stream_requests(
    ctx: tuple[str, str, str],
    lists: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    subs: list[tuple[str, str]],
    *,
    volatile_count: bool,
    pair_cost: _PairCostFn,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[Finding]]:
    """Pair requests for one endpoint, checking surplus requests on both sides."""
    prov, stream_prefix, ep = ctx
    plugins = prov == "codex" and ep == _CX_PLUGINS_EP

    def key(req: dict[str, Any]) -> tuple[str, str, str]:
        if plugins:
            return sub_str(str(req.get("query") or ""), subs), "", ""
        return _pair_sort_key(prov, ep, req, subs)

    lx, ly = (sorted(reqs, key=key) for reqs in lists)
    if not volatile_count:
        return _pair_ordered(lx, ly, key, pair_cost), []

    ga, gb = ({k: list(group) for k, group in groupby(reqs, key)} for reqs in (lx, ly))
    pairs = []
    for k in sorted(ga.keys() & gb.keys()):
        pairs.extend(_pair_ordered(ga.pop(k), gb.pop(k), key, pair_cost))
    if not plugins:
        a = [r for group_a in ga.values() for r in group_a]
        b = [r for group_b in gb.values() for r in group_b]
        if a or b:
            pairs.extend(_pair_ordered(a or lx[-1:], b or ly[-1:], key, pair_cost))
        return pairs, []

    extra = []
    for k in sorted(ga.keys() | gb.keys()):
        q, a, b = k[0], ga.get(k, []), gb.get(k, [])
        if q not in _CX_PLUGINS_QUERIES:
            side = f"case1={len(a)} vs case2={len(b)}"
            extra.append(
                Finding("query_diff", f"{stream_prefix}{ep}", f"query {q!r}: {side}")
            )
        elif a and ly:
            pairs.extend((r, {**ly[0], "query": r.get("query", "")}) for r in a)
        elif b and lx:
            pairs.extend(({**lx[0], "query": r.get("query", "")}, r) for r in b)
    return pairs, extra


def diff_stream_pairs(
    ctx: tuple[str, str, str],
    lists: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    subs: list[tuple[str, str]],
    diff_pair: Callable[[tuple[dict[str, Any], dict[str, Any]]], list[Finding]],
    *,
    volatile_count: bool,
) -> list[Finding]:
    """Pair requests for one endpoint by minimum diff cost and collect findings."""
    cache: dict[tuple[int, int], list[Finding]] = {}

    def run_pair(r1: dict[str, Any], r2: dict[str, Any]) -> list[Finding]:
        pair_key = (id(r1), id(r2))
        if pair_key not in cache:
            cache[pair_key] = diff_pair((r1, r2))
        return cache[pair_key]

    def pair_cost(
        r1: dict[str, Any], r2: dict[str, Any]
    ) -> tuple[int, int, int, int, int]:
        fs = run_pair(r1, r2)
        active = [f for f in fs if f.allowlisted is None]
        body = any(f.category == "body_diff" for f in active)
        return (int(body), int(bool(active)), int(bool(fs)), len(active), len(fs))

    pairs, out = pair_stream_requests(
        ctx, lists, subs, volatile_count=volatile_count, pair_cost=pair_cost
    )
    for r1, r2 in pairs:
        out.extend(run_pair(r1, r2))
    return out
