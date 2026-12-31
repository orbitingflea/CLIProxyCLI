"""Strict byte-for-byte Case 1 vs Case 2 wire diff engine for Layer 2."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from typing import Any

from cliproxycli.proxy.rules import STRIPPED_PROXY_HEADERS
from e2e.wire_fuzz_codec import (
    canonical_loc,
    endpoint_key,
    parse_req_body,
    sub_str,
)
from e2e.wire_fuzz_mask_data import VOLATILE_COUNT_ENDPOINTS
from e2e.wire_fuzz_masks import (
    DAEMON_VOLATILE_COUNT_ENDPOINTS,
    VOLATILE_ZERO_COUNT_ENDPOINTS,
    classify_ab_allowlist,
    is_aa_volatile_field,
)
from e2e.wire_fuzz_norm import (
    Finding,
    decoded_req_blob,
    diff_headers_exact,
    diff_stream_pairs,
    remap_claude_turn1_acct,
    with_hook_exec_subs,
)
from e2e.wire_fuzz_spec import WireFuzzSpec
from e2e.wire_fuzz_telemetry import diff_body_aligned
from e2e.wire_fuzz_verify import verify_capture_integrity

_SUSPECT_TOKENS = (
    "/_templates/",
    "/_shared/",
    "cliproxycli",
    "/accounts/cl-",
    "/accounts/cx-",
    "/accounts/ag-",
    "127.0.0.1",
)
_STRIPPED_PROXY_NAMES = frozenset(h.decode("ascii") for h in STRIPPED_PROXY_HEADERS)
_AG_CLEARCUT_2747_EP = "POST play.googleapis.com/log[log_source=2747]"


@dataclass(frozen=True)
class DiffOpts:
    """Flags controlling stream comparison and allowlist behavior."""

    is_aa: bool = False
    stream_prefix: str = ""


def is_forbidden_telemetry_req(
    provider: str,
    req: dict[str, Any],
    *,
    driver: str = "oneshot",
    source: str = "session",
) -> bool:
    """Return True if `req` violates mandatory telemetry-off for `provider`."""
    host = str(req.get("host") or "").lower()
    path = str(req.get("path") or "")
    if provider == "claude":
        return path == "/api/event_logging/v2/batch" or path.startswith(
            "/api/eval/sdk-"
        )
    if provider == "codex":
        return host == "ab.chatgpt.com" or (
            path == "/backend-api/codex/analytics-events/events"
        )
    if source == "daemon":
        return False
    if driver in ("acp", "resume_switch"):
        return host == "play.googleapis.com" or path.startswith(
            "/v1internal:writeTrajectoryAcls"
        )
    return host == "play.googleapis.com"


def _is_leak(spec: WireFuzzSpec, req: dict[str, Any]) -> bool:
    return is_forbidden_telemetry_req(
        spec.provider,
        req,
        driver=spec.driver,
        source=str(req.get("source", "session")),
    )


def _check_telemetry_off(
    spec: WireFuzzSpec, reqs: list[dict[str, Any]], *, prefix: str = ""
) -> list[Finding]:
    out: list[Finding] = []
    for req in reqs:
        if _is_leak(spec, req):
            ep = endpoint_key(req)
            src_pfx = "daemon:" if req.get("source") == "daemon" else ""
            out.append(
                Finding(
                    "telemetry_leak",
                    f"{prefix}{src_pfx}{ep}",
                    f"forbidden telemetry request captured for {spec.provider}",
                )
            )
    return out


def _check_markers_and_leaks(
    spec: WireFuzzSpec,
    c1_reqs: list[dict[str, Any]],
    c2_reqs: list[dict[str, Any]],
    subs: list[tuple[str, str]],
    markers: tuple[str, ...],
) -> list[Finding]:
    out: list[Finding] = []
    c1_blob = "\n".join(decoded_req_blob(r) for r in c1_reqs)
    c2_sess_blob = "\n".join(
        decoded_req_blob(r) for r in c2_reqs if r.get("source", "session") == "session"
    )
    for marker in markers:
        if marker in c1_blob and marker not in c2_sess_blob:
            out.append(
                Finding(
                    "missing_wire_marker",
                    spec.provider,
                    f"marker {marker!r} present in Case 1 wire but missing in Case 2",
                )
            )
    for req in c2_reqs:
        ep = endpoint_key(req)
        hdrs = req.get("headers") or {}
        leaked_hdrs = sorted(_STRIPPED_PROXY_NAMES & set(hdrs))
        if leaked_hdrs:
            out.append(
                Finding(
                    "proxy_header_leak",
                    ep,
                    f"proxy headers leaked upstream: {leaked_hdrs}",
                )
            )
        blob = sub_str(decoded_req_blob(req), subs)
        for suspect in _SUSPECT_TOKENS:
            if suspect in blob:
                pos = blob.find(suspect)
                snip = blob[max(0, pos - 60) : pos + 80]
                out.append(Finding("suspect_leak", ep, f"{suspect!r}: ...{snip}..."))
        if (
            spec.driver == "resume_switch"
            and spec.provider == "claude"
            and req.get("path") == "/v1/messages"
            and "cl-2" in (req.get("headers") or {}).get("authorization", "")
            and "cl-1@example.invalid" in json.dumps(req.get("body_json"))
        ):
            out.append(
                Finding(
                    "cross_account_email_leak",
                    ep,
                    "cl-2 /v1/messages body leaked cl-1@example.invalid",
                )
            )
    return out


def _finding_category(loc: str) -> str:
    if loc.startswith("header"):
        return "header_diff"
    if loc == "query":
        return "query_diff"
    if loc in ("content_encoding", "body_decoded_len"):
        return "wire_meta_diff"
    return "body_diff"


def _without_gzip_padding(req: dict[str, Any]) -> dict[str, Any]:
    """Measure a gzip Claude request by its JSON, without the random padding."""
    if req.get("content_encoding") != "gzip" or req.get("body_json") is None:
        return req
    size = len(str(req["body_text"]).rstrip().encode("utf-8"))
    headers = [
        [key, str(size) if key.lower() == "content-length" else val]
        for key, val in req["headers_list"]
    ]
    return {**req, "headers_list": headers, "body_decoded_len": size}


def _diff_req_pair(
    spec: WireFuzzSpec,
    ep: str,
    subs: list[tuple[str, str]],
    opts: DiffOpts,
    pair: tuple[dict[str, Any], dict[str, Any]],
) -> list[Finding]:
    prov = spec.provider
    r1, r2 = map(_without_gzip_padding, pair) if prov == "claude" else pair
    raw_diffs = diff_headers_exact(
        prov, ep, r1["headers_list"], r2["headers_list"], subs
    )
    q1 = sub_str(str(r1.get("query") or ""), subs)
    q2 = sub_str(str(r2.get("query") or ""), subs)
    if q1 != q2:
        raw_diffs.append(("query", q1, q2))
    for meta_k in ("content_encoding", "body_decoded_len"):
        if r1.get(meta_k) != r2.get(meta_k):
            raw_diffs.append((meta_k, r1.get(meta_k), r2.get(meta_k)))
    raw_diffs.extend(
        diff_body_aligned(prov, ep, parse_req_body(r1, subs), parse_req_body(r2, subs))
    )
    out: list[Finding] = []
    ep_label = f"{opts.stream_prefix}{ep}"
    for loc, v1, v2 in raw_diffs:
        cloc = canonical_loc(loc)
        if is_aa_volatile_field(prov, ep, cloc, vals=(v1, v2)):
            continue
        allow = (
            None
            if opts.is_aa
            else classify_ab_allowlist(
                spec,
                ("field", ep, cloc),
                (v1, v2),
                stream_prefix=opts.stream_prefix,
            )
        )
        out.append(
            Finding(
                _finding_category(loc),
                ep_label,
                f"{loc}: {v1!r} -> {v2!r}",
                allowlisted=allow,
            )
        )
    return out


def _split_batch(
    reqs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Return one request holding every event, and each request without events."""
    bodies = [parse_req_body(r, []) for r in reqs]
    if not all(isinstance(b, dict) for b in bodies):
        return None
    events = [ev for b in bodies for ev in b.get("log_event", [])]
    bare = [
        {**r, "body_json": {**b, "log_event": []}}
        for r, b in zip(reqs, bodies, strict=True)
    ]
    return {**reqs[0], "body_json": {**bodies[0], "log_event": events}}, bare


def _diff_merged_batch(
    spec: WireFuzzSpec,
    ep: str,
    lists: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    subs: list[tuple[str, str]],
    opts: DiffOpts,
) -> list[Finding] | None:
    if ep != _AG_CLEARCUT_2747_EP:
        return None
    split_a, split_b = map(_split_batch, lists)
    if split_a is None or split_b is None:
        return None
    (merged_a, bare_a), (merged_b, bare_b) = split_a, split_b
    out = _diff_req_pair(spec, ep, subs, opts, (merged_a, merged_b))
    for idx in range(1, max(len(bare_a), len(bare_b))):
        pair = bare_a[min(idx, len(bare_a) - 1)], bare_b[min(idx, len(bare_b) - 1)]
        out.extend(_diff_req_pair(spec, ep, subs, opts, pair))
    return out


def diff_request_streams(
    spec: WireFuzzSpec,
    r1_list: list[dict[str, Any]],
    r2_list: list[dict[str, Any]],
    subs: list[tuple[str, str]],
    opts: DiffOpts = DiffOpts(),
) -> list[Finding]:
    """Compare two request streams byte-for-byte after path substitution.

    Forbidden telemetry is left out: the caller reports it as `telemetry_leak`.
    """
    g1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    g2: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for groups, reqs in ((g1, r1_list), (g2, r2_list)):
        for req in reqs:
            if not _is_leak(spec, req):
                groups[endpoint_key(req)].append(req)
    findings: list[Finding] = []
    for ep in sorted(set(g1) | set(g2)):
        a, b = g1.get(ep, []), g2.get(ep, [])
        if a and b and (len(a) > 1 or len(b) > 1):
            merged = _diff_merged_batch(spec, ep, (a, b), subs, opts)
            if merged is not None:
                findings.extend(merged)
                continue
        is_daemon_vol = (
            "daemon" in opts.stream_prefix
            and (spec.provider, ep) in DAEMON_VOLATILE_COUNT_ENDPOINTS
        )
        vol_count = (spec.provider, ep) in VOLATILE_COUNT_ENDPOINTS
        allow_zero = (spec.provider, ep) in VOLATILE_ZERO_COUNT_ENDPOINTS
        count_volatile = is_daemon_vol or (vol_count and (allow_zero or bool(a and b)))
        if len(a) != len(b) and not count_volatile:
            allow = (
                None
                if opts.is_aa
                else classify_ab_allowlist(
                    spec,
                    ("ep_count", ep, "request_count"),
                    (len(a), len(b)),
                    stream_prefix=opts.stream_prefix,
                )
            )
            findings.append(
                Finding(
                    "request_count_diff",
                    f"{opts.stream_prefix}{ep}",
                    f"case1={len(a)} vs case2={len(b)}",
                    allowlisted=allow,
                )
            )
        findings.extend(
            diff_stream_pairs(
                (spec.provider, opts.stream_prefix, ep),
                (a, b),
                subs,
                partial(_diff_req_pair, spec, ep, subs, opts),
                volatile_count=count_volatile,
            )
        )
    return findings


def _has_core_request(provider: str, reqs: list[dict[str, Any]]) -> bool:
    if provider == "claude":
        return any(r.get("path") == "/v1/messages" for r in reqs)
    if provider == "codex":
        return any(
            r.get("method") == "POST"
            and r.get("path") == "/backend-api/codex/responses"
            for r in reqs
        )
    return any(
        str(r.get("path") or "").startswith("/v1internal:streamGenerateContent")
        for r in reqs
    )


def _check_wire_pair(
    provider: str,
    wires: tuple[dict[str, Any], dict[str, Any]],
    req_lists: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    *,
    suffix: str = "",
) -> list[Finding]:
    labels = (f"case1{suffix}", f"case2{suffix}")
    out = [
        Finding("proxy_error", label, str(err))
        for label, wire in zip(labels, wires, strict=True)
        for err in wire.get("errors", [])
    ]
    for label, reqs in zip(labels, req_lists, strict=True):
        out.extend(verify_capture_integrity(label, provider, reqs))
        if not reqs:
            out.append(Finding("empty_wire_capture", f"{label}:{provider}", "0 req"))
        elif not _has_core_request(provider, reqs):
            out.append(
                Finding(
                    "missing_core_request",
                    f"{label}:{provider}",
                    "no core inference request captured",
                )
            )
    return out


def _split_sources(
    reqs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sess = [r for r in reqs if r.get("source", "session") == "session"]
    daemon = [r for r in reqs if r.get("source") == "daemon"]
    return sess, daemon


def _check_capture_health(
    spec: WireFuzzSpec,
    case1: dict[str, Any],
    case2: dict[str, Any],
    c1_all: list[dict[str, Any]],
    c2_all: list[dict[str, Any]],
) -> list[Finding]:
    out = _check_wire_pair(
        spec.provider, (case1["wire"], case2["wire"]), (c1_all, c2_all)
    )
    if case1["returncode"] != 0:
        out.append(
            Finding(
                "baseline_failure",
                f"case1:{spec.provider}",
                f"Case 1 baseline exited rc={case1['returncode']}",
            )
        )
    if spec.driver == "resume_switch":
        if not case1.get("turn2_ran"):
            out.append(
                Finding("resume_turn2_skipped", f"case1:{spec.provider}", "no turn 2")
            )
        if not case2.get("turn2_ran"):
            out.append(
                Finding("resume_turn2_skipped", f"case2:{spec.provider}", "no turn 2")
            )
    return out


def _diff_turn1_captures(
    spec: WireFuzzSpec,
    runs: tuple[dict[str, Any], dict[str, Any]],
    subs: list[tuple[str, str]],
    *,
    markers: tuple[str, ...],
    is_aa: bool,
) -> list[Finding]:
    t1_1 = runs[0].get("turn1_wire")
    t1_2 = runs[1].get("turn1_wire")
    if t1_1 is None and t1_2 is None:
        return []
    w1 = t1_1 if isinstance(t1_1, dict) else {}
    w2 = t1_2 if isinstance(t1_2, dict) else {}
    r1 = list(w1.get("requests", []))
    r2 = list(w2.get("requests", []))
    out = _check_wire_pair(spec.provider, (w1, w2), (r1, r2), suffix=":turn1")
    p1, p2 = ("run1:", "run2:") if is_aa else ("case1:", "case2:")
    out.extend(_check_telemetry_off(spec, r1, prefix=f"turn1:{p1}"))
    out.extend(_check_telemetry_off(spec, r2, prefix=f"turn1:{p2}"))
    if not is_aa:
        out.extend(_check_markers_and_leaks(spec, r1, r2, subs, markers))
        if spec.provider == "claude":
            for req in r2:
                if req.get("path") == "/v1/messages":
                    auth = str((req.get("headers") or {}).get("authorization") or "")
                    if "cl-1" not in auth:
                        out.append(
                            Finding(
                                "header_diff",
                                "turn1:POST api.anthropic.com/v1/messages",
                                f"turn1 expected cl-1 auth, got {auth!r}",
                            )
                        )
    s1, d1 = _split_sources(r1)
    s2, d2 = _split_sources(r2)
    if not is_aa and spec.provider == "claude":
        s1 = remap_claude_turn1_acct(s1)
        d1 = remap_claude_turn1_acct(d1)
    out.extend(diff_request_streams(spec, s1, s2, subs, DiffOpts(is_aa, "turn1:")))
    out.extend(
        diff_request_streams(spec, d1, d2, subs, DiffOpts(is_aa, "turn1:daemon:"))
    )
    return out


def diff_wire_captures(
    spec: WireFuzzSpec,
    runs: tuple[dict[str, Any], dict[str, Any]],
    subs: list[tuple[str, str]],
    *,
    markers: tuple[str, ...] = (),
    is_aa: bool = False,
) -> list[Finding]:
    """Compare Case 1 vs Case 2 captures strictly byte-for-byte."""
    case1, case2 = runs
    c1_all = list(case1["wire"]["requests"])
    c2_all = list(case2["wire"]["requests"])
    findings = _check_capture_health(spec, case1, case2, c1_all, c2_all)
    c1_sess, c1_daemon = _split_sources(c1_all)
    c2_sess, c2_daemon = _split_sources(c2_all)
    if case1["returncode"] != case2["returncode"]:
        allow = (
            None
            if is_aa
            else classify_ab_allowlist(
                spec,
                ("exit_code", spec.provider, "returncode"),
                (case1["returncode"], case2["returncode"]),
            )
        )
        msg = f"case1 rc={case1['returncode']} vs case2 rc={case2['returncode']}"
        findings.append(
            Finding("exit_code_mismatch", spec.provider, msg, allowlisted=allow)
        )
    p1, p2 = ("run1:", "run2:") if is_aa else ("case1:", "case2:")
    findings.extend(_check_telemetry_off(spec, c1_all, prefix=p1))
    findings.extend(_check_telemetry_off(spec, c2_all, prefix=p2))
    if not is_aa:
        if case2.get("template_mutated"):
            msg = f"Case 2 mutated _templates: {case2['template_mutated'][:300]}"
            findings.append(Finding("template_mutated", spec.provider, msg))
        if case2.get("defaults_mutated"):
            findings.append(
                Finding("default_home_mutated", spec.provider, "mutated default home")
            )
        if case2.get("secret_leaked"):
            findings.append(
                Finding(
                    "proxy_secret_leak",
                    spec.provider,
                    f"real secret leaked on disk: {case2['secret_leaked']}",
                )
            )
        findings.extend(_check_markers_and_leaks(spec, c1_all, c2_all, subs, markers))
    diff_subs = with_hook_exec_subs(spec, c2_sess, subs)
    findings.extend(
        _diff_turn1_captures(spec, runs, diff_subs, markers=markers, is_aa=is_aa)
    )
    findings.extend(
        diff_request_streams(spec, c1_sess, c2_sess, diff_subs, DiffOpts(is_aa, ""))
    )
    findings.extend(
        diff_request_streams(
            spec, c1_daemon, c2_daemon, diff_subs, DiffOpts(is_aa, "daemon:")
        )
    )
    return findings
