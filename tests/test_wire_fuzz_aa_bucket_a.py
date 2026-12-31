"""Unit tests for Bucket A A-vs-A rules, Bucket B boundaries, and proxy leaks."""

from __future__ import annotations

import json
from typing import Any

from _wire_fuzz_fakes import make_req as _req
from _wire_fuzz_fakes import make_spec as _spec
from e2e import wire_fuzz_diff as diff_mod

_EP_CL_MSG = "POST api.anthropic.com/v1/messages"
_EP_CX_ACCOUNTS = "GET chatgpt.com/backend-api/wham/accounts/check"
_EP_CX_PLUGINS = "GET chatgpt.com/backend-api/ps/plugins/installed"
_EP_CX_MCP = "POST chatgpt.com/backend-api/ps/mcp"
_EP_AG_ADMIN = "POST daily-cloudcode-pa.googleapis.com/v1internal:fetchAdminControls"
_EP_AG_USERINFO = "GET www.googleapis.com/oauth2/v2/userinfo"
_EP_AG_GEN = "POST daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent"


def test_rules_9_10_codex_bg_poll_counts_keep_headers_strict() -> None:
    sp = _spec("codex", driver="app_server")
    acc1 = _req(_EP_CX_ACCOUNTS, auth="Bearer tok-1")
    acc2 = _req(_EP_CX_ACCOUNTS, auth="Bearer tok-2")
    p200 = _req(_EP_CX_PLUGINS, query="limit=200", auth="Bearer tok-1")
    p200_bad = _req(_EP_CX_PLUGINS, query="limit=200", auth="Bearer tok-2")
    pdl = _req(
        _EP_CX_PLUGINS,
        query="limit=200&includeDownloadUrls=true",
        auth="Bearer tok-1",
    )
    assert diff_mod.diff_request_streams(sp, [acc1], [], []) == []
    assert diff_mod.diff_request_streams(sp, [], [p200, p200, pdl], []) == []
    acc_hdr = diff_mod.diff_request_streams(sp, [acc1, acc1], [acc2], [])
    assert any(f.category == "header_diff" for f in acc_hdr)
    plug_hdr = diff_mod.diff_request_streams(sp, [p200], [p200_bad, pdl], [])
    assert any(f.category == "header_diff" for f in plug_hdr)


def test_rules_11_12_agy_bg_poll_counts_keep_zero_and_payloads_strict() -> None:
    sp = _spec("agy", mode="sandbox")
    adm1 = _req(_EP_AG_ADMIN, auth="Bearer ag-1", body_json={"project": "p1"})
    adm_body = _req(_EP_AG_ADMIN, auth="Bearer ag-1", body_json={"project": "p2"})
    adm_hdr = _req(_EP_AG_ADMIN, auth="Bearer ag-2", body_json={"project": "p1"})
    ui1 = _req(_EP_AG_USERINFO, auth="Bearer ag-1")
    ui_hdr = _req(_EP_AG_USERINFO, auth="Bearer ag-2")
    assert diff_mod.diff_request_streams(sp, [adm1, adm1], [adm1], []) == []
    assert diff_mod.diff_request_streams(sp, [ui1, ui1], [ui1], []) == []
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [adm1], [], [])
    )
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [ui1], [], [])
    )
    assert any(
        f.category == "body_diff"
        for f in diff_mod.diff_request_streams(sp, [adm1, adm1], [adm_body], [])
    )
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(sp, [adm1, adm1], [adm_hdr], [])
    )
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(sp, [ui1, ui1], [ui_hdr], [])
    )


def test_bucket_b_boundaries_never_exempt() -> None:
    cx_sp = _spec("codex", driver="app_server")
    mcp1 = _req(_EP_CX_MCP, auth="Bearer jwt-old", body_json={"method": "list"})
    mcp2 = _req(_EP_CX_MCP, auth="Bearer jwt-new", body_json={"method": "list"})
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(cx_sp, [mcp1], [mcp2], [])
    )
    d_acc1 = _req(_EP_CX_ACCOUNTS, auth="Bearer jwt-old", source="daemon")
    d_acc2 = _req(_EP_CX_ACCOUNTS, auth="Bearer jwt-new", source="daemon")
    d_opts = diff_mod.DiffOpts(stream_prefix="daemon:")
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(cx_sp, [d_acc1], [d_acc2], [], d_opts)
    )
    ag_sp = _spec("agy", mode="sandbox")
    c1 = {
        "returncode": 1,
        "wire": {"requests": [_req(_EP_AG_USERINFO)], "errors": []},
    }
    c2 = {
        "returncode": 0,
        "wire": {
            "requests": [_req(_EP_AG_USERINFO), _req(_EP_AG_GEN, body_json={})],
            "errors": [],
        },
    }
    cats = {
        f.category for f in diff_mod.diff_wire_captures(ag_sp, (c1, c2), [], is_aa=True)
    }
    assert {"baseline_failure", "exit_code_mismatch", "request_count_diff"} <= cats
    cl_sp = _spec("claude")
    m1 = _req(_EP_CL_MSG, body_json={"model": "m1", "messages": [{"content": "a"}]})
    m2 = _req(_EP_CL_MSG, body_json={"model": "m2", "messages": [{"content": "a"}]})
    assert any(
        f.category == "body_diff"
        for f in diff_mod.diff_request_streams(cl_sp, [m1], [m2], [])
    )


def test_proxy_mode_header_and_disk_secret_leaks_rejected() -> None:
    sp = _spec("claude")
    clean_req = _req(_EP_CL_MSG, auth="Bearer sk-real", body_json={"model": "m1"})
    leaked_req = _req(_EP_CL_MSG, auth="Bearer sk-real", body_json={"model": "m1"})
    leaked_req["headers_list"].append(["via", "1.1 cliproxycli"])
    leaked_req["headers"]["via"] = "1.1 cliproxycli"
    c1 = {"returncode": 0, "wire": {"requests": [clean_req], "errors": []}}
    c2 = {
        "returncode": 0,
        "wire": {"requests": [leaked_req], "errors": []},
        "secret_leaked": "sid-1/claude/.credentials.json",
    }
    cats = {f.category for f in diff_mod.diff_wire_captures(sp, (c1, c2), [])}
    assert {"proxy_header_leak", "proxy_secret_leak", "suspect_leak"} <= cats


def test_codex_guardian_prewarm_split_preserves_main_ws_and_auth() -> None:
    sp = _spec("codex")
    ep_get = "GET chatgpt.com/backend-api/codex/responses"
    ep_post = "POST chatgpt.com/backend-api/codex/responses"

    def ws_req(
        tid: str,
        *,
        auth: str = "Bearer jwt-1",
        parent: str | None = None,
        subagent: str | None = None,
        request_kind: str = "prewarm",
    ) -> dict[str, Any]:
        tmd: dict[str, Any] = {
            "session_id": tid,
            "thread_id": tid,
            "window_id": f"{tid}:0",
            "context_window_id": f"ctx-{tid}",
            "request_kind": request_kind,
        }
        hdrs: list[list[str]] = [["host", "chatgpt.com"], ["authorization", auth]]
        if parent is not None:
            tmd["parent_thread_id"] = parent
            hdrs.append(["x-codex-parent-thread-id", parent])
        if subagent is not None:
            tmd["subagent_kind"] = subagent
            hdrs.append(["x-openai-subagent", subagent])
        hdrs.append(["x-codex-turn-metadata", json.dumps(tmd, separators=(",", ":"))])
        req = _req(ep_get, auth=auth)
        req["headers_list"] = hdrs
        req["headers"] = {k.lower(): v for k, v in hdrs}
        return req

    u1, u2 = ws_req("t1"), ws_req("t2")
    g1 = ws_req("g1", parent="t1", subagent="guardian")
    g2 = ws_req("g2", parent="t2", subagent="guardian")
    g_bad = ws_req("g3", auth="Bearer jwt-2", parent="t3", subagent="guardian")
    assert diff_mod.diff_request_streams(sp, [u1], [u2, g1], []) == []
    assert diff_mod.diff_request_streams(sp, [u1, g1], [u2, g2], []) == []
    assert any(
        f.category == "header_diff" and "header:authorization" in f.detail
        for f in diff_mod.diff_request_streams(sp, [u1, g1], [u2, g_bad], [])
    )
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [u1], [u2, u2], [])
    )
    g_turn = ws_req("g4", parent="t4", subagent="guardian", request_kind="turn")
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [u1], [u2, g_turn], [])
    )
    post_g = _req(ep_post, body_json={"input": "x"})
    post_g["headers_list"].append(["x-openai-subagent", "guardian"])
    post_g["headers"]["x-openai-subagent"] = "guardian"
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [post_g], [], [])
    )


def test_codex_statsig_bootstrap_count_and_ua_originator_keep_auth_strict() -> None:
    sp = _spec("codex")
    ep = "POST chatgpt.com/backend-api/wham/statsig/bootstrap"
    short_ua = "codex_cli_rs/0.180.0 (Ubuntu 24.4.0; x86_64) unknown"
    full_ua = f"{short_ua} (codex_cli_rs; 0.180.0)"

    def statsig(
        ua: str, *, auth: str = "Bearer jwt-1", app: str = "codex-cli"
    ) -> dict[str, Any]:
        req = _req(ep, auth=auth, body_json={"target_app": app})
        req["headers_list"].append(["user-agent", ua])
        req["headers"]["user-agent"] = ua
        return req

    r_short = statsig(short_ua)
    r_full = statsig(full_ua)
    r_ref = statsig(full_ua, auth="Bearer jwt-2")
    r_body = statsig(short_ua, app="other")
    assert any(
        f.category == "request_count_diff"
        for f in diff_mod.diff_request_streams(sp, [r_short], [], [])
    )
    for prefix in ("daemon:", "daemon_refresh_ab:"):
        assert (
            diff_mod.diff_request_streams(
                sp, [r_short], [], [], diff_mod.DiffOpts(stream_prefix=prefix)
            )
            == []
        )
    for opts in (
        diff_mod.DiffOpts(),
        diff_mod.DiffOpts(stream_prefix="daemon:"),
        diff_mod.DiffOpts(stream_prefix="daemon_refresh_ab:"),
    ):
        assert (
            diff_mod.diff_request_streams(sp, [r_short], [r_short, r_full], [], opts)
            == []
        )
        assert any(
            f.category == "header_diff" and "header:authorization" in f.detail
            for f in diff_mod.diff_request_streams(
                sp, [r_short, r_ref], [r_short], [], opts
            )
        )
        assert any(
            f.category == "body_diff"
            for f in diff_mod.diff_request_streams(sp, [r_short], [r_body], [], opts)
        )
