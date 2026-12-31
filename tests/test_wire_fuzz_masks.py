"""Unit tests for narrow A-vs-A wire-diff normalization rules."""

from __future__ import annotations

import base64
import json
from typing import Any

from _wire_fuzz_fakes import make_req as _req
from _wire_fuzz_fakes import make_spec as _spec
from e2e import wire_fuzz_diff as diff_mod
from e2e import wire_fuzz_masks as masks_mod

_EP_CX_ACCOUNTS = "GET chatgpt.com/backend-api/wham/accounts/check"
_EP_CX_MODELS = "GET chatgpt.com/backend-api/codex/models"
_EP_CX_PLUGINS = "GET chatgpt.com/backend-api/ps/plugins/installed"
_EP_CX_RESP = "POST chatgpt.com/backend-api/codex/responses"
_EP_CL_POLICY = "GET api.anthropic.com/api/claude_code/policy_limits"
_EP_AG_2747 = "POST play.googleapis.com/log[log_source=2747]"
_EP_AG_EXP = "POST daily-cloudcode-pa.googleapis.com/v1internal:listExperiments"
_EP_AG_LCA = "POST daily-cloudcode-pa.googleapis.com/v1internal:loadCodeAssist"


def test_allowlist_strictly_unchanged() -> None:
    assert set(masks_mod.ALLOWLIST) == {"claude_rollover_cold_cache"}
    for prov, mode in (
        ("claude", "sandbox"),
        ("codex", "host"),
        ("codex", "sandbox"),
        ("agy", "host"),
        ("agy", "sandbox"),
    ):
        sp = _spec(prov, mode=mode, driver="resume_switch")
        hit = masks_mod.classify_ab_allowlist(
            sp,
            ("field", _EP_CL_POLICY, "header:if-none-match"),
            ('"e1"', "<MISSING>"),
        )
        assert hit is None


def test_codex_daemon_prefetch_and_query_alignment() -> None:
    sp = _spec("codex", mode="sandbox")
    r_200 = _req(_EP_CX_PLUGINS, query="limit=200")
    r_dl = _req(_EP_CX_PLUGINS, query="limit=200&includeDownloadUrls=true")
    r_acc = _req(_EP_CX_ACCOUNTS)
    r_mod = _req(_EP_CX_MODELS)
    daemon_opts = diff_mod.DiffOpts(stream_prefix="daemon:")
    assert (
        diff_mod.diff_request_streams(
            sp, [r_200, r_dl], [r_200, r_200, r_dl], [], daemon_opts
        )
        == []
    )
    assert diff_mod.diff_request_streams(sp, [r_acc], [], [], daemon_opts) == []
    assert diff_mod.diff_request_streams(sp, [], [r_mod], [], daemon_opts) == []
    r_bad = _req(_EP_CX_PLUGINS, query="limit=999")
    bad_findings = diff_mod.diff_request_streams(
        sp, [r_200], [r_200, r_bad], [], daemon_opts
    )
    assert any(f.category == "query_diff" for f in bad_findings)
    assert diff_mod.diff_request_streams(sp, [r_acc], [], [], diff_mod.DiffOpts()) == []
    assert (
        diff_mod.diff_request_streams(
            sp, [r_200, r_dl], [r_200, r_200, r_dl], [], diff_mod.DiffOpts()
        )
        == []
    )
    sess_mod = diff_mod.diff_request_streams(sp, [r_mod], [], [], diff_mod.DiffOpts())
    assert any(f.category == "request_count_diff" for f in sess_mod)
    sess_bad_q = diff_mod.diff_request_streams(
        sp, [r_200], [r_200, r_bad], [], diff_mod.DiffOpts()
    )
    assert any(f.category == "query_diff" for f in sess_bad_q)


def test_agy_clearcut_2747_latency_and_store_rules() -> None:
    for loc in (
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.load_trajectory_latency_ms",
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.hydrate_slash_commands_latency_ms",
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.user_prompt_submit_hooks_latency_ms",
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.active_user_state_latency_ms",
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.save_media_latency_ms",
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.media_summaries_latency_ms",
        "$.log_event[code5:hub_store_load_succeeded]"
        ".source_extension.f6.kv.client_event_time_ms",
        "$.log_event[code5:hub_store_load_succeeded]"
        ".source_extension.f6._kv_order.<len>",
        "$.log_event[code5:hub_store_load_file_missing(app_state)]"
        ".source_extension.f6.kv.client_event_time_ms",
        "$.log_event[code5:summary_store_reconcile(startup)]"
        ".source_extension.f6.kv.client_event_time_ms",
    ):
        assert masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc)
    assert not masks_mod.is_aa_volatile_field(
        "agy",
        _EP_AG_2747,
        "$.log_event[code5:SEND_USER_CASCADE_MESSAGE_LATENCY]"
        ".source_extension.f6.kv.model",
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy",
        _EP_AG_2747,
        "$.log_event[code5:hub_store_load_succeeded]"
        ".source_extension.f6.kv.file_type",
    )


def test_agy_startup_project_id_and_nonzero_counts() -> None:
    sp = _spec("agy")
    ag_host = "daily-cloudcode-pa.googleapis.com"
    lca_no = _req(
        _EP_AG_LCA,
        headers=[["content-length", "18"], ["host", ag_host]],
        body_json={"metadata": {}},
    )
    lca_p1 = _req(
        _EP_AG_LCA,
        headers=[["content-length", "58"], ["host", ag_host]],
        body_json={"metadata": {}, "cloudaicompanionProject": "fuzz-proj-ag-1"},
    )
    lca_p2 = _req(
        _EP_AG_LCA,
        headers=[["content-length", "58"], ["host", ag_host]],
        body_json={"metadata": {}, "cloudaicompanionProject": "fuzz-proj-ag-2"},
    )
    assert diff_mod.diff_request_streams(sp, [lca_no], [lca_p1], []) == []
    assert (
        diff_mod.diff_request_streams(
            sp, [lca_no, lca_p1], [lca_no, lca_no, lca_p1, lca_p1], []
        )
        == []
    )
    cross = diff_mod.diff_request_streams(sp, [lca_p1], [lca_p2], [])
    assert any(f.category == "body_diff" for f in cross)
    zero = diff_mod.diff_request_streams(sp, [lca_no, lca_p1], [], [])
    assert any(f.category == "request_count_diff" for f in zero)
    assert masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_EXP, "$.project", vals=("<MISSING>", "fuzz-proj-ag-2")
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_EXP, "$.project", vals=("fuzz-proj-ag-1", "fuzz-proj-ag-2")
    )


def test_codex_responses_model_overrides_text_race() -> None:
    sp = _spec("codex")
    hdr = "\n        \n        "
    tail = "\n        Spawn a sub-agent for a well-scoped task."
    no_ov = f"{hdr}No picker-visible model overrides are currently loaded.{tail}"
    model_lines = [
        f"- `gpt-model-{i}`: Capability summary for coding and everyday work. "
        "Reasoning efforts: low (default), medium, high, xhigh, max, ultra. "
        "Service tiers: priority."
        for i in range(11)
    ]
    avail_a = (
        f"{hdr}Available model overrides (optional; inherited parent model is "
        "preferred):\n" + "\n".join(model_lines) + tail
    )
    assert len(avail_a) > 1500
    avail_b = (
        f"{hdr}Available model overrides (optional; inherited parent model is "
        "preferred):\n" + "\n".join(model_lines[:-1]) + tail
    )
    bad_tail = (
        f"{hdr}No picker-visible model overrides are currently loaded."
        "\n        MUTATED TAIL."
    )

    def _resp(desc: str) -> dict[str, Any]:
        sub = {"tools": [{}, {}, {}, {"description": desc}]}
        tools: list[dict[str, Any]] = [{} for _ in range(7)] + [sub]
        return _req(_EP_CX_RESP, body_json={"tools": tools})

    assert not diff_mod.diff_request_streams(sp, [_resp(no_ov)], [_resp(avail_a)], [])
    assert not diff_mod.diff_request_streams(sp, [_resp(avail_a)], [_resp(no_ov)], [])
    assert diff_mod.diff_request_streams(sp, [_resp(avail_a)], [_resp(avail_b)], [])
    assert diff_mod.diff_request_streams(sp, [_resp(avail_a)], [_resp(bad_tail)], [])
    x, y = [avail_a.replace(line, line + "\r") for line in model_lines[:2]]
    assert diff_mod.diff_request_streams(sp, [_resp(x)], [_resp(y)], [])


def test_json_prompts_are_literal_and_turn_metadata_is_structured() -> None:
    a, b = '{"a":1,"b":2}', '{"b":2,"a":1}'
    text = "x" * 300
    encoded = base64.encodebytes(json.dumps({"value": text}).encode()).decode()
    for left, right in (
        (a, b),
        ('{"a": 1}', '{ "a":1}'),
        ("eyJhIjoxfQ==", "eyJhIjogMX0="),
        (text + "\nend", text + "\r\nend"),
        (text + "\nend", text + "\nend\n"),
        (f'{{"value":"{text}\u2028end"}}', f'{{"value":"{text}\u2029end"}}'),
        (encoded, encoded.replace("\n", "\r\n")),
    ):
        requests = [
            _req(_EP_CX_RESP, body_json={"input": [{"content": text}]})
            for text in (left, right)
        ]
        findings = diff_mod.diff_request_streams(
            _spec("codex"), requests[:1], requests[1:], []
        )
        assert any(f.category == "body_diff" for f in findings)
    x, y = [
        _req(
            _EP_CX_RESP,
            headers=[["x-codex-turn-metadata", json.dumps({"session_id": v})]],
        )
        for v in ("x", "y")
    ]
    assert not diff_mod.diff_request_streams(_spec("codex"), [x], [y], [])


def test_conversation_id_mask_preserves_prompt_line_endings() -> None:
    def request(cid: str, sep: str) -> dict[str, Any]:
        text = f"Conversation ID: {cid}\n" + "x" * 300 + sep + "end"
        return _req(
            "POST daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent",
            body_json={"request": {"systemInstruction": {"parts": [{"text": text}]}}},
        )

    a = request("a", "\n")
    spec = _spec("agy")
    assert not diff_mod.diff_request_streams(spec, [a], [request("b", "\n")], [])
    diffs = diff_mod.diff_request_streams(spec, [a], [request("b", "\r\n")], [])
    assert any(f.category == "body_diff" for f in diffs)


def test_codex_repeated_pre_refresh_requests_preserve_token_order() -> None:
    short = "codex_cli_rs/0.177.4 (Ubuntu 24.4.0; x86_64) unknown"
    full = f"{short} (codex_cli_rs; 0.177.4)"
    for ep in (_EP_CX_ACCOUNTS, _EP_CX_MODELS):
        old, repeat, new = [
            _req(ep, headers=[["user-agent", ua], ["authorization", token]])
            for ua, token in ((full, "old"), (short, "old"), (full, "new"))
        ]
        base, extra = [old, new], [repeat, repeat, new]
        for x, y in ((base, extra), (extra, base)):
            assert not diff_mod.diff_request_streams(_spec("codex"), x, y, [])
        for bad in ([old, new, old], [old, old]):
            changes = diff_mod.diff_request_streams(_spec("codex"), bad, extra, [])
            assert any("header:authorization" in f.detail for f in changes)


def test_retry_with_identical_key_and_auth_aligns_by_payload() -> None:
    ep = "POST api.anthropic.com/v1/messages"
    sp = _spec("claude")

    def msg(prompt: str, req_id: str) -> dict[str, Any]:
        return _req(
            ep,
            headers=[
                ["authorization", "Bearer cl-1"],
                ["x-client-request-id", req_id],
            ],
            body_json={"messages": [{"role": "user", "content": prompt}]},
        )

    a1, a2, a3 = msg("first", "r1"), msg("first", "r2"), msg("first", "r3")
    b1, b2, b_bad = msg("second", "r4"), msg("second", "r5"), msg("wrong", "r6")
    for left, right in (
        ([a1, a2, b1], [a3, b2]),
        ([a3, b2], [a1, a2, b1]),
        ([a1, b1, b2], [a3, b1]),
        ([a1, a2, b1, b2], [a3, b1]),
    ):
        findings = diff_mod.diff_request_streams(sp, left, right, [])
        assert [f.category for f in findings] == ["request_count_diff"]

    real_bug = diff_mod.diff_request_streams(sp, [a1, a2, b1], [a3, b_bad], [])
    body_diffs = [f for f in real_bug if f.category == "body_diff"]
    assert len(body_diffs) == 1
    assert "'second' -> 'wrong'" in body_diffs[0].detail

    p1 = _req(_EP_AG_LCA, body_json={"metadata": {"tag": "a"}})
    p2 = _req(_EP_AG_LCA, body_json={"metadata": {"tag": "b"}})
    assert diff_mod.diff_request_streams(_spec("agy"), [p1, p1, p2], [p1, p2], []) == []

    def turn(n: int, **extra: Any) -> dict[str, Any]:
        return _req(_EP_CX_RESP, body_json={"input": list(range(n)), **extra})

    ta, tb, tc = turn(1, a=1, b=2, c=3), turn(2, a=1, b=2, c=3), turn(3, a=1, b=2, c=3)
    tb_bad = turn(2, a=9, b=8, c=7)
    turn_diffs = [
        f
        for f in diff_mod.diff_request_streams(
            _spec("codex"), [ta, tb_bad, tc, tc], [ta, tb, tc], []
        )
        if f.category == "body_diff"
    ]
    assert sorted(f.detail.split(":")[0] for f in turn_diffs) == ["$.a", "$.b", "$.c"]

    def cx_turn(text: str, tok: str) -> dict[str, Any]:
        return _req(
            _EP_CX_RESP,
            headers=[["authorization", f"Bearer {tok}"]],
            body_json={"input": text},
        )

    a_old, a_new = cx_turn("A", "old"), cx_turn("A", "new")
    b_old, b_new = cx_turn("B", "old"), cx_turn("B", "new")
    for left, right in (
        ([a_old, b_old, b_new], [a_old, b_new]),
        ([a_old, a_new, b_new], [a_old, b_new]),
        ([a_old, a_old, b_old, b_new], [a_old, a_new, b_new]),
        ([a_old, a_new, b_new], [a_old, a_old, b_old, b_new]),
    ):
        findings = diff_mod.diff_request_streams(_spec("codex"), left, right, [])
        assert all(f.category != "body_diff" for f in findings)
        assert any(
            f.category == "header_diff" and "header:authorization" in f.detail
            for f in findings
        )


def test_codex_sampling_request_id_and_agy_2747_volatile_rules() -> None:
    def cx_resp(rid: str, extra: str = "ok") -> dict[str, Any]:
        meta = json.dumps({"sampling_request_id": rid, "extra": extra})
        return _req(
            _EP_CX_RESP,
            body_json={"client_metadata": {"x-codex-turn-metadata": meta}},
        )

    assert not diff_mod.diff_request_streams(
        _spec("codex"), [cx_resp("id-1")], [cx_resp("id-2")], []
    )
    assert any(
        f.category == "body_diff"
        for f in diff_mod.diff_request_streams(
            _spec("codex"), [cx_resp("id-1", "a")], [cx_resp("id-2", "b")], []
        )
    )
    for loc in (
        "$.log_event[code11(step=14)].source_extension.f12.f1.f19.f19",
        "$.log_event[code5:auth_post_auth_init].source_extension.f6.kv.duration_ms",
        "$.log_event[code5:auth_post_auth_init].source_extension.f6.kv.mendel_poll_ms",
    ):
        assert masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc)
    for loc in (
        "$.log_event[code11(step=14)].source_extension.f12.f1.f19.f20",
        "$.log_event[code5:auth_post_auth_init].source_extension.f6.kv.status",
    ):
        assert not masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc)
