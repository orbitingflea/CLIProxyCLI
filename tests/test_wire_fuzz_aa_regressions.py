"""Regression tests for Codex revoked_401 UA pairing and Agy Clearcut splits."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

from _wire_fuzz_fakes import make_req as _req
from _wire_fuzz_fakes import make_spec as _spec
from e2e import wire_fuzz_codec as codec_mod
from e2e import wire_fuzz_diff as diff_mod
from e2e import wire_fuzz_masks as masks_mod
from e2e import wire_fuzz_pb as pb_mod
from e2e.wire_fuzz_spec import WireFuzzSpec

_EP_CX_ACCOUNTS = "GET chatgpt.com/backend-api/wham/accounts/check"
_EP_CX_MODELS = "GET chatgpt.com/backend-api/codex/models"
_EP_CX_RESP = "POST chatgpt.com/backend-api/codex/responses"
_EP_AG_2747 = "POST play.googleapis.com/log[log_source=2747]"
_EP_AG_2992 = "POST play.googleapis.com/log[log_source=2992]"
_ATT_MID: dict[int, int] = {
    10: 1000,
    11: 23,
    12: 200,
    17: 23,
    18: 23,
    19: 1050,
    20: 23462,
    21: 23462,
    22: 202,
}
_ATT_END: dict[int, int] = {
    10: 2000,
    11: 1,
    12: 200,
    17: 1,
    18: 1,
    19: 2010,
    20: 269,
    21: 269,
    22: 202,
    24: 1,
}
_ATT_ONE: dict[int, int] = {
    10: 3000,
    11: 24,
    12: 200,
    17: 24,
    18: 24,
    19: 3020,
    20: 23731,
    21: 23731,
    22: 202,
    24: 1,
}


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_msg(fnum: int, payload: bytes) -> bytes:
    return _pb_varint((fnum << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_int(fnum: int, val: int) -> bytes:
    return _pb_varint(fnum << 3) + _pb_varint(val)


def _clearcut_req(raw: bytes, *, gzipped: bool = False) -> dict[str, Any]:
    hdrs: list[list[str]] = [
        ["Host", "play.googleapis.com"],
        ["User-Agent", "agy"],
        ["Content-Length", str(len(raw))],
        ["Authorization", "Bearer ag-1"],
    ]
    if gzipped:
        hdrs.append(["Content-Encoding", "gzip"])
    hdrs.extend(
        [["Content-Type", "application/x-protobuf"], ["Accept-Encoding", "gzip"]]
    )
    return {
        "method": "POST",
        "host": "play.googleapis.com",
        "path": "/log",
        "query": "",
        "headers_list": hdrs,
        "headers": {k.lower(): v for k, v in hdrs},
        "body_json": None,
        "body_b64": base64.b64encode(raw).decode("ascii"),
        "body_decoded_len": len(raw),
        "content_encoding": "gzip" if gzipped else "",
        "source": "daemon",
    }


def _build_2992_pb(
    attempts: list[Mapping[int, int | bytes] | int], *, source_after_event: bool = False
) -> bytes:
    total = sum(int(a.get(11, 0)) for a in attempts if not isinstance(a, int))
    f10_parts = [
        _pb_int(10, 7718909325058764303),
        _pb_int(11, 0),
        _pb_int(12, 2747),
        _pb_int(13, 1797193450000),
        _pb_int(14, 1797193456001),
        _pb_int(15, total),
    ]
    for att in attempts:
        if isinstance(att, int):
            f10_parts.append(_pb_int(16, att))
            continue
        att_bytes = b"".join(
            _pb_int(k, v) if isinstance(v, int) else _pb_msg(k, v)
            for k, v in sorted(att.items())
        )
        f10_parts.append(_pb_msg(16, att_bytes))
    f10_parts.append(_pb_int(17, 1))
    se = _pb_msg(10, b"".join(f10_parts))
    ev = _pb_int(1, 1797193456001) + _pb_msg(6, se)
    source, event = _pb_int(2, 2992), _pb_msg(3, ev)
    body = event + source if source_after_event else source + event
    return _pb_msg(1, _pb_int(1, 16)) + body + _pb_int(4, 1797193456001)


def test_codex_revoked_401_ua_originator_pairing_preserves_auth_checks() -> None:
    sp = _spec("codex", driver="app_server")
    short_ua = "codex_cli_rs/0.177.4 (Ubuntu 24.4.0; x86_64) unknown"
    full_ua = f"{short_ua} (codex_cli_rs; 0.177.4)"
    bogus_ua = f"{short_ua} (other_cli; 0.177.4)"

    for ep in (_EP_CX_ACCOUNTS, _EP_CX_MODELS):

        def _make(ua: str, tok: str, endpoint: str = ep) -> dict[str, Any]:
            return _req(
                endpoint,
                headers=[
                    ["host", "chatgpt.com"],
                    ["authorization", f"Bearer {tok}"],
                    ["user-agent", ua],
                ],
            )

        for opts in (diff_mod.DiffOpts(), diff_mod.DiffOpts(stream_prefix="daemon:")):
            r1 = [_make(full_ua, "jwt-old"), _make(full_ua, "jwt-ref")]
            r2 = [_make(short_ua, "jwt-old"), _make(full_ua, "jwt-ref")]
            assert diff_mod.diff_request_streams(sp, r1, r2, [], opts) == []
            assert diff_mod.diff_request_streams(sp, r2, r1, [], opts) == []

            bad_auth = [_make(short_ua, "jwt-old"), _make(full_ua, "jwt-wrong")]
            auth_diffs = diff_mod.diff_request_streams(sp, r1, bad_auth, [], opts)
            assert any(
                f.category == "header_diff" and "header:authorization" in f.detail
                for f in auth_diffs
            )

            swapped = [_make(short_ua, "jwt-ref"), _make(full_ua, "jwt-old")]
            swap_diffs = diff_mod.diff_request_streams(sp, r1, swapped, [], opts)
            assert any(
                f.category == "header_diff" and "header:authorization" in f.detail
                for f in swap_diffs
            )

            bad_ua = [_make(bogus_ua, "jwt-old"), _make(full_ua, "jwt-ref")]
            ua_diffs = diff_mod.diff_request_streams(sp, r1, bad_ua, [], opts)
            assert any(
                f.category == "header_diff" and "header:user-agent" in f.detail
                for f in ua_diffs
            )

            wrong_bin = "codex_exec/0.177.4 (Ubuntu 24.4.0; x86_64) unknown"
            bin_diffs = diff_mod.diff_request_streams(
                sp, [_make(full_ua, "jwt-old")], [_make(wrong_bin, "jwt-old")], [], opts
            )
            assert any(
                f.category == "header_diff" and "header:user-agent" in f.detail
                for f in bin_diffs
            )

    resp_diffs = diff_mod.diff_request_streams(
        sp,
        [_req(_EP_CX_RESP, headers=[["host", "chatgpt.com"], ["user-agent", full_ua]])],
        [
            _req(
                _EP_CX_RESP,
                headers=[["host", "chatgpt.com"], ["user-agent", short_ua]],
            )
        ],
        [],
    )
    assert any(
        f.category == "header_diff" and "header:user-agent" in f.detail
        for f in resp_diffs
    )


def test_agy_clearcut_2747_split_batch_gzip_toggle() -> None:
    sp = _spec("agy", mode="host", driver="oneshot")
    ev1 = _pb_int(1, 1000) + _pb_int(11, 1) + _pb_msg(6, _pb_msg(2, _pb_int(2, 1)))
    ev2 = _pb_int(1, 2000) + _pb_int(11, 1) + _pb_msg(6, _pb_msg(2, _pb_int(2, 2)))
    pb_a0 = (
        _pb_msg(1, _pb_int(1, 16))
        + _pb_int(2, 2747)
        + _pb_msg(3, ev1)
        + _pb_int(4, 1001)
    )
    pb_a1 = _pb_2747([ev2])
    pb_b0 = _pb_2747([ev1, ev2])
    req_split = [
        _clearcut_req(pb_a0, gzipped=True),
        _clearcut_req(pb_a1, gzipped=False),
    ]
    req_single = [_clearcut_req(pb_b0, gzipped=True)]
    assert diff_mod.diff_request_streams(sp, req_split, req_single, []) == []
    assert diff_mod.diff_request_streams(sp, req_single, req_split, []) == []
    bad_auth = _clearcut_req(pb_a1)
    bad_auth["headers_list"] = [
        [k, "Bearer ag-BAD" if k == "Authorization" else v]
        for k, v in bad_auth["headers_list"]
    ]
    for later, category in (
        (bad_auth, "header_diff"),
        ({**req_split[1], "query": "extra=1"}, "query_diff"),
    ):
        findings = diff_mod.diff_request_streams(
            sp, [req_split[0], later], req_single, []
        )
        assert {f.category for f in findings} == {category}
    assert not masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_2747, "content_encoding", vals=("br", "")
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_2747, "header:content-encoding", vals=(["br"], "<MISSING>")
    )


def _ev_2747_code5(name: str, kv: dict[str, str], ts: int = 1000) -> bytes:
    ents = [
        _pb_msg(2, _pb_msg(1, k.encode()) + _pb_msg(2, v.encode()))
        for k, v in kv.items()
    ]
    return (
        _pb_int(1, ts)
        + _pb_int(11, 5)
        + _pb_msg(6, _pb_msg(6, _pb_msg(1, name.encode()) + b"".join(ents)))
    )


def _pb_2747(events: list[bytes]) -> bytes:
    return b"".join(
        [
            _pb_msg(1, _pb_int(1, 16)),
            _pb_int(2, 2747),
            *(_pb_msg(3, ev) for ev in events),
            _pb_int(4, 2001),
        ]
    )


def test_clearcut_2747_preserves_unknown_fields_with_late_source() -> None:
    def request(event: int = 1, outer: int = 2, inner: int = 3) -> dict[str, Any]:
        entry = _pb_msg(1, b"key") + _pb_msg(2, b"value") + _pb_int(9, inner)
        f6 = _pb_msg(1, b"demo") + _pb_msg(2, entry) + _pb_int(8, outer)
        flags = b"".join(_pb_msg(1, _pb_msg(1, name)) for name in (b"z", b"a"))
        ext = _pb_msg(6, f6) + _pb_msg(43, flags)
        ev = _pb_int(11, 5) + _pb_int(14, event) + _pb_int(14, 4) + _pb_msg(6, ext)
        return _clearcut_req(_pb_msg(3, ev) + _pb_int(2, 2747))

    base = request()
    ev = codec_mod.parse_req_body(base, [])["log_event"][0]
    ext = ev["source_extension"]
    assert ext["f6"]["kv"] == {"key": "value"}
    assert ext["f43"]["f1"] == [{"f1": "a"}, {"f1": "z"}]
    assert ev["f14"] == [1, 4]
    for changed in (request(event=9), request(outer=9), request(inner=9)):
        findings = diff_mod.diff_request_streams(_spec("agy"), [base], [changed], [])
        assert any(f.category == "body_diff" for f in findings)


def test_clearcut_2747_extra_fields_follow_keys() -> None:
    def request(*entries: bytes) -> dict[str, Any]:
        f6 = _pb_msg(1, b"demo") + b"".join(_pb_msg(2, e) for e in entries)
        return _clearcut_req(_pb_2747([_pb_int(11, 5) + _pb_msg(6, _pb_msg(6, f6))]))

    key = _pb_msg(1, b"key")
    value = _pb_msg(2, b"value")
    first = key + _pb_int(9, 1)
    second = key + _pb_int(9, 2)
    other = _pb_msg(1, b"other") + value
    base = request(first + value, second, other)
    reordered = request(other, first + value, second)
    moved = request(first, second + value, other)
    assert diff_mod.diff_request_streams(_spec("agy"), [base], [reordered], []) == []
    findings = diff_mod.diff_request_streams(_spec("agy"), [base], [moved], [])
    assert any(f.category == "body_diff" for f in findings)


def test_clearcut_2747_integer_copy_of_volatile_metric() -> None:
    def request(text: str, fields: bytes, key: str = "duration_ms") -> dict[str, Any]:
        entry = _pb_msg(1, key.encode()) + _pb_msg(2, text.encode()) + fields
        f6 = _pb_msg(1, b"startup_completed") + _pb_msg(2, entry)
        return _clearcut_req(_pb_2747([_pb_int(11, 5) + _pb_msg(6, _pb_msg(6, f6))]))

    spec = _spec("agy")
    first = request("12", _pb_int(3, 12))
    second = request("34", _pb_int(3, 34))
    assert diff_mod.diff_request_streams(spec, [first], [second], []) == []
    for changed in (
        request("12", _pb_int(3, 34)),
        request("34", _pb_int(3, 12)),
        request("34", b""),
        request("34", _pb_msg(3, b"34")),
        request("34", _pb_int(3, 34) + _pb_int(3, 34)),
        request("34", _pb_int(3, 34) + _pb_int(9, 1)),
    ):
        findings = diff_mod.diff_request_streams(spec, [first], [changed], [])
        assert any(f.category == "body_diff" for f in findings)

    a = request("12", _pb_int(3, 12), "project_id")
    b = request("34", _pb_int(3, 34), "project_id")
    findings = diff_mod.diff_request_streams(spec, [a], [b], [])
    assert any(f.category == "body_diff" for f in findings)


def _assert_body_diff(
    sp: WireFuzzSpec, left: dict[str, Any], right: dict[str, Any], path: str
) -> None:
    assert any(
        f.category == "body_diff" and path in f.detail
        for f in diff_mod.diff_request_streams(sp, [left], [right], [])
    )


def test_agy_clearcut_2747_ttft_count_mask() -> None:
    sp = _spec("agy", mode="sandbox", driver="oneshot")
    base = _ev_2747_code5("CASCADE_MESSAGE_SENT", {"surface": "cli"})
    t1 = _ev_2747_code5("time_to_first_token", {"duration_ms": "42", "model": "m1"})
    t2 = _ev_2747_code5("time_to_first_token", {"duration_ms": "99", "model": "m1"})
    t_bad = _ev_2747_code5("time_to_first_token", {"duration_ms": "42", "model": "m2"})
    r0 = _clearcut_req(_pb_2747([base]))
    r1 = _clearcut_req(_pb_2747([base, t1]))
    r1b = _clearcut_req(_pb_2747([base, t2]))
    r1_bad = _clearcut_req(_pb_2747([base, t_bad]))
    r2 = _clearcut_req(_pb_2747([base, t1, t2]))
    r_nobase = _clearcut_req(_pb_2747([t1]))
    loc = "$.log_event.<count:code5:time_to_first_token>"

    for opts in (diff_mod.DiffOpts(), diff_mod.DiffOpts(is_aa=True)):
        assert diff_mod.diff_request_streams(sp, [r1], [r0], [], opts) == []
        assert diff_mod.diff_request_streams(sp, [r0], [r1], [], opts) == []
        assert diff_mod.diff_request_streams(sp, [r1], [r1b], [], opts) == []

    for left, right, frag in (
        (r0, r2, loc),
        (r1, r2, loc),
        (r2, r1, loc),
        (r1, r1_bad, ".kv.model"),
        (r1, r_nobase, "$.log_event.<count:code5:CASCADE_MESSAGE_SENT>"),
    ):
        _assert_body_diff(sp, left, right, frag)

    assert masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc, vals=(1, 0))
    assert masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc, vals=(0, 1))
    bad = (
        None,
        (0, 0),
        (1, 1),
        (0, 2),
        (1, 2),
        (2, 3),
        (-1, 0),
        (1, "<MISSING>"),
        ("<MISSING>", 0),
        (True, False),
        (False, True),
        (True, 0),
        (False, 1),
        ("1", "0"),
        (1.0, 0.0),
    )
    for vals in bad:
        assert not masks_mod.is_aa_volatile_field("agy", _EP_AG_2747, loc, vals=vals)
    assert not masks_mod.is_aa_volatile_field("agy", _EP_AG_2992, loc, vals=(1, 0))
    assert not masks_mod.is_aa_volatile_field("claude", _EP_AG_2747, loc, vals=(1, 0))


def test_agy_clearcut_2992_multi_upload_f16_list() -> None:
    sp = _spec("agy", mode="host", driver="oneshot")
    pb_two = _build_2992_pb([_ATT_MID, _ATT_END])
    pb_one = _build_2992_pb([_ATT_ONE])
    pb_one_rev = _build_2992_pb([_ATT_ONE], source_after_event=True)
    pb_err = _build_2992_pb([{**_ATT_ONE, 12: 500}])
    pb_bad_f24 = _build_2992_pb([{**_ATT_ONE, 24: 2}])
    pb_bad_end = _build_2992_pb([_ATT_MID, {**_ATT_END, 12: 500}])
    pb_end_no_f24 = _build_2992_pb(
        [_ATT_MID, {k: v for k, v in _ATT_END.items() if k != 24}]
    )
    pb_bad_mid_f24 = _build_2992_pb([{**_ATT_MID, 24: 1}, _ATT_END])
    pb_empty = _build_2992_pb([])

    dec_one = pb_mod.decode_clearcut_log(pb_one)
    assert isinstance(dec_one["log_event"][0]["source_extension"]["f10"]["f16"], list)
    dec_rev = pb_mod.decode_clearcut_log(pb_one_rev)
    assert isinstance(dec_rev["log_event"][0]["source_extension"]["f10"]["f16"], list)

    r_two = _clearcut_req(pb_two)
    r_one = _clearcut_req(pb_one)
    r_one_rev = _clearcut_req(pb_one_rev)
    r_err = _clearcut_req(pb_err)
    r_bad_f24 = _clearcut_req(pb_bad_f24)
    r_bad_end = _clearcut_req(pb_bad_end)
    r_end_no_f24 = _clearcut_req(pb_end_no_f24)
    r_bad_mid_f24 = _clearcut_req(pb_bad_mid_f24)
    r_empty = _clearcut_req(pb_empty)
    assert diff_mod.diff_request_streams(sp, [r_two], [r_one], []) == []
    assert diff_mod.diff_request_streams(sp, [r_one], [r_two], []) == []
    assert diff_mod.diff_request_streams(sp, [r_two], [r_one_rev], []) == []
    for left, right, frag in (
        (r_two, r_err, ".f16[0].f12"),
        (r_bad_end, r_one, ".f16[1].f12"),
        (r_end_no_f24, r_one, ".f16[1].f24"),
        (r_bad_mid_f24, r_two, ".f16[0].f24"),
        (r_bad_mid_f24, r_one, ".f16[0].f24"),
        (r_two, r_bad_f24, ".f16[1].f24"),
        (r_empty, r_one, ".f16"),
    ):
        _assert_body_diff(sp, left, right, frag)
    assert not masks_mod.is_aa_volatile_field(
        "agy",
        _EP_AG_2992,
        "$.log_event[code?].source_extension.f10.f16.<len>",
        vals=(0, 1),
    )


def test_agy_2992_f16_empty_and_malformed_extra_attempts_flagged() -> None:
    sp = _spec("agy", mode="host", driver="oneshot")
    one = _build_2992_pb([_ATT_ONE])
    r_one = _clearcut_req(one)
    r_empty_extra = _clearcut_req(_build_2992_pb([_ATT_ONE, {}]))
    r_varint_extra = _clearcut_req(_build_2992_pb([_ATT_ONE, 7]))
    r_two_empty = _clearcut_req(_build_2992_pb([{}, {}]))
    r_three_empty = _clearcut_req(_build_2992_pb([{}, {}, {}]))
    r_two = _clearcut_req(_build_2992_pb([_ATT_MID, _ATT_END]))
    r_three = _clearcut_req(_build_2992_pb([_ATT_MID, _ATT_MID, _ATT_END]))

    assert diff_mod.diff_request_streams(sp, [r_two], [r_three], []) == []
    for left, right, frag in (
        (r_one, r_empty_extra, ".f16[1]"),
        (r_empty_extra, r_one, ".f16[1]"),
        (r_one, r_varint_extra, ".f16[1]"),
        (r_two_empty, r_three_empty, ".f16[2]"),
    ):
        _assert_body_diff(sp, left, right, frag)

    def _dict_2992_req(f16_list: list[Any]) -> dict[str, Any]:
        req = _clearcut_req(one)
        dec = pb_mod.decode_clearcut_log(one)
        dec["log_event"][0]["source_extension"]["f10"]["f16"] = f16_list
        req["body_json"] = dec
        return req

    r_dict_one = _dict_2992_req([{"f12": 200, "f22": 202, "f24": 1}])
    r_dict_empty_extra = _dict_2992_req([{"f12": 200, "f22": 202, "f24": 1}, {}])
    r_only_empty_1 = _dict_2992_req([{}])
    r_only_empty_2 = _dict_2992_req([{}, {}])
    _assert_body_diff(sp, r_dict_one, r_dict_empty_extra, ".f16[1]")
    _assert_body_diff(sp, r_only_empty_1, r_only_empty_2, ".f16[1]")


def test_agy_2992_f16_mask_rejects_missing_fields_and_type_changes() -> None:
    sp = _spec("agy", mode="host", driver="oneshot")
    no_f20 = {k: v for k, v in _ATT_MID.items() if k != 20}
    str_f20 = {**_ATT_MID, 20: b"23462"}
    r_one = _clearcut_req(_build_2992_pb([_ATT_ONE]))
    r_two = _clearcut_req(_build_2992_pb([_ATT_MID, _ATT_END]))
    for attempt in (no_f20, str_f20):
        malformed = _clearcut_req(_build_2992_pb([attempt, _ATT_END]))
        for baseline in (r_one, r_two):
            findings = diff_mod.diff_request_streams(sp, [malformed], [baseline], [])
            assert any(
                f.category == "body_diff" and ".f16[0].f20" in f.detail
                for f in findings
            )

    f20_loc = "$.log_event[code?].source_extension.f10.f16[0].f20"
    assert masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_2992, f20_loc, vals=(23462, 23731)
    )
    for bad_vals in (
        None,
        (23462, "<MISSING>"),
        ("<MISSING>", 23731),
        ("<int>23462", "<str>23462"),
        ("23462", "23731"),
        (True, False),
    ):
        assert not masks_mod.is_aa_volatile_field(
            "agy", _EP_AG_2992, f20_loc, vals=bad_vals
        )


def test_clearcut_repeated_log_source_uses_last_one_wins() -> None:
    sp = _spec("agy", mode="host", driver="oneshot")
    att_pb = _pb_msg(16, _pb_int(12, 200) + _pb_int(24, 1))
    ev = _pb_int(1, 1797193456001) + _pb_msg(6, _pb_msg(10, _pb_int(10, 1) + att_pb))
    pb_to_2992 = (
        _pb_msg(1, _pb_int(1, 16))
        + _pb_int(2, 2747)
        + _pb_msg(3, ev)
        + _pb_int(2, 2992)
        + _pb_int(4, 1797193456001)
    )
    pb_to_2747 = (
        _pb_msg(1, _pb_int(1, 16))
        + _pb_int(2, 2992)
        + _pb_msg(3, ev)
        + _pb_int(2, 2747)
        + _pb_int(4, 1797193456001)
    )
    dec_2992 = pb_mod.decode_clearcut_log(pb_to_2992)
    assert dec_2992["log_source"] == 2992
    assert isinstance(dec_2992["log_event"][0]["source_extension"]["f10"]["f16"], list)
    assert codec_mod.endpoint_key(_clearcut_req(pb_to_2992)) == _EP_AG_2992

    dec_2747 = pb_mod.decode_clearcut_log(pb_to_2747)
    assert dec_2747["log_source"] == 2747
    assert isinstance(dec_2747["log_event"][0]["source_extension"]["f10"]["f16"], dict)
    assert codec_mod.endpoint_key(_clearcut_req(pb_to_2747)) == _EP_AG_2747

    r_2992 = _clearcut_req(pb_to_2992)
    r_2747 = _clearcut_req(pb_to_2747)
    findings = diff_mod.diff_request_streams(sp, [r_2992], [r_2747], [])
    assert any(f.category == "request_count_diff" for f in findings)
