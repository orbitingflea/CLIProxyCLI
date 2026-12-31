"""Agy Clearcut path-pinned A-vs-A volatile tables for Layer 2 comparison."""

from __future__ import annotations

import re

AGY_2992_VOLATILE = frozenset(
    {
        "$.request_time_ms",
        "$.log_event[code?].event_time_ms",
        "$.log_event[code?].source_extension.f10.f10",
        "$.log_event[code?].source_extension.f10.f13",
        "$.log_event[code?].source_extension.f10.f14",
        "$.log_event[code?].source_extension.f10.f15",
    }
)
AGY_2992_F16_RE = re.compile(
    r"^\$\.log_event\[code\?\]\.source_extension\.f10\.f16\[\d+\]"
    r"\.(f10|f11|f17|f18|f19|f20|f21)$"
)
AGY_327_VOLATILE = frozenset(
    {
        "$.log_event.<len>",
        "$.log_event[*].event_code",
        "$.log_event[*].event_time_ms",
        "$.log_event[*].source_extension.f18.f2.f3",
        "$.log_event[*].source_extension.f3.f1.f1",
        "$.log_event[*].source_extension.f3.f1.f3",
        "$.log_event[*].source_extension.f3.f8.f1[span]",
        "$.request_time_ms",
    }
)


def _ag_kv(ev: str, *keys: str) -> list[str]:
    return [f"$.log_event[code5:{ev}].source_extension.f6.kv.{k}" for k in keys]


AGY_2747_EXACT = frozenset(
    [
        "$.request_time_ms",
        "$.log_event.<order>",
        "$.log_event.<count:code14>",
        "$.log_event.<count:code5:error>",
        "$.log_event.<count:code5:summary_store_reconcile(startup)>",
        "$.log_event[code5:LS_BINARY_STARTUP].source_extension.f6._kv_order.<len>",
        "$.log_event[code5:summary_store_json_vs_sqlite].source_extension.f6"
        "._kv_order.<len>",
        "$.log_event[code1].source_extension.f2.f2",
        "$.log_event[code1].source_extension.f2.f3",
        "$.log_event[code1].source_extension.f2.f4",
        "$.log_event[code1].source_extension.f2.f10.f9",
        "$.log_event[code10].source_extension.f11.f1",
        "$.log_event[code10].source_extension.f11.f2",
        "$.log_event[code10].source_extension.f11.f6.f2.f1",
        "$.log_event[code10].source_extension.f11.f6.f2.f2",
        "$.log_event[code10].source_extension.f11.f6.f3",
        "$.log_event[code10].source_extension.f11.f6.f6",
        "$.log_event[code12].source_extension.f13.f1.f1.f1",
        "$.log_event[code12].source_extension.f13.f1.f1.f2",
        "$.log_event[code12].source_extension.f13.f1.f2",
        *_ag_kv("CASCADE_MESSAGE_SENT", "conversationId"),
        *_ag_kv("SEND_USER_CASCADE_MESSAGE_LATENCY", "cascade_id", "trajectory_id"),
        *_ag_kv("acp_session_started", "cascade_id"),
        *_ag_kv("conversation_title_generation", "conversation_id"),
        *_ag_kv(
            "summaries_reconciled",
            "checked",
            "dropped",
            "duration_ms",
            "trajectories_in_cascade_map",
            "trajectories_in_cascade_map_start",
        ),
        *_ag_kv(
            "summary_store_json_vs_sqlite",
            "count_delta",
            "db_size_bytes",
            "field_mismatch_count",
            "json_count",
            "mismatch_fields",
            "missing_in_store",
            "missing_settled",
            "raw_summary_bytes",
            "raw_summary_drift",
        ),
        *_ag_kv("summary_store_perf(flush)", "count"),
        *_ag_kv("time_to_first_token", "duration_ms"),
    ]
)

AGY_2747_REGEXES = (
    re.compile(r"^\$\.log_event\[[^\]]+\]\.event_time_ms$"),
    re.compile(r"^\$\.log_event\[[^\]]+\]\.source_extension\.f6\._kv_order\[\*\]$"),
    re.compile(
        r"^\$\.log_event\[code5:SEND_USER_CASCADE_MESSAGE_LATENCY\]"
        r"\.source_extension\.f6\.kv\.\w+_latency_ms$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:(hub_store_load_succeeded|"
        r"hub_store_load_file_missing\([^\)]*\)|"
        r"summary_store_reconcile\([^\)]*\))\]"
        r"\.source_extension\.f6\."
        r"(kv\.client_event_time_ms|_kv_order\.<len>)$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:LS_BINARY_STARTUP\]\.source_extension\.f6\.kv"
        r"\.(durationMs|region\w+Ms)$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:(startup_completed|auth_post_auth_init)\]"
        r"\.source_extension\.f6\.kv\.\w+_ms$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:summary_store_perf\([^\)]*\)\]"
        r"\.source_extension\.f6\.kv\.(max_micros|sum_micros)$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:summary_store_reconcile\([^\)]*\)\]"
        r"\.source_extension\.f6\.kv\.duration_ms$"
    ),
    re.compile(
        r"^\$\.log_event\[code14\]\.source_extension\.f15\.f1\."
        r"(f2|f3\[line:\d+\]|f3\[span\])$"
    ),
    re.compile(
        r"^\$\.log_event\[code5:error\]\.source_extension\.f6\.kv\."
        r"(message|stack_trace|error_message)"
    ),
    re.compile(
        r"^\$\.log_event\[code11\(step=\d+\)\]\.source_extension\.f12\."
        r"(f1\.f19\.f19|f1\.f114\.f4\.(f1|f2|f6\.f[12])|"
        r"f1\.f5\.(f1\.f[12]|f6\.f[12]|f7\.f[12]|f8\.f[12]|f9\.f8\.f2|f12|"
        r"f20(\.f[14])?|f26\.f1(\[\d+\])?\.f2\.f[12]|f32\.f[12]|f35)|"
        r"f2\.f1|f3|f4|f8)$"
    ),
    re.compile(
        r"^\$\.log_event\[code2(?:\([^\)]*\))?\]\.source_extension\.f3\."
        r"(f1|f2|f6|f11|f3\.(f4|f1\.(f10(\.<len>|\[\d+\](\.f[12])?)|"
        r"f11\.f2|f12\.f2|f17\.f2\.f8\.f2|"
        r"f2(\.<len>|\[\d+\]\.(f2|f4|f18|f21))|f4\.f8\.f2)))$"
    ),
)
