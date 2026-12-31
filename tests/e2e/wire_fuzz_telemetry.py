"""Structured body alignment for Agy Clearcut telemetry uploads."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from e2e.wire_fuzz_codec import agy_2747_event_key
from e2e.wire_fuzz_norm import diff_values


def _diff_grouped_events(
    ctx: tuple[str, str],
    events: tuple[list[Any], list[Any]],
    diffs: list[tuple[str, Any, Any]],
    item_diff: Any,
) -> None:
    prefix = "$.log_event"
    ev1, ev2 = events
    k1, k2 = [agy_2747_event_key(e) for e in ev1], [agy_2747_event_key(e) for e in ev2]
    c1, c2 = Counter(k1), Counter(k2)
    for ek in sorted(set(c1) | set(c2)):
        if c1[ek] != c2[ek]:
            diffs.append((f"{prefix}.<count:{ek}>", c1[ek], c2[ek]))
    if c1 == c2 and k1 != k2:
        diffs.append((f"{prefix}.<order>", f"same ({len(ev1)})", "order differs"))
    g1: dict[str, list[Any]] = defaultdict(list)
    g2: dict[str, list[Any]] = defaultdict(list)
    for ek, e in zip(k1, ev1, strict=True):
        g1[ek].append(e)
    for ek, e in zip(k2, ev2, strict=True):
        g2[ek].append(e)
    for ek in sorted(set(g1) & set(g2)):
        for idx, pair in enumerate(zip(g1[ek], g2[ek], strict=False)):
            item_diff(ctx, pair, f"{prefix}[{ek}#{idx}]", diffs)


def _align_retries(attempts: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    retries, final = attempts[:-1], attempts[-1]
    sample = dict(retries[-1] if retries else final)
    if type(sample.get("f24")) is int and sample["f24"] == 1:
        del sample["f24"]
    return [*retries, *([sample] * (size - len(attempts))), final]


def _without_2992_f16(ev: dict[str, Any]) -> dict[str, Any]:
    se = ev["source_extension"]
    f10 = {k: v for k, v in se["f10"].items() if k != "f16"}
    return {**ev, "source_extension": {**se, "f10": f10}}


def _get_2992_f16(ev: Any) -> list[Any] | None:
    if not isinstance(ev, dict):
        return None
    se = ev.get("source_extension")
    f10 = se.get("f10") if isinstance(se, dict) else None
    f16 = f10.get("f16") if isinstance(f10, dict) else None
    return f16 if isinstance(f16, list) else None


def _as_valid_2992_f16(f16: list[Any]) -> list[dict[str, Any]] | None:
    if f16 and all(isinstance(x, dict) and bool(x) for x in f16):
        return f16
    return None


def _diff_raw_list_full(
    ctx: tuple[str, str],
    lists: tuple[list[Any], list[Any]],
    path: str,
    diffs: list[tuple[str, Any, Any]],
) -> None:
    xs, ys = lists
    diffs.append((f"{path}.<len>", len(xs), len(ys)))
    for i in range(max(len(xs), len(ys))):
        if i < len(xs) and i < len(ys):
            diff_values(ctx, (xs[i], ys[i]), f"{path}[{i}]", diffs)
        elif i < len(xs):
            diffs.append((f"{path}[{i}]", xs[i], "<MISSING>"))
        else:
            diffs.append((f"{path}[{i}]", "<MISSING>", ys[i]))


def _diff_agy_2992_event(
    ctx: tuple[str, str],
    vals: tuple[Any, Any],
    path: str,
    diffs: list[tuple[str, Any, Any]],
) -> None:
    a, b = vals
    raw_a, raw_b = _get_2992_f16(a), _get_2992_f16(b)
    if raw_a is None or raw_b is None or len(raw_a) == len(raw_b):
        diff_values(ctx, vals, path, diffs)
        return
    diff_values(ctx, (_without_2992_f16(a), _without_2992_f16(b)), path, diffs)
    f16_path = f"{path}.source_extension.f10.f16"
    f16_a, f16_b = _as_valid_2992_f16(raw_a), _as_valid_2992_f16(raw_b)
    if f16_a is None or f16_b is None:
        _diff_raw_list_full(ctx, (raw_a, raw_b), f16_path, diffs)
        return
    diffs.append((f"{f16_path}.<len>", len(f16_a), len(f16_b)))
    size = max(len(f16_a), len(f16_b))
    diff_values(
        ctx, (_align_retries(f16_a, size), _align_retries(f16_b, size)), f16_path, diffs
    )


def _diff_agy_clearcut(
    prov: str, ep: str, b1: dict[str, Any], b2: dict[str, Any]
) -> list[tuple[str, Any, Any]]:
    diffs: list[tuple[str, Any, Any]] = []
    for k in ("log_source", "client_info", "request_time_ms", "other"):
        if k in b1 or k in b2:
            diff_values((prov, ep), (b1.get(k), b2.get(k)), f"$.{k}", diffs)
    ev1, ev2 = b1.get("log_event", []), b2.get("log_event", [])
    if "[log_source=327]" in ep:
        if len(ev1) != len(ev2):
            diffs.append(("$.log_event.<len>", len(ev1), len(ev2)))
        for idx, (x, y) in enumerate(zip(ev1, ev2, strict=False)):
            diff_values((prov, ep), (x, y), f"$.log_event[{idx}]", diffs)
    else:
        item_diff = _diff_agy_2992_event if "[log_source=2992]" in ep else diff_values
        _diff_grouped_events((prov, ep), (ev1, ev2), diffs, item_diff)
    return diffs


def diff_body_aligned(
    prov: str, ep: str, b1: Any, b2: Any
) -> list[tuple[str, Any, Any]]:
    """Compare parsed request bodies, aligning events in Agy Clearcut uploads."""
    if (
        prov == "agy"
        and "play.googleapis.com/log" in ep
        and isinstance(b1, dict)
        and isinstance(b2, dict)
    ):
        return _diff_agy_clearcut(prov, ep, b1, b2)
    diffs: list[tuple[str, Any, Any]] = []
    diff_values((prov, ep), (b1, b2), "$", diffs)
    return diffs
