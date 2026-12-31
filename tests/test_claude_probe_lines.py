"""What a Claude hello probe says about its account."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers._claude_stream import ClaudeStream, parse_probe_lines

AT = 1750000000.0
RESET = 1750018000.0
SUCCESS = {"type": "result", "subtype": "success", "is_error": False}
WINDOWS = QuotaWindows(WindowUsage(0.25, RESET), WindowUsage(1.0, RESET + 1))


def _limits(status: str = "allowed", **info: Any) -> dict[str, Any]:
    windows = {
        "five_hour": {"utilization": 0.25, "resetsAt": RESET},
        "seven_day": {"utilization": 1.5, "resetsAt": RESET + 1},
    }
    info = {"status": status, "unifiedWindows": windows} | info
    return {"type": "rate_limit_event", "rate_limit_info": info}


def _error(name: str) -> dict[str, Any]:
    return {"type": "assistant", "error": name}


def _snapshot(health: Any, *args: Any, **kwargs: Any) -> UsageSnapshot:
    return UsageSnapshot("cl", "claude", health, AT, *args, **kwargs)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        ([_limits(), SUCCESS], ("ok", _snapshot("healthy", WINDOWS), None)),
        (
            [
                _limits(
                    unifiedWindows={
                        "five_hour": {"utilization": 0.5, "resetsAt": 5},
                        "seven_day": {"utilization": 0, "resetsAt": RESET},
                    }
                ),
                SUCCESS,
            ],
            (
                "ok",
                _snapshot("healthy", QuotaWindows(None, WindowUsage(0.0, RESET))),
                None,
            ),
        ),
        (
            [_limits("rejected", resetsAt=RESET, rateLimitType="five_hour")],
            (
                "limited",
                _snapshot(
                    "rate_limited",
                    WINDOWS,
                    limited_until=RESET,
                    error_detail="five_hour",
                ),
                "five_hour",
            ),
        ),
        (
            [_error("rate_limit")],
            ("limited", _snapshot("rate_limited"), None),
        ),
        (
            [_limits(), _error("authentication_failed")],
            (
                "login",
                _snapshot("needs_login", error_detail="error authentication_failed"),
                "error authentication_failed",
            ),
        ),
        (
            [_limits(), _error("billing_error")],
            (
                "disabled",
                _snapshot(
                    "error",
                    error_detail="error billing_error",
                    persistent_error=True,
                ),
                "error billing_error",
            ),
        ),
        ([SUCCESS], ("failed", None, "no usable windows")),
        ([_limits(), _error("overloaded")], ("failed", None, "error overloaded")),
        (
            [_limits(unifiedWindows={"five_hour": {"utilization": 0.5}}), SUCCESS],
            ("failed", None, "no usable windows"),
        ),
    ],
)
def test_probe_answer(
    lines: list[dict[str, Any]],
    expected: tuple[str, UsageSnapshot | None, str | None],
) -> None:
    stream = SimpleNamespace(lines=lines, replies={"init": {"subtype": "success"}})
    assert parse_probe_lines("cl", AT, cast(ClaudeStream, stream)) == expected


def test_probe_that_did_not_start() -> None:
    silent = cast(ClaudeStream, SimpleNamespace(lines=[], replies={}))
    for stream in (None, silent):
        assert parse_probe_lines("cl", AT, stream) == ("failed", None, "did not start")
