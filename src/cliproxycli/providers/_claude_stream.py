"""Claude Code stream-JSON subprocess client and probe/error frame parser."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from cliproxycli._validate import finite
from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import (
    DISABLED,
    FAILED,
    LIMITED,
    LOGIN,
    OK,
    JsonLineProcess,
    Outcome,
    rpc_refresh_needs_login,
)
from cliproxycli.providers.normalize import quota_window

ACCOUNT_ERRORS = frozenset(
    {
        "oauth_org_not_allowed",
        "account_on_hold",
        "verification_required",
        "billing_error",
    }
)
_RESETS_MIN = 1577836800.0
_RESETS_MAX = 4102444800.0


class ClaudeStream(JsonLineProcess):
    """Line-delimited stream-JSON client for a Claude Code child process."""

    def __init__(
        self,
        argv: list[str],
        env: Mapping[str, str],
        cwd: str,
        lock_fd: int | None,
    ) -> None:
        self.replies: dict[Any, dict[str, Any]] = {}
        self.lines: list[dict[str, Any]] = []
        super().__init__(argv, env, cwd, lock_fd)

    def _on_message(self, msg: dict[str, Any]) -> None:
        if msg.get("type") != "control_response":
            self.lines.append(msg)
        elif isinstance(resp := msg.get("response"), dict):
            self.replies[resp.get("request_id")] = resp

    def ask(
        self, rid: str, request: Mapping[str, Any], end: float
    ) -> dict[str, Any] | None:
        if not self.send_json(
            {"type": "control_request", "request_id": rid, "request": request}
        ):
            return None
        self._wait(lambda: rid in self.replies, end)
        with self.cv:
            reply = self.replies.get(rid)
        if reply is None or reply.get("subtype") != "success":
            return None
        inner = reply.get("response")
        return inner if isinstance(inner, dict) else {}

    def init(self, end: float) -> dict[str, Any] | None:
        return self.ask("init", {"subtype": "initialize"}, end)

    def needs_login(self) -> bool:
        classified = classify_stream_errors(self.lines, self.replies)
        return classified is not None and classified[0] == LOGIN

    def wait_for(self, msg_type: str, end: float) -> bool:
        return self._wait(
            lambda: any(m.get("type") == msg_type for m in self.lines), end
        )

    def wait_until_changed(self, check: Callable[[], bool], end: float) -> None:
        while not check() and time.monotonic() < end:
            with self.cv:
                if (
                    self.done
                    or classify_stream_errors(self.lines, self.replies) is not None
                ):
                    return
                self.cv.wait(min(0.1, max(0.0, end - time.monotonic())))


def _assistant_errors(lines: list[dict[str, Any]]) -> list[str]:
    return [
        m["error"]
        for m in lines
        if m.get("type") == "assistant" and isinstance(m.get("error"), str)
    ]


def _frame_needs_login(msg: Mapping[str, Any]) -> bool:
    kind = msg.get("type")
    if kind == "error":
        return rpc_refresh_needs_login({"error": msg})
    if kind == "assistant":
        return rpc_refresh_needs_login({"error": msg.get("error")})
    return (
        kind == "result"
        and bool(msg.get("is_error") or msg.get("subtype") == "error")
        and rpc_refresh_needs_login({"error": msg})
    )


def classify_stream_errors(
    lines: list[dict[str, Any]],
    replies: Mapping[Any, dict[str, Any]],
    errors: list[str] | None = None,
) -> tuple[Outcome, str] | None:
    """Classify disabled or login-required frames across a Claude stream."""
    errs = _assistant_errors(lines) if errors is None else errors
    reply_errs = [
        err
        for r in replies.values()
        if r.get("subtype") == "error" and isinstance(err := r.get("error"), str)
    ]
    matched = [err for err in (*errs, *reply_errs) if err in ACCOUNT_ERRORS]
    if matched:
        return DISABLED, "error " + ", ".join(matched)
    if "authentication_failed" in errs:
        return LOGIN, "error authentication_failed"
    if any(
        m.get("type") == "result" and m.get("api_error_status") == 401 for m in lines
    ):
        return LOGIN, "api_error_status 401"
    if any(_frame_needs_login(m) for m in lines) or any(
        r.get("subtype") == "error" and rpc_refresh_needs_login(r)
        for r in replies.values()
    ):
        return LOGIN, "authentication required"
    return None


def stream_error_snapshot(
    account_id: str,
    at: float,
    stream: ClaudeStream | None,
    errors: list[str] | None = None,
) -> tuple[Outcome, UsageSnapshot, str] | None:
    """Classify disabled or login-required stream errors into a `UsageSnapshot`."""
    if stream is None:
        return None
    classified = classify_stream_errors(stream.lines, stream.replies, errors)
    if classified is None:
        return None
    outcome, why = classified
    snap = UsageSnapshot(
        account_id,
        "claude",
        "needs_login" if outcome == LOGIN else "error",
        at,
        error_detail=why,
        persistent_error=outcome == DISABLED,
    )
    return outcome, snap, why


def _valid_reset(val: Any) -> float | None:
    num = finite(val)
    return num if num is not None and _RESETS_MIN <= num <= _RESETS_MAX else None


def _window(raw: Any) -> WindowUsage | None:
    if not isinstance(raw, dict):
        return None
    used, reset_at = finite(raw.get("utilization")), _valid_reset(raw.get("resetsAt"))
    if used is None or reset_at is None:
        return None
    return quota_window(used, reset_at)


def parse_probe_lines(
    account_id: str, at: float, stream: ClaudeStream | None
) -> tuple[Outcome, UsageSnapshot | None, str | None]:
    """Parse captured Claude Haiku probe frames into an outcome and snapshot."""
    if stream is None:
        return FAILED, None, "did not start"
    lines = stream.lines
    info: dict[str, Any] = next(
        (
            m["rate_limit_info"]
            for m in reversed(lines)
            if m.get("type") == "rate_limit_event"
            and isinstance(m.get("rate_limit_info"), dict)
        ),
        {},
    )
    unified = info.get("unifiedWindows")
    raw_windows = unified if isinstance(unified, dict) else {}
    windows = QuotaWindows(
        _window(raw_windows.get("five_hour")), _window(raw_windows.get("seven_day"))
    )
    result = next((m for m in reversed(lines) if m.get("type") == "result"), {})
    errors = _assistant_errors(lines)

    rejected = info.get("status") == "rejected"
    if rejected or "rate_limit" in errors:
        reset = _valid_reset(info.get("resetsAt")) if rejected else None
        kind = info.get("rateLimitType")
        ltype = kind if isinstance(kind, str) else None
        snap = UsageSnapshot(
            account_id,
            "claude",
            "rate_limited",
            at,
            windows,
            limited_until=reset,
            error_detail=ltype,
        )
        return LIMITED, snap, ltype
    if (failed := stream_error_snapshot(account_id, at, stream, errors)) is not None:
        return failed
    succeeded = result.get("subtype") == "success" and not result.get("is_error")
    if succeeded and (windows.five_hour or windows.seven_day):
        return OK, UsageSnapshot(account_id, "claude", "healthy", at, windows), None
    why = (
        "did not start"
        if stream.replies.get("init", {}).get("subtype") != "success"
        else ("error " + ", ".join(errors) if errors else "no usable windows")
    )
    return FAILED, None, why
