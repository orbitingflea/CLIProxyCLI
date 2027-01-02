"""Codex `app-server` JSON-RPC client and ephemeral hello-probe helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from typing import Any

from cliproxycli.providers.base import (
    FAILED,
    LIMITED,
    LOGIN,
    OK,
    JsonLineProcess,
    Outcome,
    rpc_refresh_needs_login,
)

CLIENT_NAME = "codex_cli_rs"
LIMIT_ERRORS = ("usageLimitExceeded", "rateLimitExceeded")


def _codex_client_version(argv: list[str], env: Mapping[str, str]) -> str:
    if not argv or os.path.basename(argv[0]) != "codex":
        return "0"
    resolved = shutil.which(argv[0], path=env.get("PATH", "")) or argv[0]
    try:
        out = subprocess.check_output(
            [resolved, "--version"],
            env=dict(env),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "0"
    parts = out.split()
    return parts[-1] if parts and parts[-1][0].isdigit() else "0"


class CodexServer(JsonLineProcess):
    """Line-delimited JSON-RPC client for one `codex app-server` subprocess."""

    def __init__(
        self,
        argv: list[str],
        env: Mapping[str, str],
        cwd: str,
        lock_fd: int | None,
    ) -> None:
        self._next_id = 1
        self._client_version = _codex_client_version(argv, env)
        self.replies: dict[Any, dict[str, Any]] = {}
        self.notifications: list[dict[str, Any]] = []
        self.last_reply: dict[str, Any] | None = None
        self.started = False
        super().__init__(argv, env, cwd, lock_fd)

    def _on_message(self, msg: dict[str, Any]) -> None:
        if "id" in msg and "method" not in msg:
            self.replies[msg["id"]] = msg
        elif "method" in msg and "id" not in msg:
            self.notifications.append(msg)

    def start(self, end: float) -> bool:
        """Perform JSON-RPC `initialize` + `initialized` handshake before `end`."""
        info = {
            "name": CLIENT_NAME,
            "title": CLIENT_NAME,
            "version": self._client_version,
        }
        if self.call("initialize", {"clientInfo": info}, end) is None:
            return False
        self.started = self.send_json({"method": "initialized"})
        return self.started

    def call(self, method: str, params: Mapping[str, Any], end: float) -> Any:
        """Invoke one JSON-RPC method and wait until `end` for its reply."""
        rid = self._next_id
        self._next_id += 1
        if not self.send_json({"id": rid, "method": method, "params": params}):
            self.last_reply = None
            return None
        self._wait(lambda: rid in self.replies, end)
        with self.cv:
            reply = self.replies.pop(rid, None)
        self.last_reply = reply
        if reply is None or "error" in reply:
            return None
        return reply.get("result")

    def wait_notification(
        self,
        method: str,
        pred: Callable[[dict[str, Any]], bool],
        end: float,
    ) -> dict[str, Any] | None:
        """Wait until `end` for a matching server notification."""

        def found() -> dict[str, Any] | None:
            for item in self.notifications:
                params = item.get("params")
                if (
                    item["method"] == method
                    and isinstance(params, dict)
                    and pred(params)
                ):
                    return item
            return None

        with self.cv:
            self._wait(lambda: found() is not None, end)
            return found()


def _tag(val: Any) -> str:
    text = val if isinstance(val, str) else ""
    keep = "".join(c for c in text if c.isascii() and (c.isalnum() or c in "_-."))
    return keep[:40] or "unknown"


def _classify_turn(turn: Any) -> tuple[Outcome, str | None]:
    status = turn.get("status") if isinstance(turn, dict) else None
    if status == "completed":
        return OK, None
    if status != "failed":
        return FAILED, f"turn {_tag(status)}"
    err = turn.get("error")
    info = err.get("codexErrorInfo") if isinstance(err, dict) else None
    name, detail = (info, None)
    if isinstance(info, dict) and info:
        name, detail = next(iter(info.items()))
    if isinstance(detail, dict) and detail.get("httpStatusCode") == 401:
        return LOGIN, "http 401"
    if not isinstance(name, str):
        return FAILED, "turn failed"
    if name in LIMIT_ERRORS:
        return LIMITED, _tag(name)
    return (LOGIN if name == "unauthorized" else FAILED), _tag(name)


def run_codex_turn(
    proc: CodexServer, cwd: str, model: str | None, end: float
) -> tuple[Outcome, str | None]:
    """Run one read-only ephemeral hello turn on `proc`."""
    params: dict[str, Any] = {
        "cwd": cwd,
        "ephemeral": True,
        "approvalPolicy": "never",
        "sandbox": "read-only",
        "config": {"skills.bundled.enabled": False},
    }
    if model:
        params["model"] = model
    started = proc.call("thread/start", params, end)
    thread = started.get("thread") if isinstance(started, dict) else None
    thread_id = thread.get("id") if isinstance(thread, dict) else None
    if not isinstance(thread_id, str):
        if rpc_refresh_needs_login(proc.last_reply):
            return LOGIN, "thread/start unauthorized"
        return FAILED, "thread/start failed"
    reply = proc.call(
        "turn/start",
        {
            "threadId": thread_id,
            "input": [{"type": "text", "text": "hi"}],
            "effort": "low",
        },
        end,
    )
    turn = reply.get("turn") if isinstance(reply, dict) else None
    if not isinstance(turn, dict):
        if rpc_refresh_needs_login(proc.last_reply):
            return LOGIN, "turn/start unauthorized"
        return FAILED, "turn/start failed"
    turn_id = turn.get("id")

    def _matches(noti_params: dict[str, Any]) -> bool:
        inner = noti_params.get("turn")
        return noti_params.get("threadId") == thread_id and (
            turn_id is None or (isinstance(inner, dict) and inner.get("id") == turn_id)
        )

    done = proc.wait_notification("turn/completed", _matches, end)
    if done is None:
        return FAILED, "no turn/completed"
    return _classify_turn(done["params"].get("turn"))
