"""Poll-based JSON-RPC transport and Codex `app-server` drivers for Layer 2."""

from __future__ import annotations

import contextlib
import json
import os
import select
import subprocess
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cliproxycli.providers._codex_rpc import CLIENT_NAME as CODEX_CLIENT_NAME
from cliproxycli.telemetry import CODEX_TELEMETRY_ARGS
from e2e.wire_fuzz_netns import BWRAP_BASE, LaunchOpts, NetnsLauncher


def close_proc(proc: subprocess.Popen[str]) -> None:
    """Close stdin, wait for clean exit, escalate SIGTERM -> SIGKILL if needed."""
    if proc.stdin is not None:
        with contextlib.suppress(OSError):
            proc.stdin.close()
    try:
        proc.wait(timeout=6.0)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@dataclass
class InteractiveProc:
    """Running interactive CLI process with drained stderr and captured lines."""

    proc: subprocess.Popen[str]
    reader: LineReader
    lines: list[str]
    stderr: str = ""


@contextlib.contextmanager
def interactive_proc(
    argv: list[str], cwd: Path, env: dict[str, str]
) -> Generator[InteractiveProc, None, None]:
    """Start an interactive CLI child, drain stderr continuously, and close cleanly."""
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None and proc.stderr is not None
    err_chunks: list[str] = []

    def _drain(stream: Any) -> None:
        with contextlib.suppress(OSError, ValueError):
            while chunk := stream.read(8192):
                err_chunks.append(chunk)

    drain_t = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True)
    drain_t.start()
    session = InteractiveProc(proc=proc, reader=LineReader(proc.stdout), lines=[])
    try:
        yield session
    finally:
        close_proc(proc)
        drain_t.join(timeout=2.0)
        with contextlib.suppress(OSError):
            proc.stdout.close()
        if not drain_t.is_alive():
            with contextlib.suppress(OSError):
                proc.stderr.close()
        session.stderr = "".join(err_chunks)
        time.sleep(0.15)


class LineReader:
    """Non-blocking `select.poll()` line reader honoring hard deadlines."""

    def __init__(self, stream: Any) -> None:
        self._fd = stream.fileno()
        self._buf = bytearray()
        self._eof = False

    def readline(self, deadline: float) -> str | None:
        """Return next decoded line, '' on EOF, or None on deadline timeout."""
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return raw.decode("utf-8", "replace")
            if self._eof:
                if self._buf:
                    raw = bytes(self._buf)
                    self._buf.clear()
                    return raw.decode("utf-8", "replace")
                return ""
            rem_ms = int((deadline - time.monotonic()) * 1000.0)
            if rem_ms <= 0:
                return None
            poller = select.poll()
            poller.register(self._fd, select.POLLIN | select.POLLHUP | select.POLLERR)
            events = poller.poll(min(rem_ms, 500))
            if not events:
                continue
            chunk = os.read(self._fd, 8192)
            if not chunk:
                self._eof = True
            else:
                self._buf.extend(chunk)


def read_until(
    reader: LineReader, lines: list[str], deadline: float, pred: Any
) -> bool:
    """Read JSON lines from `reader` until `pred(obj)` holds or deadline hits."""
    while time.monotonic() < deadline:
        ln = reader.readline(deadline)
        if ln is None or ln == "":
            return False
        lines.append(ln.rstrip("\n"))
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if pred(obj):
            return True
    return False


def jsonrpc_call(
    proc: subprocess.Popen[str],
    reader: LineReader,
    lines: list[str],
    req: tuple[int, str, dict[str, Any]],
    deadline: float,
) -> dict[str, Any]:
    """Send one JSON-RPC request and wait for its matching response."""
    assert proc.stdin is not None
    req_id, method, params = req
    payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    while time.monotonic() < deadline:
        ln = reader.readline(deadline)
        if ln is None:
            raise TimeoutError(f"rpc timeout on {method}")
        if ln == "":
            raise RuntimeError(f"rpc EOF on {method}")
        lines.append(ln.rstrip("\n"))
        try:
            msg = json.loads(ln)
        except ValueError:
            continue
        if isinstance(msg, dict) and msg.get("id") == req_id and "method" not in msg:
            if "error" in msg:
                raise RuntimeError(f"rpc {method} error: {msg['error']}")
            res = msg.get("result")
            return res if isinstance(res, dict) else {}
    raise TimeoutError(f"rpc timeout on {method}")


def _codex_cli_version(launcher: NetnsLauncher) -> str:
    argv = [*BWRAP_BASE, "--", *launcher.cli_cmd("codex", "--version")]
    try:
        out = subprocess.check_output(
            argv,
            env=launcher.clean_env(launcher.home),
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "0"
    parts = out.split()
    return parts[-1] if parts and parts[-1][0].isdigit() else "0"


def _codex_access_token(auth_home: Path) -> str:
    try:
        doc = json.loads((auth_home / "auth.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    toks = doc.get("tokens") if isinstance(doc, dict) else None
    return str(toks.get("access_token", "")) if isinstance(toks, dict) else ""


def _codex_init_rpc(
    proc: subprocess.Popen[str],
    reader: LineReader,
    lines: list[str],
    ver: str,
    deadline: float,
) -> None:
    assert proc.stdin is not None
    info = {
        "name": CODEX_CLIENT_NAME,
        "title": CODEX_CLIENT_NAME,
        "version": ver,
    }
    jsonrpc_call(proc, reader, lines, (1, "initialize", {"clientInfo": info}), deadline)
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "initialized"}) + "\n")
    proc.stdin.flush()


def run_codex_app_server(
    launcher: NetnsLauncher,
    opts: LaunchOpts,
    prompt: str,
    *,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Run foreground `codex app-server` conversation (Category 1)."""
    argv, env = launcher.build_bwrap(launcher.cli_cmd("codex", "app-server"), opts)
    err_str: str | None = None
    tid = ""
    with interactive_proc(argv, launcher.work, env) as session:
        try:
            deadline = time.monotonic() + timeout
            _codex_init_rpc(
                session.proc,
                session.reader,
                session.lines,
                _codex_cli_version(launcher),
                deadline,
            )
            started = jsonrpc_call(
                session.proc,
                session.reader,
                session.lines,
                (
                    2,
                    "thread/start",
                    {
                        "cwd": str(launcher.work),
                        "approvalPolicy": "never",
                        "sandbox": "read-only",
                    },
                ),
                deadline,
            )
            thread = started.get("thread")
            tid = (
                str(thread["id"]) if isinstance(thread, dict) and "id" in thread else ""
            )
            if not tid:
                raise RuntimeError(
                    f"codex app-server thread/start missing id: {started}"
                )
            turn_started = jsonrpc_call(
                session.proc,
                session.reader,
                session.lines,
                (
                    3,
                    "turn/start",
                    {"threadId": tid, "input": [{"type": "text", "text": prompt}]},
                ),
                deadline,
            )
            started_turn = turn_started.get("turn")
            turn_id = started_turn.get("id") if isinstance(started_turn, dict) else None
            done_msg: list[dict[str, Any]] = []

            def _is_turn_done(obj: Any) -> bool:
                if not isinstance(obj, dict) or obj.get("method") != "turn/completed":
                    return False
                params = obj.get("params")
                if not isinstance(params, dict) or params.get("threadId") != tid:
                    return False
                inner = params.get("turn")
                if turn_id is not None and not (
                    isinstance(inner, dict) and inner.get("id") == turn_id
                ):
                    return False
                done_msg.append(obj)
                return True

            if not read_until(session.reader, session.lines, deadline, _is_turn_done):
                raise TimeoutError(
                    "codex app-server timeout waiting for turn/completed"
                )
            turn = done_msg[-1]["params"].get("turn")
            status = turn.get("status") if isinstance(turn, dict) else None
            if status != "completed":
                err_detail = turn.get("error") if isinstance(turn, dict) else None
                raise RuntimeError(
                    f"codex app-server turn/completed status={status!r}: {err_detail!r}"
                )
        except Exception as err:
            err_str = repr(err)
    return {
        "returncode": session.proc.returncode if err_str is None else 1,
        "session_id": tid,
        "error": err_str,
        "stdout": "\n".join(session.lines),
        "stderr": session.stderr,
    }


def run_codex_native_refresh(
    launcher: NetnsLauncher,
    auth_home: Path,
) -> dict[str, Any]:
    """Run clean native `codex app-server` refresh matching `CodexAdapter`."""
    old_tok = _codex_access_token(auth_home)
    argv, env = launcher.wrap_private_cmd(
        ["codex", "app-server", *CODEX_TELEMETRY_ARGS],
        {**launcher.clean_env(launcher.home), "CODEX_HOME": str(auth_home)},
        auth_home,
    )
    err_str: str | None = None
    with interactive_proc(argv, auth_home, env) as session:
        try:
            deadline = time.monotonic() + 45.0
            _codex_init_rpc(
                session.proc,
                session.reader,
                session.lines,
                _codex_cli_version(launcher),
                deadline,
            )
            cur_tok = _codex_access_token(auth_home)
            if not cur_tok or cur_tok == old_tok:
                jsonrpc_call(
                    session.proc,
                    session.reader,
                    session.lines,
                    (2, "account/read", {"refreshToken": True}),
                    deadline,
                )
        except Exception as err:
            err_str = repr(err)
    return {
        "returncode": session.proc.returncode if err_str is None else 1,
        "error": err_str,
        "stdout": "\n".join(session.lines),
        "stderr": session.stderr,
    }
