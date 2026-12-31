"""Provider stream completion across child and reader shutdown."""

import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from cliproxycli.providers import base
from cliproxycli.providers._claude_stream import ClaudeStream


def test_close_drains_pending_login_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SlowStream(ClaudeStream):
        def _on_message(self, msg: dict[str, Any]) -> None:
            if msg["type"] == "result":
                time.sleep(0.3)
            super()._on_message(msg)

    script = """
import sys
print('{"type":"ready"}', flush=True)
sys.stdin.read()
print('{"type":"result"}')
print('{"type":"control_response","response":{"request_id":"last",'
      '"subtype":"error","error":"invalid_grant"}}')
"""
    monkeypatch.setattr(base, "_EXIT_S", 0.1)
    stream = SlowStream([sys.executable, "-c", script], {}, str(tmp_path), None)
    assert stream.wait_for("ready", time.monotonic() + 2)
    stream.close(time.monotonic() + 2)
    assert stream.needs_login()


def test_close_stops_reading_inherited_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "_EXIT_S", 0.1)
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(2)
        script = f"""
import socket
with socket.socket(fileno={child.fileno()}) as peer:
    socket.send_fds(peer, [b"stdout"], [1])
"""
        stream = ClaudeStream(
            [sys.executable, "-c", script], {}, str(tmp_path), child.fileno()
        )
        _, (fd,), _, _ = socket.recv_fds(parent, 16, 1)
    with os.fdopen(fd, "wb", buffering=0) as inherited:
        timeout = threading.Timer(2, inherited.close)
        timeout.start()
        try:
            stream.close(time.monotonic() + 2)
            with pytest.raises(BrokenPipeError):
                inherited.write(b'{"type":"error"}\n')
        finally:
            timeout.cancel()


def test_close_returns_when_the_child_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = ClaudeStream(["cat"], {}, str(tmp_path), None)
    in_wait = False
    orig_wait = stream.proc.wait

    def _tracked_wait(timeout: float | None = None) -> int:
        nonlocal in_wait
        in_wait = True
        try:
            return orig_wait(timeout=timeout)
        finally:
            in_wait = False

    main_thread = threading.current_thread()
    sleeps: list[float] = []
    real_sleep = time.sleep

    def _spy_sleep(secs: float) -> None:
        if threading.current_thread() is main_thread and not in_wait:
            sleeps.append(secs)
        real_sleep(secs)

    monkeypatch.setattr(stream.proc, "wait", _tracked_wait)
    monkeypatch.setattr(base.time, "sleep", _spy_sleep)
    stream.close(time.monotonic() + 5)
    assert stream.proc.returncode == 0
    assert sleeps == []


def test_close_stops_what_the_child_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "_EXIT_S", 0.2)
    script = 'sleep 60 & echo "{\\"type\\":\\"ready\\"}"'
    stream = ClaudeStream(["sh", "-c", script], {}, str(tmp_path), None)
    assert stream.wait_for("ready", time.monotonic() + 5)
    stream.proc.wait(5)
    os.killpg(stream.proc.pid, 0)
    stream.close(time.monotonic() + 5)
    with pytest.raises(ProcessLookupError):
        os.killpg(stream.proc.pid, signal.SIGKILL)
