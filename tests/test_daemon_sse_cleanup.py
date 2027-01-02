"""Regression tests for SSE subscription cleanup on disconnect and send errors."""

from __future__ import annotations

import asyncio
import http.client
import time
from pathlib import Path
from typing import Any

import pytest
from starlette.requests import ClientDisconnect
from starlette.types import Message

from cliproxycli.config import parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.sse import _MAX_SSE_STREAMS

_RUNNER_KEY = "r" * 32
_SIGN_KEY = b"s" * 32


def _make_daemon(tmp_path: Path) -> tuple[PoolEngine, CLIProxyDaemon]:
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "clients": [{"name": "r1", "key": _RUNNER_KEY, "role": "runner"}],
            "accounts": [
                {"id": "c1", "provider": "claude", "home": str(tmp_path / "h1")}
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=_SIGN_KEY))
    daemon = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    return eng, daemon


def _sse_scope(spec_version: str = "2.3") -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/v1/leases/events",
        "raw_path": b"/v1/leases/events",
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {_RUNNER_KEY}".encode())],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8731),
    }


def test_pre_stream_disconnect_does_not_leak_sse_slots(tmp_path: Path) -> None:
    """Disconnects before streaming starts must not exhaust `_MAX_SSE_STREAMS`."""
    eng, daemon = _make_daemon(tmp_path)
    try:

        async def _run() -> None:
            scope = _sse_scope("2.3")

            async def _receive_disconnect() -> Message:
                return {"type": "http.disconnect"}

            saw_active = 0

            async def _send_yields(msg: Message) -> None:
                nonlocal saw_active
                if msg["type"] == "http.response.start":
                    assert msg["status"] == 200
                    if daemon.hub.stream_count() == 1:
                        saw_active += 1
                await asyncio.sleep(0)

            for _ in range(_MAX_SSE_STREAMS + 6):
                await asyncio.wait_for(
                    daemon.control_app(scope, _receive_disconnect, _send_yields),
                    timeout=5.0,
                )

            assert saw_active == _MAX_SSE_STREAMS + 6
            assert daemon.hub.stream_count() == 0

            sent: list[Message] = []
            got_connected = asyncio.Event()

            async def _receive_after_connected() -> Message:
                await got_connected.wait()
                return {"type": "http.disconnect"}

            async def _send_capture(msg: Message) -> None:
                sent.append(msg)
                if msg["type"] == "http.response.body" and b"connected" in msg.get(
                    "body", b""
                ):
                    got_connected.set()

            await asyncio.wait_for(
                daemon.control_app(scope, _receive_after_connected, _send_capture),
                timeout=5.0,
            )
            assert sent and sent[0]["status"] == 200
            assert daemon.hub.stream_count() == 0

        asyncio.run(_run())
    finally:
        eng.close()


def test_mid_body_disconnect_unregisters_sse_immediately(tmp_path: Path) -> None:
    """A disconnect while `send()` awaits body drain must close the subscription."""
    eng, daemon = _make_daemon(tmp_path)
    try:

        async def _run() -> None:
            scope = _sse_scope("2.3")
            sending_body = asyncio.Event()
            status: int | None = None
            saw_active = False

            async def _receive() -> Message:
                await sending_body.wait()
                return {"type": "http.disconnect"}

            async def _send(msg: Message) -> None:
                nonlocal status, saw_active
                if msg["type"] == "http.response.start":
                    status = msg["status"]
                elif msg["type"] == "http.response.body" and status == 200:
                    saw_active = daemon.hub.stream_count() == 1
                    sending_body.set()
                    await asyncio.Future()

            await asyncio.wait_for(
                daemon.control_app(scope, _receive, _send), timeout=5.0
            )
            assert status == 200
            assert saw_active
            assert daemon.hub.stream_count() == 0

        asyncio.run(_run())
    finally:
        eng.close()


def test_asgi_24_send_error_before_stream_unregisters_sse(tmp_path: Path) -> None:
    """A broken pipe on `http.response.start` under ASGI 2.4 must not leak."""
    eng, daemon = _make_daemon(tmp_path)
    try:

        async def _run() -> None:
            scope = _sse_scope("2.4")

            async def _receive() -> Message:
                await asyncio.Future()
                return {"type": "http.disconnect"}

            saw_active = False

            async def _send(msg: Message) -> None:
                nonlocal saw_active
                if msg["type"] == "http.response.start" and not saw_active:
                    assert msg["status"] == 200
                    saw_active = daemon.hub.stream_count() == 1
                    raise BrokenPipeError("client disconnected")

            with pytest.raises((ClientDisconnect, BrokenPipeError)):
                await asyncio.wait_for(
                    daemon.control_app(scope, _receive, _send), timeout=5.0
                )
            assert saw_active
            assert daemon.hub.stream_count() == 0

        asyncio.run(_run())
    finally:
        eng.close()


def test_live_daemon_sse_connect_and_close_tracks_stream_count(
    tmp_path: Path,
) -> None:
    """End-to-end TCP SSE client sees `connected` and frees its slot on close."""
    eng, daemon = _make_daemon(tmp_path)
    daemon.start()
    try:
        assert daemon.control_address is not None
        host, port = daemon.control_address
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        try:
            conn.request(
                "GET",
                "/v1/leases/events",
                headers={"Authorization": f"Bearer {_RUNNER_KEY}"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            first_line = resp.readline().decode("utf-8")
            assert "event: connected" in first_line
            assert daemon.hub.stream_count() == 1
        finally:
            conn.close()

        deadline = time.monotonic() + 3.0
        while daemon.hub.stream_count() != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert daemon.hub.stream_count() == 0
    finally:
        daemon.stop()
        eng.close()
