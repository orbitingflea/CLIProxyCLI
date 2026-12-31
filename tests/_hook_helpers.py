"""Shared stateless helpers for hook CLI, daemon, and WatchRunner tests."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_daemon_server import RUNNER_KEY, SIGN_KEY, _FakeClock, _install_fake_adapters

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.hook import HookConfig, WatchRunner
from cliproxycli.hook.cli import main as hook_cli_main


def hook_cfg(
    tmp_path: Path,
    base_url: str,
    *,
    key: str = RUNNER_KEY,
    home_name: str = "home",
) -> HookConfig:
    home = tmp_path / home_name
    home.mkdir(parents=True, exist_ok=True)
    return HookConfig(base_url, key, str(home / ".agent-containers"), str(home))


def write_shim(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def run_hook_cli(
    cfg: HookConfig,
    sub: str,
    payload: dict[str, Any] | None = None,
    extra: list[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    out, err = io.StringIO(), io.StringIO()
    argv = [
        "--url",
        cfg.server_url,
        "--home",
        cfg.host_home,
        "--containers-dir",
        cfg.containers_root,
        sub,
        *(extra or []),
    ]
    in_s = io.StringIO(json.dumps(payload) if payload is not None else "")
    rc = hook_cli_main(
        argv,
        in_stream=in_s,
        out_stream=out,
        err_stream=err,
        env={"CLIPROXYCLI_KEY": cfg.client_key},
    )
    raw = out.getvalue() if rc == 0 else err.getvalue()
    return rc, json.loads(raw)


def parse_ndjson(out: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]


def wait_until(pred: Callable[[], bool], timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


@dataclass(frozen=True, slots=True)
class HookDaemonSpec:
    lease_ttl_s: float = 3600.0
    switch_grace_s: float | None = None
    policy: dict[str, Any] | None = None
    port: int = 0
    use_fake_clock: bool = True
    clock: _FakeClock | None = None
    refresh: Sequence[str] = ()


def hook_daemon_cfg(
    tmp_path: Path,
    accounts: list[dict[str, Any]],
    spec: HookDaemonSpec = HookDaemonSpec(),
) -> Config:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "probe_s": 0,
        "lease_ttl_s": spec.lease_ttl_s,
        "clients": [{"name": "runner1", "key": RUNNER_KEY, "role": "runner"}],
        "accounts": accounts,
    }
    if spec.switch_grace_s is not None:
        raw["switch_grace_s"] = spec.switch_grace_s
    if spec.policy is not None:
        raw["policy"] = spec.policy
    return parse_config(raw)


@contextlib.contextmanager
def live_hook_daemon(
    tmp_path: Path,
    accounts: list[dict[str, Any]],
    spec: HookDaemonSpec = HookDaemonSpec(),
) -> Generator[tuple[_FakeClock, PoolEngine, CLIProxyDaemon]]:
    clock = spec.clock or (
        _FakeClock() if spec.use_fake_clock else _FakeClock(time.time())
    )
    eng_clock: Callable[[], float] = (
        clock if spec.use_fake_clock else (spec.clock or time.time)
    )
    cfg = hook_daemon_cfg(tmp_path, accounts, spec)
    opts = PoolOptions(signing_key=SIGN_KEY, clock=eng_clock)
    with contextlib.closing(PoolEngine(cfg, options=opts)) as eng:
        _install_fake_adapters(eng, clock)
        for aid in spec.refresh:
            eng.refresh_account(aid)
        daemon = CLIProxyDaemon(
            eng,
            options=DaemonOptions(port=spec.port, proxy_port=0, start_pool=False),
        ).start()
        try:
            yield clock, eng, daemon
        finally:
            daemon.stop()


@dataclass
class SyncStub:
    server: http.server.ThreadingHTTPServer
    thread: threading.Thread
    base_url: str
    calls: list[dict[str, Any]]
    stop_sse: threading.Event
    sse_hits: int = 0
    _sse_cond: threading.Condition = field(default_factory=threading.Condition)
    _calls_cond: threading.Condition = field(default_factory=threading.Condition)

    def wait_sse_hits(self, count: int = 1, timeout_s: float = 15.0) -> bool:
        with self._sse_cond:
            return self._sse_cond.wait_for(
                lambda: self.sse_hits >= count, timeout=timeout_s
            )

    def record_sse_hit(self) -> None:
        with self._sse_cond:
            self.sse_hits += 1
            self._sse_cond.notify_all()

    def record_sync_call(self, body: dict[str, Any]) -> None:
        with self._calls_cond:
            self.calls.append(body)
            self._calls_cond.notify_all()

    def wait_sync_calls(self, count: int, timeout_s: float = 15.0) -> bool:
        with self._calls_cond:
            return self._calls_cond.wait_for(
                lambda: len(self.calls) >= count, timeout=timeout_s
            )

    def close(self) -> None:
        self.stop_sse.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)


def start_sync_stub(
    handler_fn: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
    *,
    sse_status: int = 200,
    emit_connected: bool = True,
) -> SyncStub:
    calls: list[dict[str, Any]] = []
    stop_sse = threading.Event()
    holder: list[SyncStub] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def do_GET(self) -> None:
            if self.path == "/v1/leases/events":
                if sse_status != 200:
                    encoded = b'{"error":"unauthorized"}'
                    self.send_response(sse_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    if holder:
                        holder[0].record_sse_hit()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    if emit_connected:
                        self.wfile.write(b"event: connected\ndata: {}\n\n")
                        self.wfile.flush()
                    if holder:
                        holder[0].record_sse_hit()
                    stop_sse.wait(timeout=15.0)
                except OSError:
                    pass
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if self.path == "/v1/leases/sync":
                if holder:
                    holder[0].record_sync_call(body)
                status, payload = handler_fn(body)
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    stub = SyncStub(
        server=server,
        thread=threading.Thread(target=server.serve_forever, daemon=True),
        base_url=f"http://127.0.0.1:{server.server_port}",
        calls=calls,
        stop_sse=stop_sse,
    )
    holder.append(stub)
    stub.thread.start()
    return stub


class _ProbedEvent(threading.Event):
    def __init__(
        self, waits: list[float], cond: threading.Condition, *, initially_set: bool
    ) -> None:
        super().__init__()
        self._waits = waits
        self._cond = cond
        if initially_set:
            self.set()

    def wait(self, timeout: float | None = None) -> bool:
        with self._cond:
            self._waits.append(0.0 if timeout is None else timeout)
            self._cond.notify_all()
        return super().wait(timeout)


class RenewLoopProbe:
    """Observe and step `WatchRunner._renew_loop` waits without wall-clock sleeps."""

    def __init__(self, runner: WatchRunner) -> None:
        self._runner = runner
        self._cond = threading.Condition()
        self.waits: list[float] = []
        runner._renew_wake = _ProbedEvent(
            self.waits, self._cond, initially_set=runner._renew_wake.is_set()
        )

    def wait_parked(self, min_waits: int = 1, timeout_s: float = 15.0) -> bool:
        with self._cond:
            return self._cond.wait_for(
                lambda: len(self.waits) >= min_waits, timeout=timeout_s
            )

    def cycle(self, times: int = 2, timeout_s: float = 15.0) -> bool:
        with self._cond:
            target = max(1, len(self.waits))
        if not self.wait_parked(target, timeout_s=timeout_s):
            return False
        for _ in range(times):
            with self._cond:
                next_target = len(self.waits) + 1
            self._runner._renew_wake.set()
            if not self.wait_parked(next_target, timeout_s=timeout_s):
                return False
        return True


def watch_sse_connected(
    monkeypatch: pytest.MonkeyPatch, runner: WatchRunner
) -> threading.Event:
    handled = threading.Event()
    orig = runner._dispatch_sse_event

    def _spy(ev_name: str, data: dict[str, Any]) -> bool:
        res = orig(ev_name, data)
        if ev_name == "connected":
            handled.set()
        return res

    monkeypatch.setattr(runner, "_dispatch_sse_event", _spy)
    return handled
