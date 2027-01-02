"""End-to-end and unit tests for signal forwarding in `cliproxycli-hook exec`."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from _hook_helpers import wait_until, write_shim

from cliproxycli.hook.exec_cmd import _wait_forwarding_signals
from cliproxycli.providers.normalize import build_codex_placeholder_payload

_DUMMY_CA = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n"
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


class _ExecDaemonStub:
    def __init__(self) -> None:
        self.acquired: list[str] = []
        self.released: list[str] = []
        self._lock = threading.Lock()
        self._stop_sse = threading.Event()
        stub = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path != "/v1/leases/events":
                    self._send_json(404, {"error": "not_found"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'event: connected\ndata: {"client":"runner1"}\n\n')
                self.wfile.flush()
                stub._stop_sse.wait(timeout=15.0)

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(size) or b"{}")
                now = time.time()
                if self.path == "/v1/leases/acquire":
                    lid = str(body["lease_id"])
                    with stub._lock:
                        stub.acquired.append(lid)
                    payload = build_codex_placeholder_payload(
                        chatgpt_account_id="acct-1", email="u@example.com", now=now
                    )
                    self._send_json(
                        200,
                        {
                            "lease_id": lid,
                            "lease_epoch": 1,
                            "lease_token": f"tok-{lid}",
                            "provider": "codex",
                            "account_id": "cx-1",
                            "lane": body["lane"],
                            "issued_at": now,
                            "expires_at": now + 3600.0,
                            "selection_reason": "selected",
                            "credential": {
                                "provider": "codex",
                                "account_id": "cx-1",
                                "payload": payload,
                                "sha": "0" * 64,
                                "expires_at": now + 3600.0,
                                "email": "u@example.com",
                                "org": None,
                            },
                            "proxy": {
                                "username": "v1.u.1",
                                "password": "a" * 32,
                                "host": "127.0.0.1",
                                "port": 8732,
                                "ca_pem": _DUMMY_CA,
                            },
                        },
                    )
                    return
                if self.path == "/v1/leases/sync":
                    with stub._lock:
                        latest = stub.acquired[-1]
                    self._send_json(
                        200,
                        {
                            "results": [
                                {
                                    "status": "ok",
                                    "lease_id": latest,
                                    "lease_epoch": 1,
                                    "expires_at": now + 3600.0,
                                }
                                for _ in body.get("leases", [])
                            ]
                        },
                    )
                    return
                if self.path.endswith("/release"):
                    lid = self.path.split("/")[-2]
                    with stub._lock:
                        stub.released.append(lid)
                    self._send_json(
                        200,
                        {
                            "status": "released",
                            "account_id": "cx-1",
                            "current_epoch": 1,
                            "forced_switches": [],
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port:d}"

    def close(self) -> None:
        self._stop_sse.set()
        self._server.shutdown()
        self._server.server_close()


def _spawn_hook_exec(
    tmp_path: Path,
    base_url: str,
    fake_bin: Path,
    extra_args: list[str],
    *,
    ignore_sighup: bool = False,
) -> tuple[subprocess.Popen[bytes], Path]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    croot = tmp_path / "containers"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CLIPROXYCLI_") and k != "XDG_CONFIG_HOME"
    }
    env.update(
        {
            "HOME": str(home),
            "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
            "CLIPROXYCLI_KEY": "test-runner-key",
            "PYTHONPATH": _SRC_DIR,
        }
    )
    action = "signal.SIG_IGN" if ignore_sighup else "signal.SIG_DFL"
    boot = (
        "import signal, sys; "
        f"signal.signal(signal.SIGHUP, {action}); "
        "from cliproxycli.hook.cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            boot,
            "--url",
            base_url,
            "--containers-dir",
            str(croot),
            "--home",
            str(home),
            "exec",
            *extra_args,
            "--",
            "codex",
        ],
        env=env,
        start_new_session=True,
    )
    return proc, croot


def _cleanup_proc_group(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    if proc.poll() is None:
        proc.wait()


def _sighup_caught(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid:d}/status").read_text(encoding="utf-8")
    except OSError:
        return False
    for line in status.splitlines():
        if line.startswith("SigCgt:"):
            mask = int(line.split(":", 1)[1].strip(), 16)
            return bool(mask & (1 << (int(signal.SIGHUP) - 1)))
    return False


def test_exec_sighup_forwards_to_child_and_releases_lease(tmp_path: Path) -> None:
    stub = _ExecDaemonStub()
    try:
        started = tmp_path / "child_pid"
        fake_bin = tmp_path / "bin"
        write_shim(
            fake_bin / "codex",
            "import os, pathlib, time\n"
            f"tmp = pathlib.Path({str(started) + '.tmp'!r})\n"
            "tmp.write_text(str(os.getpid()), encoding='utf-8')\n"
            f"os.replace(tmp, {str(started)!r})\n"
            "time.sleep(60)\n",
        )
        proc, croot = _spawn_hook_exec(
            tmp_path, stub.base_url, fake_bin, [], ignore_sighup=False
        )
        try:
            assert wait_until(
                lambda: started.exists() and _sighup_caught(proc.pid),
                timeout_s=10.0,
            )
            child_pid = int(started.read_text(encoding="utf-8"))
            os.kill(proc.pid, signal.SIGHUP)
            rc = proc.wait(timeout=10.0)
            assert rc == 128 + int(signal.SIGHUP)
            assert stub.acquired
            assert stub.released == stub.acquired
            leases_dir = croot / "_leases"
            assert list(leases_dir.glob("*.json")) == []
            containers = [p.name for p in croot.iterdir() if not p.name.startswith("_")]
            assert containers == []
            assert wait_until(
                lambda: not Path(f"/proc/{child_pid:d}").exists(), timeout_s=5.0
            )
        finally:
            _cleanup_proc_group(proc)
    finally:
        stub.close()


def test_exec_sighup_process_group_releases_persistent_session_lease(
    tmp_path: Path,
) -> None:
    stub = _ExecDaemonStub()
    try:
        started = tmp_path / "started"
        fake_bin = tmp_path / "bin"
        write_shim(
            fake_bin / "codex",
            "import pathlib, time\n"
            f"pathlib.Path({str(started)!r}).write_text('ok')\n"
            "time.sleep(60)\n",
        )
        proc, croot = _spawn_hook_exec(
            tmp_path,
            stub.base_url,
            fake_bin,
            ["--session-id", "term-s1"],
            ignore_sighup=False,
        )
        try:
            assert wait_until(
                lambda: started.exists() and _sighup_caught(proc.pid),
                timeout_s=10.0,
            )
            assert (croot / "term-s1" / "codex" / "auth.json").is_file()
            os.killpg(proc.pid, signal.SIGHUP)
            rc = proc.wait(timeout=10.0)
            assert rc == 128 + int(signal.SIGHUP)
            assert stub.released == ["term-s1"]
            assert not (croot / "_leases" / "term-s1.json").exists()
            assert not (croot / "term-s1" / "codex" / "auth.json").exists()
            assert (croot / "term-s1").is_dir()
        finally:
            _cleanup_proc_group(proc)
    finally:
        stub.close()


def test_exec_preserves_ignored_sighup_under_nohup(tmp_path: Path) -> None:
    stub = _ExecDaemonStub()
    try:
        started = tmp_path / "started"
        stop_flag = tmp_path / "stop"
        fake_bin = tmp_path / "bin"
        write_shim(
            fake_bin / "codex",
            "import pathlib, time\n"
            f"pathlib.Path({str(started)!r}).write_text('ok')\n"
            f"while not pathlib.Path({str(stop_flag)!r}).exists():\n"
            "    time.sleep(0.02)\n",
        )
        proc, croot = _spawn_hook_exec(
            tmp_path, stub.base_url, fake_bin, [], ignore_sighup=True
        )
        try:
            assert wait_until(started.exists, timeout_s=10.0)
            os.killpg(proc.pid, signal.SIGHUP)
            time.sleep(0.15)
            assert proc.poll() is None
            stop_flag.write_text("done", encoding="utf-8")
            rc = proc.wait(timeout=10.0)
            assert rc == 0
            assert stub.released == stub.acquired
            assert list((croot / "_leases").glob("*.json")) == []
        finally:
            stop_flag.write_text("done", encoding="utf-8")
            _cleanup_proc_group(proc)
    finally:
        stub.close()


def test_wait_forwarding_signals_restores_handlers_and_skips_sig_ign() -> None:
    prev_hup = signal.getsignal(signal.SIGHUP)
    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    seen_during_wait: list[Any] = []

    class _FakeProc:
        def __init__(self, check_sig: signal.Signals) -> None:
            self._check_sig = check_sig

        def poll(self) -> int | None:
            return None

        def send_signal(self, signum: int) -> None:
            del signum

        def wait(self) -> int:
            seen_during_wait.append(signal.getsignal(self._check_sig))
            return 0

    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        assert (
            _wait_forwarding_signals(
                cast(subprocess.Popen[bytes], _FakeProc(signal.SIGHUP))
            )
            == 0
        )
        assert seen_during_wait[-1] == signal.SIG_IGN
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN

        def _custom_hup(signum: int, frame: object) -> None:
            del signum, frame

        signal.signal(signal.SIGHUP, _custom_hup)
        assert (
            _wait_forwarding_signals(
                cast(subprocess.Popen[bytes], _FakeProc(signal.SIGHUP))
            )
            == 0
        )
        assert callable(seen_during_wait[-1])
        assert seen_during_wait[-1] is not _custom_hup
        assert signal.getsignal(signal.SIGHUP) is _custom_hup
        assert signal.getsignal(signal.SIGINT) is prev_int
        assert signal.getsignal(signal.SIGTERM) is prev_term
    finally:
        signal.signal(signal.SIGHUP, prev_hup)
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
