"""Subprocess regression tests for raising soft RLIMIT_NOFILE at startup."""

from __future__ import annotations

import os
import resource
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

_SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())
_LOW_SOFT_NOFILE = 1024
_TARGET_SOFT_NOFILE = 65536
_OVER_LIMIT_CONNECTIONS = 1100
_EXEC_WITH_LOW_NOFILE = (
    "import os, resource, sys\n"
    "limit = int(sys.argv[1])\n"
    "_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
    "soft = limit if hard == resource.RLIM_INFINITY else min(limit, hard)\n"
    "resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))\n"
    "os.execv(sys.executable, [sys.executable, *sys.argv[2:]])\n"
)


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_DIR}{os.pathsep}{existing}" if existing else _SRC_DIR
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _free_port_triple() -> int:
    for _ in range(100):
        base = _free_port()
        if base > 65533:
            continue
        socks: list[socket.socket] = []
        try:
            for offset in range(3):
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(("127.0.0.1", base + offset))
                socks.append(sock)
            return base
        except OSError:
            continue
        finally:
            for sock in socks:
                sock.close()
    raise AssertionError("could not find three consecutive free TCP ports")


def _wait_for_port(proc: subprocess.Popen[str], port: int) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise AssertionError(f"port {port} did not open before timeout")


def _proc_nofile_limits(pid: int) -> tuple[int | None, int | None]:
    for line in Path(f"/proc/{pid}/limits").read_text(encoding="utf-8").splitlines():
        if line.startswith("Max open files"):
            parts = line.split()
            soft_raw, hard_raw = parts[3], parts[4]
            soft = None if soft_raw == "unlimited" else int(soft_raw)
            hard = None if hard_raw == "unlimited" else int(hard_raw)
            return soft, hard
    raise AssertionError(f"Max open files not found in /proc/{pid}/limits")


def _start_with_soft_nofile(soft_limit: int, args: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _EXEC_WITH_LOW_NOFILE, str(soft_limit), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_subproc_env(),
    )


def _expected_soft_limit() -> int:
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard == resource.RLIM_INFINITY:
        return _TARGET_SOFT_NOFILE
    assert hard > _OVER_LIMIT_CONNECTIONS, f"RLIMIT_NOFILE hard limit too low: {hard}"
    return min(_TARGET_SOFT_NOFILE, hard)


def _open_many_connections(port: int, count: int) -> list[socket.socket]:
    conns: list[socket.socket] = []
    for idx in range(count):
        conns.append(socket.create_connection(("127.0.0.1", port), timeout=2.0))
        if idx % 50 == 49:
            time.sleep(0.02)
    return conns


def test_daemon_raises_soft_nofile_limit_and_handles_over_1024_connections(
    tmp_path: Path,
) -> None:
    expected_soft = _expected_soft_limit()
    control_port = _free_port()
    proxy_port = _free_port()
    cfg_file = tmp_path / "cli.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f"port = {control_port}\n"
        f"[proxy]\n"
        f"port = {proxy_port}\n",
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    proc = _start_with_soft_nofile(
        _LOW_SOFT_NOFILE,
        [
            "-m",
            "cliproxycli.daemon.cli",
            "--config",
            str(cfg_file),
            "--listen",
            "127.0.0.1",
            "--port",
            str(control_port),
        ],
    )
    conns: list[socket.socket] = []
    try:
        _wait_for_port(proc, control_port)
        soft, _ = _proc_nofile_limits(proc.pid)
        assert soft == expected_soft
        conns = _open_many_connections(proxy_port, _OVER_LIMIT_CONNECTIONS)
        deadline = time.monotonic() + 5.0
        while (
            len(os.listdir(f"/proc/{proc.pid}/fd")) <= _LOW_SOFT_NOFILE
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert len(os.listdir(f"/proc/{proc.pid}/fd")) > _LOW_SOFT_NOFILE
    finally:
        for sock in conns:
            sock.close()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=5.0)
    assert proc.returncode == 0
    assert "Too many open files" not in stderr
    assert "socket.accept()" not in stderr


def test_forwarder_raises_soft_nofile_limit_and_handles_over_1024_connections() -> None:
    expected_soft = _expected_soft_limit()
    upstream_port = _free_port()
    base_port = _free_port_triple()
    proc = _start_with_soft_nofile(
        _LOW_SOFT_NOFILE,
        [
            "-m",
            "cliproxycli.hook.forwarder",
            "--upstream",
            f"http://127.0.0.1:{upstream_port}",
            "--port",
            str(base_port),
        ],
    )
    conns: list[socket.socket] = []
    try:
        _wait_for_port(proc, base_port)
        soft, _ = _proc_nofile_limits(proc.pid)
        assert soft == expected_soft
        conns = _open_many_connections(base_port, _OVER_LIMIT_CONNECTIONS)
        deadline = time.monotonic() + 5.0
        while (
            len(os.listdir(f"/proc/{proc.pid}/fd")) <= _LOW_SOFT_NOFILE
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert len(os.listdir(f"/proc/{proc.pid}/fd")) > _LOW_SOFT_NOFILE
    finally:
        for sock in conns:
            sock.close()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=5.0)
    assert "Too many open files" not in stderr
    assert "socket.accept()" not in stderr
