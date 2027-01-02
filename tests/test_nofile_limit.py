"""Regression and unit tests for raising soft RLIMIT_NOFILE at startup."""

from __future__ import annotations

import errno
import os
import resource
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from cliproxycli._forwarder_shared import (
    DEFAULT_SOFT_NOFILE,
    raise_soft_nofile_limit,
)
from cliproxycli.hook import forwarder as hook_forwarder

_SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())
_LOW_SOFT_NOFILE = 1024
_TARGET_SOFT_NOFILE = DEFAULT_SOFT_NOFILE
_OVER_LIMIT_CONNECTIONS = 1100
_CLIENT_FD_HEADROOM = 512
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


def _free_ports(count: int) -> tuple[int, ...]:
    with ExitStack() as stack:
        ports: list[int] = []
        for _ in range(count):
            sock = stack.enter_context(
                socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            )
            sock.bind(("127.0.0.1", 0))
            ports.append(int(sock.getsockname()[1]))
        return tuple(ports)


def _free_forwarder_ports() -> tuple[int, int]:
    for _ in range(100):
        (base,) = _free_ports(1)
        if base > 65533:
            continue
        with ExitStack() as stack:
            try:
                for offset in range(3):
                    sock = stack.enter_context(
                        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    )
                    sock.bind(("127.0.0.1", base + offset))
                upstream_sock = stack.enter_context(
                    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                )
                upstream_sock.bind(("127.0.0.1", 0))
                return int(upstream_sock.getsockname()[1]), base
            except OSError:
                continue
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


_SHUTDOWN_TIMEOUT_S = 15.0


def _load_test_budget(hard: int) -> tuple[int, int, int, int]:
    """Return `(low_soft, expected_soft, connections, client_min_soft)` for `hard`."""
    expected_soft = (
        _TARGET_SOFT_NOFILE
        if hard == resource.RLIM_INFINITY
        else min(_TARGET_SOFT_NOFILE, hard)
    )
    if (
        hard == resource.RLIM_INFINITY
        or hard >= _OVER_LIMIT_CONNECTIONS + _CLIENT_FD_HEADROOM
    ):
        return (
            _LOW_SOFT_NOFILE,
            expected_soft,
            _OVER_LIMIT_CONNECTIONS,
            _OVER_LIMIT_CONNECTIONS + _CLIENT_FD_HEADROOM,
        )
    headroom = min(_CLIENT_FD_HEADROOM, max(64, hard // 4))
    connections = max(0, hard - headroom)
    low_soft = min(_LOW_SOFT_NOFILE, max(128, connections // 2))
    if connections <= low_soft:
        return expected_soft, expected_soft, 0, expected_soft
    return low_soft, expected_soft, connections, expected_soft


def _stop_process(
    proc: subprocess.Popen[str], *, timeout_s: float = _SHUTDOWN_TIMEOUT_S
) -> str:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        _, stderr = proc.communicate(timeout=timeout_s)
        return stderr
    except subprocess.TimeoutExpired:
        proc.kill()
        _, stderr = proc.communicate(timeout=5.0)
        raise AssertionError(
            f"subprocess pid={proc.pid} did not exit within {timeout_s}s: {stderr}"
        ) from None


@contextmanager
def _ensure_test_soft_nofile(min_soft: int) -> Generator[None]:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or soft >= min_soft:
        yield
        return
    raised = min_soft if hard == resource.RLIM_INFINITY else min(min_soft, hard)
    if raised <= soft:
        yield
        return
    resource.setrlimit(resource.RLIMIT_NOFILE, (raised, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@contextmanager
def _open_many_connections(port: int, count: int) -> Generator[list[socket.socket]]:
    conns: list[socket.socket] = []
    try:
        for idx in range(count):
            conns.append(socket.create_connection(("127.0.0.1", port), timeout=2.0))
            if idx % 50 == 49:
                time.sleep(0.02)
        yield conns
    finally:
        for sock in conns:
            sock.close()
        conns.clear()


def test_daemon_raises_soft_nofile_limit_and_handles_over_1024_connections(
    tmp_path: Path,
) -> None:
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    low_soft, expected_soft, connections, client_min_soft = _load_test_budget(hard)
    control_port, proxy_port = _free_ports(2)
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
        low_soft,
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
    try:
        _wait_for_port(proc, control_port)
        soft, _ = _proc_nofile_limits(proc.pid)
        assert soft == expected_soft
        if connections > 0:
            with (
                _ensure_test_soft_nofile(client_min_soft),
                _open_many_connections(proxy_port, connections),
            ):
                deadline = time.monotonic() + 5.0
                while (
                    len(os.listdir(f"/proc/{proc.pid}/fd")) <= low_soft
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                assert len(os.listdir(f"/proc/{proc.pid}/fd")) > low_soft
    finally:
        stderr = _stop_process(proc)
    assert proc.returncode == 0
    assert "Too many open files" not in stderr
    assert "socket.accept()" not in stderr


def test_forwarder_raises_soft_nofile_limit_and_handles_over_1024_connections() -> None:
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    low_soft, expected_soft, connections, client_min_soft = _load_test_budget(hard)
    upstream_port, base_port = _free_forwarder_ports()
    proc = _start_with_soft_nofile(
        low_soft,
        [
            "-m",
            "cliproxycli.hook.forwarder",
            "--upstream",
            f"http://127.0.0.1:{upstream_port}",
            "--port",
            str(base_port),
        ],
    )
    try:
        _wait_for_port(proc, base_port)
        soft, _ = _proc_nofile_limits(proc.pid)
        assert soft == expected_soft
        if connections > 0:
            with (
                _ensure_test_soft_nofile(client_min_soft),
                _open_many_connections(base_port, connections),
            ):
                deadline = time.monotonic() + 5.0
                while (
                    len(os.listdir(f"/proc/{proc.pid}/fd")) <= low_soft
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                assert len(os.listdir(f"/proc/{proc.pid}/fd")) > low_soft
    finally:
        stderr = _stop_process(proc)
    assert "Too many open files" not in stderr
    assert "socket.accept()" not in stderr


@pytest.mark.parametrize(
    ("hard", "expected_low", "expected_soft", "expected_conns"),
    [
        (resource.RLIM_INFINITY, 1024, _TARGET_SOFT_NOFILE, 1100),
        (1048576, 1024, _TARGET_SOFT_NOFILE, 1100),
        (1024, 384, 1024, 768),
        (512, 192, 512, 384),
        (128, 128, 128, 0),
    ],
)
def test_load_test_budget_adapts_to_lower_hard_limits(
    hard: int, expected_low: int, expected_soft: int, expected_conns: int
) -> None:
    low, soft, conns, _ = _load_test_budget(hard)
    assert (low, soft, conns) == (expected_low, expected_soft, expected_conns)


def test_open_many_connections_closes_opened_sockets_on_mid_loop_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[int] = []

    class _FakeSock:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def close(self) -> None:
            closed.append(self.idx)

    calls = 0

    def _connect(_addr: tuple[str, int], *, timeout: float) -> _FakeSock:
        nonlocal calls
        del timeout
        if calls == 3:
            raise OSError(errno.ECONNREFUSED, "refused")
        sock = _FakeSock(calls)
        calls += 1
        return sock

    monkeypatch.setattr(socket, "create_connection", _connect)
    with pytest.raises(OSError, match="refused"), _open_many_connections(1, 5):
        pass
    assert closed == [0, 1, 2]


def test_stop_process_kills_and_reaps_stubborn_subprocess() -> None:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    with pytest.raises(AssertionError, match="did not exit within"):
        _stop_process(proc, timeout_s=0.1)
    assert proc.poll() is not None


@pytest.mark.parametrize(
    ("initial", "target", "expected", "should_call_set"),
    [
        ((1024, 1048576), 65536, (65536, 1048576), True),
        ((1024, 524288), 65536, (65536, 524288), True),
        ((1024, 4096), 65536, (4096, 4096), True),
        ((1024, 1024), 65536, (1024, 1024), False),
        ((131072, 1048576), 65536, (131072, 1048576), False),
        (
            (1024, resource.RLIM_INFINITY),
            65536,
            (65536, resource.RLIM_INFINITY),
            True,
        ),
        (
            (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            65536,
            (resource.RLIM_INFINITY, resource.RLIM_INFINITY),
            False,
        ),
    ],
)
def test_raise_soft_nofile_limit_behavior(
    monkeypatch: pytest.MonkeyPatch,
    initial: tuple[int, int],
    target: int,
    expected: tuple[int, int],
    should_call_set: bool,
) -> None:
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _res: initial)
    monkeypatch.setattr(
        resource, "setrlimit", lambda res, lim: calls.append((res, lim))
    )
    assert raise_soft_nofile_limit(target) == expected
    if should_call_set:
        assert calls == [(resource.RLIMIT_NOFILE, expected)]
    else:
        assert calls == []


@pytest.mark.parametrize(
    "exc",
    [
        PermissionError(errno.EPERM, "Operation not permitted"),
        ValueError("not allowed to raise maximum limit"),
    ],
)
def test_raise_soft_nofile_limit_is_non_fatal_when_disallowed(
    monkeypatch: pytest.MonkeyPatch,
    exc: OSError | ValueError,
) -> None:
    seen: list[OSError | ValueError] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _res: (1024, 1048576))

    def _deny(_res: int, _lim: tuple[int, int]) -> None:
        raise exc

    monkeypatch.setattr(resource, "setrlimit", _deny)
    assert raise_soft_nofile_limit(on_error=seen.append) is None
    assert seen == [exc]


def test_daemon_startup_is_non_fatal_when_setrlimit_is_denied(tmp_path: Path) -> None:
    control_port, proxy_port = _free_ports(2)
    cfg_file = tmp_path / "cli.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f"port = {control_port}\n"
        f"[proxy]\n"
        f"port = {proxy_port}\n",
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    harness = (
        "import errno, resource, sys\n"
        "resource.getrlimit = lambda _res: (1024, 1048576)\n"
        "def _deny(_res, _lim):\n"
        "    raise PermissionError(errno.EPERM, 'Operation not permitted')\n"
        "resource.setrlimit = _deny\n"
        "from cliproxycli.daemon.cli import main\n"
        "raise SystemExit(main(sys.argv[1:]))\n"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            harness,
            "--config",
            str(cfg_file),
            "--listen",
            "127.0.0.1",
            "--port",
            str(control_port),
            "--log-level",
            "WARNING",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_subproc_env(),
    )
    try:
        _wait_for_port(proc, control_port)
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0
    assert "failed to raise soft NOFILE limit" in stderr


def test_forwarder_startup_is_non_fatal_when_setrlimit_is_denied(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(resource, "getrlimit", lambda _res: (1024, 1048576))

    def _deny(_res: int, _lim: tuple[int, int]) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(resource, "setrlimit", _deny)
    served: list[tuple[tuple[str, int], int, float]] = []

    async def _fake_serve(
        upstream: tuple[str, int],
        port: int,
        *,
        connect_timeout_s: float = hook_forwarder.DEFAULT_CONNECT_TIMEOUT_S,
    ) -> None:
        served.append((upstream, port, connect_timeout_s))

    monkeypatch.setattr(hook_forwarder, "serve", _fake_serve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cliproxycli-forwarder",
            "--upstream",
            "http://127.0.0.1:17892",
            "--port",
            "9000",
        ],
    )
    hook_forwarder.main()
    assert served == [
        (("127.0.0.1", 17892), 9000, hook_forwarder.DEFAULT_CONNECT_TIMEOUT_S)
    ]
    assert "failed to raise soft NOFILE limit" in capsys.readouterr().err
