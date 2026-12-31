"""Daemon CLI, disabled-proxy CA delivery, and startup rollback tests."""

from __future__ import annotations

import asyncio
import fcntl
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_daemon_server import (
    MGMT_KEY,
    RUNNER_KEY,
    SIGN_KEY,
    _http_raw,
    _open_sse_reader,
)

from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.cli import EXIT_UNSUPPORTED_PLATFORM
from cliproxycli.daemon.cli import main as cli_main

_SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_SRC_DIR}{os.pathsep}{existing}" if existing else _SRC_DIR
    return env


def test_ca_pem_endpoint_serves_proxy_cert_by_default(tmp_path: Path) -> None:
    cfg_file = tmp_path / "default-proxy.toml"
    cfg_file.write_text(
        f"""
state_dir = "{tmp_path / 'state'}"

[[clients]]
name = "runner1"
key = "{RUNNER_KEY}"
role = "runner"
""",
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    engine = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY))
    daemon = CLIProxyDaemon(
        engine, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    daemon.start()
    try:
        assert daemon.ca_cert_pem is not None
        status, _, body = _http_raw(
            daemon.base_url, "GET", "/v1/ca.pem", key=RUNNER_KEY
        )
        assert status == 200 and b"BEGIN CERTIFICATE" in body
    finally:
        daemon.stop()
        engine.close()


def test_cli_names_a_damaged_lease_table_in_one_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    table = tmp_path / "state" / "leases.sqlite"
    table.parent.mkdir()
    table.write_bytes(b"not a database" * 100)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f'state_dir = "{table.parent}"\n', encoding="utf-8")
    cfg_file.chmod(0o600)
    assert cli_main(["--config", str(cfg_file)]) == 1
    (record,) = [r for r in caplog.records if r.levelname == "ERROR"]
    assert str(table) in record.getMessage()
    assert record.exc_info is None and "\n" not in record.getMessage()


def _start_cli(
    tmp_path: Path, output: int = subprocess.PIPE
) -> tuple[subprocess.Popen[str], int]:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as proxy_sock,
    ):
        probe_sock.bind(("127.0.0.1", 0))
        proxy_sock.bind(("127.0.0.1", 0))
        port = probe_sock.getsockname()[1]
        proxy_port = proxy_sock.getsockname()[1]
    cfg_file = tmp_path / "cli.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\nport = {port}\n'
        f"[proxy]\nport = {proxy_port}\n",
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    argv = [sys.executable, "-m", "cliproxycli.daemon.cli"]
    argv += ["--config", str(cfg_file), "--listen", "127.0.0.1", "--port", str(port)]
    return (
        subprocess.Popen(argv, stdout=output, stderr=output, text=True, env=_cli_env()),
        port,
    )


def _wait_for_port(proc: subprocess.Popen[str], port: int) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        assert proc.poll() is None
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("daemon did not open control port before timeout")


def test_cli_missing_config_and_sigterm_shutdown(tmp_path: Path) -> None:
    assert cli_main(["--config", str(tmp_path / "does-not-exist.toml")]) == 2

    proc, port = _start_cli(tmp_path)
    try:
        _wait_for_port(proc, port)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()


def test_daemon_rolls_back_on_bind_error(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        bad_cfg = tmp_path / "busy-mgmt.toml"
        bad_cfg.write_text(
            f"""
state_dir = "{tmp_path / 'state-bad'}"
[management]
listen = "127.0.0.1"
port = {busy_port}
key = "{MGMT_KEY}"
[[clients]]
name = "runner1"
key = "{RUNNER_KEY}"
role = "runner"
""",
            encoding="utf-8",
        )
        bad_cfg.chmod(0o600)
        bad_engine = PoolEngine(
            ConfigStore.load(bad_cfg), options=PoolOptions(signing_key=SIGN_KEY)
        )
        bad_daemon = CLIProxyDaemon(
            bad_engine,
            options=DaemonOptions(port=0, proxy_port=0, start_pool=False),
        )
        try:
            with pytest.raises(OSError):
                bad_daemon.start()
            assert bad_daemon.control_address is None
            assert bad_daemon.management_address is None
        finally:
            bad_daemon.stop()
            bad_engine.close()


def test_daemon_stops_cleanly_with_active_sse(tmp_path: Path) -> None:
    ok_cfg = tmp_path / "sse-stop.toml"
    ok_cfg.write_text(
        f"""
state_dir = "{tmp_path / 'state-ok'}"
[[clients]]
name = "runner1"
key = "{RUNNER_KEY}"
role = "runner"
""",
        encoding="utf-8",
    )
    ok_cfg.chmod(0o600)
    engine = PoolEngine(
        ConfigStore.load(ok_cfg), options=PoolOptions(signing_key=SIGN_KEY)
    )
    daemon = CLIProxyDaemon(
        engine, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    daemon.start()
    try:
        reader, _ = _open_sse_reader(daemon, RUNNER_KEY)
        t0 = time.monotonic()
        daemon.stop(timeout=3.0)
        assert time.monotonic() - t0 < 2.5
        reader.join(timeout=3.0)
        assert not reader.is_alive()
    finally:
        daemon.stop()
        engine.close()


def _child_pids_for_executable(parent_pid: int, target_path: str) -> list[int]:
    target_real = os.path.realpath(target_path)
    matches: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            if ppid != parent_pid:
                continue
            argv0 = (entry / "cmdline").read_bytes().split(b"\0", 1)[0].decode("utf-8")
        except (OSError, ValueError, IndexError):
            continue
        if argv0 and (argv0 == target_path or os.path.realpath(argv0) == target_real):
            matches.append(int(entry.name))
    return matches


@pytest.mark.parametrize(
    ("helper_name", "env_var"),
    [
        ("cliproxycli-config-reload", "CLIPROXYCLI_CONFIG_RELOAD_BIN"),
        ("cliproxycli-account-state", "CLIPROXYCLI_ACCOUNT_STATE_BIN"),
    ],
)
def test_cli_exits_nonzero_when_resident_helper_dies(
    tmp_path: Path, helper_name: str, env_var: str
) -> None:
    helper_path = os.environ.get(env_var) or shutil.which(helper_name)
    assert helper_path is not None
    proc, port = _start_cli(tmp_path)
    try:
        _wait_for_port(proc, port)
        pids = _child_pids_for_executable(proc.pid, helper_path)
        assert len(pids) == 1
        os.kill(pids[0], signal.SIGKILL)

        rc = proc.wait(timeout=5.0)
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        assert rc == 1
        assert helper_name in stderr
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()


def test_cli_sigterm_during_startup_logging_exits_cleanly(tmp_path: Path) -> None:
    err_r, err_w = os.pipe()
    pipe_sz = fcntl.fcntl(err_w, getattr(fcntl, "F_SETPIPE_SZ", 1031), 4096)
    os.write(err_w, b"#" * (pipe_sz - 120))
    try:
        proc, _ = _start_cli(tmp_path, output=err_w)
    finally:
        os.close(err_w)

    def _drain() -> None:
        while os.read(err_r, 4096):
            pass

    drainer: threading.Thread | None = None
    try:
        wchan_path = Path(f"/proc/{proc.pid}/wchan")
        deadline = time.monotonic() + 10.0
        blocked = False
        while time.monotonic() < deadline:
            assert proc.poll() is None
            if "pipe_write" in wchan_path.read_text(encoding="utf-8"):
                blocked = True
                break
            time.sleep(0.01)
        assert blocked, "daemon main thread did not block in pipe write"
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.1)
        drainer = threading.Thread(target=_drain, daemon=True)
        drainer.start()
        assert proc.wait(timeout=5.0) == 0
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
        if drainer is not None:
            drainer.join(timeout=3.0)
        os.close(err_r)


def test_daemon_stop_enforces_single_total_timeout_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "bounded-stop.toml"
    cfg_file.write_text(
        f'state_dir = "{tmp_path / "state"}"\n'
        f'[management]\nlisten = "127.0.0.1"\nkey = "{MGMT_KEY}"\n',
        encoding="utf-8",
    )
    cfg_file.chmod(0o600)
    engine = PoolEngine(
        ConfigStore.load(cfg_file), options=PoolOptions(signing_key=SIGN_KEY)
    )
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(port=0, proxy_port=0, management_port=0, start_pool=True),
    )
    daemon.start()
    pool_blocker = threading.Event()
    orig_stop = engine.stop

    def _slow_engine_stop(timeout: float = 5.0) -> None:
        pool_blocker.wait(timeout=timeout)
        orig_stop(timeout=0.1)

    monkeypatch.setattr(engine, "stop", _slow_engine_stop)
    try:
        assert daemon._loop is not None
        ready_count = 0
        all_ready = threading.Event()

        async def _slow_server() -> None:
            nonlocal ready_count
            ready_count += 1
            if ready_count == 2:
                all_ready.set()
            await asyncio.sleep(0.6)

        async def _spawn_two() -> list[asyncio.Task[None]]:
            return [
                asyncio.create_task(_slow_server()),
                asyncio.create_task(_slow_server()),
            ]

        extra = asyncio.run_coroutine_threadsafe(_spawn_two(), daemon._loop).result(
            timeout=2.0
        )
        assert all_ready.wait(timeout=2.0)
        for task in extra:
            daemon._servers.append((daemon._servers[0][0], task))

        t0 = time.monotonic()
        daemon.stop(timeout=1.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
    finally:
        pool_blocker.set()
        monkeypatch.undo()
        daemon.stop(timeout=0.5)
        engine.close(timeout=0.5)


def test_cli_logs_a_missing_config_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CLIPROXYCLI_CONFIG_RELOAD_BIN", str(tmp_path / "missing"))
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f'state_dir = "{tmp_path / "state"}"\n', encoding="utf-8")
    cfg_file.chmod(0o600)
    assert cli_main(["--config", str(cfg_file)]) == 1
    assert "cliproxycli-config-reload" in caplog.text


def test_cli_non_linux_fails_fast(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    with caplog.at_level("ERROR", logger="cliproxycli.daemon.cli"):
        assert cli_main([]) == EXIT_UNSUPPORTED_PLATFORM
    (record,) = [r for r in caplog.records if r.levelname == "ERROR"]
    msg = record.getMessage()
    assert "darwin" in msg and "linux" in msg

    script = (
        f"import sys; sys.path.insert(0, {_SRC_DIR!r})\n"
        "sys.modules['fcntl'] = None\n"
        "sys.modules['pwd'] = None\n"
        "sys.platform = 'win32'\n"
        "from cliproxycli.daemon.cli import main\n"
        "raise SystemExit(main([]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_UNSUPPORTED_PLATFORM, proc.stderr
    assert "win32" in proc.stderr and "linux" in proc.stderr
