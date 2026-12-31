"""Regression tests for chunked SSE, CLI errors, prepare, watch, and exec."""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import resource
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    RenewLoopProbe,
    hook_cfg,
    live_hook_daemon,
    wait_until,
    write_shim,
)
from test_daemon_pool import FakeClock
from test_daemon_server import RUNNER_KEY

from cliproxycli.config import parse_config
from cliproxycli.hook import (
    HookConfig,
    HookError,
    WatchRunner,
    exec_cmd,
    prepare,
    release,
)
from cliproxycli.hook import claude_creds as hook_claude_write
from cliproxycli.hook import main as hook_cli_main
from cliproxycli.hook import protocol as hook_protocol
from cliproxycli.hook import state as hook_state
from cliproxycli.hook import watch as hook_watch
from cliproxycli.hook.claude_locks import claude_lock_dirs
from cliproxycli.hook.container_links import EPHEMERAL_MARKER
from cliproxycli.hook.exec_cmd import run_exec
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_NO_ACCOUNT,
    EXIT_UNSUPPORTED_PLATFORM,
    EXIT_USAGE,
    lease_record_path,
    load_lease_record,
    save_lease_record,
)

_SSE_HEADERS = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: text/event-stream\r\n"
    b"Transfer-Encoding: chunked\r\n\r\n"
)


def _chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"


@contextlib.contextmanager
def _one_shot_sse_server(
    chunks: tuple[bytes, ...] = (),
    *,
    read_request: bool = True,
) -> Generator[tuple[int, threading.Event], None, None]:
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    accepted = threading.Event()
    done = threading.Event()

    def _serve() -> None:
        conn, _ = srv.accept()
        accepted.set()
        try:
            if read_request:
                conn.recv(4096)
            for chunk in chunks:
                conn.sendall(chunk)
            done.wait(timeout=5.0)
        finally:
            conn.close()

    thr = threading.Thread(target=_serve, daemon=True)
    thr.start()
    try:
        yield port, accepted
    finally:
        done.set()
        thr.join(timeout=2.0)
        srv.close()


def _seed_old_claude_account(config_dir: Path) -> None:
    (config_dir / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "accountUuid": "old-u",
                    "emailAddress": "old@example.com",
                    "organizationUuid": "old-o",
                }
            }
        ),
        encoding="utf-8",
    )


def _block_transcript_sync(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path
) -> tuple[threading.Event, threading.Event]:
    in_tx = threading.Event()
    resume_tx = threading.Event()
    orig_tx = hook_claude_write.sync_claude_transcript_identity

    def _slow_tx(path: str, identity: Any) -> int:
        if os.path.realpath(path) == os.path.realpath(str(config_dir)):
            in_tx.set()
            resume_tx.wait(timeout=5.0)
        return orig_tx(path, identity)

    monkeypatch.setattr(hook_claude_write, "sync_claude_transcript_identity", _slow_tx)
    return in_tx, resume_tx


def _start_prepare_until_epoch2(
    cfg: HookConfig, session_id: str
) -> tuple[threading.Thread, dict[str, Any], dict[str, Any]]:
    holder: dict[str, Any] = {}

    def _run() -> None:
        try:
            holder["res"] = prepare(
                cfg, {"v": 1, "session_id": session_id, "provider": "claude"}
            )
        except BaseException as err:
            holder["err"] = err

    thr = threading.Thread(target=_run, daemon=True)
    thr.start()
    rec: dict[str, Any] | None = None

    def _reached_epoch2() -> bool:
        nonlocal rec
        rec = load_lease_record(cfg.containers_root, session_id)
        return rec is not None and rec.get("lease_epoch") == 2

    assert wait_until(_reached_epoch2, timeout_s=5.0)
    assert rec is not None
    return thr, holder, rec


def test_chunked_sse_split_frames_and_zero_terminator() -> None:
    chunks = (
        _SSE_HEADERS,
        _chunk(b": keepalive\r\nevent: credential_update\r\n"),
        _chunk(b'data: {"lease_id":'),
        _chunk(b'"s1",\r\ndata: "ok":true}\r\n\r\n'),
        b"0\r\n\r\n",
    )
    with _one_shot_sse_server(chunks) as (port, _):
        stream = HttpClient(f"http://127.0.0.1:{port}", key="k").open_sse(
            "/v1/leases/events", read_timeout=2.0
        )
        stream.connect()
        got = list(stream.events())
        stream.close()
        assert got == [("credential_update", {"lease_id": "s1", "ok": True})]


def test_silent_sse_stream_raises_after_the_read_timeout() -> None:
    with _one_shot_sse_server((_SSE_HEADERS,)) as (port, _):
        stream = HttpClient(f"http://127.0.0.1:{port}", key="k").open_sse(
            "/v1/leases/events", read_timeout=0.1
        )
        stream.connect()
        with pytest.raises(HttpError, match="SSE read timed out"):
            list(stream.events())
        stream.close()


def test_chunked_sse_cross_thread_close_unblocks_promptly() -> None:
    with _one_shot_sse_server((_SSE_HEADERS,)) as (port, _):
        stream = HttpClient(f"http://127.0.0.1:{port}", key="k").open_sse(
            "/v1/leases/events", read_timeout=10.0
        )
        stream.connect()
        done = threading.Event()

        def _reader() -> None:
            list(stream.events())
            done.set()

        rt = threading.Thread(target=_reader, daemon=True)
        rt.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        stream.close()
        assert done.wait(timeout=1.5)
        assert time.monotonic() - t0 < 1.5
        rt.join(timeout=1.5)


def test_cli_json_errors_and_windows_no_fcntl_import(tmp_path: Path) -> None:
    src_dir = (Path(__file__).resolve().parents[1] / "src").resolve()
    script = (
        f"import io, json, sys; sys.path.insert(0, {str(src_dir)!r})\n"
        "sys.modules['fcntl'] = None\n"
        "sys.platform = 'win32'\n"
        "from cliproxycli.hook.cli import main\n"
        "out, err = io.StringIO(), io.StringIO()\n"
        "rc = main(['prepare'], in_stream=io.StringIO('{}'), "
        "out_stream=out, err_stream=err)\n"
        f"assert rc == {EXIT_UNSUPPORTED_PLATFORM}, (rc, err.getvalue())\n"
        "assert json.loads(err.getvalue())['error'] == 'unsupported_platform'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        corrupt_dir = Path(cfg.containers_root) / "bad-cl" / "claude"
        corrupt_dir.mkdir(parents=True)
        (corrupt_dir / ".claude.json").write_text("{corrupt", encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        rc = hook_cli_main(
            [
                "--url",
                cfg.server_url,
                "--home",
                cfg.host_home,
                "--containers-dir",
                cfg.containers_root,
                "prepare",
            ],
            in_stream=io.StringIO(
                json.dumps({"v": 1, "session_id": "bad-cl", "provider": "claude"})
            ),
            out_stream=out,
            err_stream=err,
            env={"CLIPROXYCLI_KEY": cfg.client_key},
        )
        assert rc == EXIT_DAEMON_ERROR and out.getvalue() == ""
        body = json.loads(err.getvalue())
        assert body["v"] == 1 and body["error"] == "hook_io_error"


def test_prepare_ephemeral_safety_and_full_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "persist-1",
                "provider": "claude",
                "ephemeral": False,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        (cdir / "history.txt").write_text("keep", encoding="utf-8")
        release(cfg, {**p1, "native_session_id": "nat-shared"})

        # Ephemeral prepare reusing persistent session_id never marks/deletes it.
        p_eph = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "persist-1",
                "provider": "claude",
                "ephemeral": True,
            },
        )
        assert not (cdir / EPHEMERAL_MARKER).exists()
        release(cfg, p_eph)
        assert (cdir / "history.txt").is_file()

        # Late failure clears staged Codex creds AND removes local lease record.
        def _boom(*_a: Any, **_kw: Any) -> Any:
            raise OSError("late boom")

        monkeypatch.setattr("cliproxycli.hook.launch.build_mounts_and_env", _boom)
        with pytest.raises(OSError, match="late boom"):
            prepare(cfg, {"v": 1, "session_id": "rb-cx", "provider": "codex"})
        monkeypatch.undo()
        auth_file = Path(cfg.containers_root) / "rb-cx" / "codex" / "auth.json"
        assert not auth_file.exists()
        assert not Path(lease_record_path(cfg.containers_root, "rb-cx")).exists()
        assert eng.active_leases() == []


def test_watch_stale_sync_emits_restart_and_untracks(tmp_path: Path) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(lease_ttl_s=60.0)) as (
        _,
        eng,
        daemon,
    ):
        cfg = hook_cfg(tmp_path, daemon.base_url)

        # Sync status == "stale" emits restart_required and untracks.
        p1 = prepare(cfg, {"v": 1, "session_id": "w-stale", "provider": "claude"})
        eng.revoke_lease("runner1", p1["lease_id"])
        out1 = io.StringIO()
        w1 = WatchRunner(cfg, out_stream=out1, renew_interval_s=0)
        w1.handle_command({"cmd": "track", **p1})
        ev1 = json.loads(out1.getvalue().splitlines()[0])
        assert ev1["event"] == "restart_required" and ev1["reason"] == "lease_stale"
        assert p1["lease_id"] not in w1._tracked


def test_watch_401_config_reload_and_short_ttl_renewal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path / "r1", accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path / "r1", daemon.base_url)
        p4 = prepare(cfg, {"v": 1, "session_id": "w-401", "provider": "claude"})
        out4 = io.StringIO()
        w4 = WatchRunner(cfg, out_stream=out4, initial_backoff_s=0.05)
        w4.handle_command({"cmd": "track", **p4})
        connected = threading.Event()
        orig_sync_all = w4._sync_all_tracked

        def _sync_and_signal() -> None:
            orig_sync_all()
            connected.set()

        with patch.object(w4, "_sync_all_tracked", _sync_and_signal):
            w4.start()
            try:
                assert connected.wait(timeout=10.0)
                new_cfg = parse_config(
                    {
                        "state_dir": str(tmp_path / "r1" / "state"),
                        "probe_s": 0,
                        "clients": [
                            {
                                "name": "other",
                                "key": "other-client-key-0123456789",
                                "role": "runner",
                            }
                        ],
                        "accounts": accounts,
                    }
                )
                eng.reload(new_cfg)
                assert wait_until(lambda: bool(out4.getvalue().strip()), timeout_s=10.0)
                ev4 = json.loads(out4.getvalue().splitlines()[0])
                assert ev4["event"] == "restart_required"
                assert ev4["reason"] == "client_revoked"
            finally:
                w4.stop()
    _assert_short_ttl_renewal(tmp_path / "r2", monkeypatch)


def _assert_short_ttl_renewal(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(base / "cl-2")}]
    clock = FakeClock(time.time())
    with (
        live_hook_daemon(
            base, accounts, HookDaemonSpec(lease_ttl_s=5.0, clock=clock)
        ) as (_, eng2, d2),
        monkeypatch.context() as mp,
    ):
        mp.setattr(time, "time", clock)
        mp.setattr(hook_watch, "_monotonic", clock)
        cfg2 = hook_cfg(base, d2.base_url)
        p_ttl = prepare(cfg2, {"v": 1, "session_id": "short-ttl", "provider": "claude"})
        rec_before = load_lease_record(cfg2.containers_root, p_ttl["lease_id"])
        assert rec_before is not None
        w_ttl = WatchRunner(cfg2, out_stream=io.StringIO(), renew_interval_s=300.0)
        probe = RenewLoopProbe(w_ttl)
        w_ttl.handle_command({"cmd": "track", **p_ttl})
        connected = threading.Event()
        orig_sync_all = w_ttl._sync_all_tracked

        def _sync_and_signal() -> None:
            orig_sync_all()
            connected.set()

        with patch.object(w_ttl, "_sync_all_tracked", _sync_and_signal):
            w_ttl.start()
            try:
                assert connected.wait(timeout=15.0)
                assert probe.cycle(1)
                assert 0.2 <= probe.waits[-1] <= 3.0
                clock.advance(3.0)
                w_ttl._renew_wake.set()

                def _renewed() -> bool:
                    rec_after = load_lease_record(
                        cfg2.containers_root, p_ttl["lease_id"]
                    )
                    return bool(
                        rec_after
                        and rec_after["expires_at"] >= rec_before["expires_at"] + 1.5
                    )

                assert wait_until(_renewed, timeout_s=12.0)
                assert len(eng2.active_leases()) == 1
            finally:
                w_ttl.stop()


def test_exec_relative_cwd_scope_and_renewal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    allowed_dir = tmp_path / "allowed" / "sub"
    allowed_dir.mkdir(parents=True)
    accounts = [
        {
            "id": "cx-1",
            "provider": "codex",
            "home": str(tmp_path / "cx-1"),
            "allowed_cwd_prefixes": [str(tmp_path / "allowed")],
        }
    ]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        eng,
        daemon,
    ):
        home = tmp_path / "exec-h"
        home.mkdir()
        fake_bin = tmp_path / "bin"
        renewed = tmp_path / "renewed"
        write_shim(
            fake_bin / "codex",
            "import pathlib, sys, time\n"
            "end = time.monotonic() + 60\n"
            f"while not pathlib.Path({str(renewed)!r}).exists():\n"
            "    if time.monotonic() > end:\n"
            "        sys.exit(1)\n"
            "    time.sleep(0.02)\n",
        )
        sync_calls = 0
        orig_sync = eng.sync

        def _counting_sync(*args: Any, **kwargs: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            if sync_calls >= 4:
                renewed.touch()
            return orig_sync(*args, **kwargs)

        monkeypatch.setattr(eng, "sync", _counting_sync)
        monkeypatch.setattr(
            exec_cmd, "WatchRunner", partial(WatchRunner, renew_interval_s=0.05)
        )
        monkeypatch.chdir(tmp_path / "allowed")
        hcfg = HookConfig(
            daemon.base_url, RUNNER_KEY, str(home / ".agent-containers"), str(home)
        )
        rc = run_exec(
            hcfg,
            ["--cwd", "sub", "--", "codex"],
            {"HOME": str(home), "PATH": str(fake_bin)},
        )
        assert rc == 0 and eng.active_leases() == []


def test_prepare_conflict_does_not_revoke_reused_running_session(
    tmp_path: Path,
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p_base = prepare(cfg, {"v": 1, "session_id": "base-b", "provider": "claude"})
        release(cfg, {**p_base, "native_session_id": "nat-b"})
        p_a = prepare(cfg, {"v": 1, "session_id": "sess-a", "provider": "claude"})
        p_b = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "sess-b",
                "provider": "claude",
                "resume_id": "nat-b",
            },
        )
        with pytest.raises(HookError) as conflict:
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "sess-a",
                    "provider": "claude",
                    "resume_id": "nat-b",
                },
            )
        assert conflict.value.exit_code == EXIT_USAGE
        assert conflict.value.error == "container_in_use"
        active = {(ls.lease_id, ls.lease_epoch) for ls in eng.active_leases()}
        assert (p_a["lease_id"], p_a["lease_epoch"]) in active
        assert (p_b["lease_id"], p_b["lease_epoch"]) in active


def test_watch_stop_cancels_stalled_sse_handshake_despite_long_timeout(
    tmp_path: Path,
) -> None:
    with _one_shot_sse_server((), read_request=False) as (port, accepted):
        home = tmp_path / "h"
        home.mkdir()
        cfg = HookConfig(
            f"http://127.0.0.1:{port}",
            RUNNER_KEY,
            str(home / ".agent-containers"),
            str(home),
            timeout_s=3600.0,
        )
        runner = WatchRunner(cfg, out_stream=io.StringIO(), renew_interval_s=0)
        runner.start()
        assert accepted.wait(timeout=2.0)
        sse_thr = runner._thread
        t0 = time.monotonic()
        runner.stop(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert sse_thr is not None and not sse_thr.is_alive()


def test_sse_connect_gives_each_resolved_address_its_own_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _one_shot_sse_server((_SSE_HEADERS + b"0\r\n\r\n",)) as (port, _):
        orig_getaddrinfo = socket.getaddrinfo
        real_infos = orig_getaddrinfo("127.0.0.1", port, 0, socket.SOCK_STREAM)
        fake_first = (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.1", port))
        orig_connect_ex = socket.socket.connect_ex

        def _fake_connect_ex(sock: socket.socket, addr: Any) -> int:
            if addr == ("192.0.2.1", port):
                time.sleep(0.15)
                return 115
            return orig_connect_ex(sock, addr)

        monkeypatch.setattr(
            socket, "getaddrinfo", lambda *_a, **_kw: [fake_first, *real_infos]
        )
        monkeypatch.setattr(socket.socket, "connect_ex", _fake_connect_ex)
        stream = HttpClient(
            f"http://127.0.0.1:{port}", key="k", timeout_s=0.1
        ).open_sse("/v1/leases/events", read_timeout=2.0)
        stream.connect()
        assert list(stream.events()) == []
        stream.close()


def test_sse_connect_handles_high_fd_above_select_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 1100
    raised = False
    if soft < target:
        if hard != resource.RLIM_INFINITY and hard < target:
            pytest.skip("RLIMIT_NOFILE hard limit below 1100")
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        raised = True
    orig_connect_ex = socket.socket.connect_ex

    def _force_poll_connect_ex(sock: socket.socket, addr: Any) -> int:
        rc = orig_connect_ex(sock, addr)
        return errno.EINPROGRESS if rc == 0 else rc

    fds: list[int] = []
    try:
        with _one_shot_sse_server((_SSE_HEADERS + b"0\r\n\r\n",)) as (port, _):
            while not fds or fds[-1] < 1024:
                fds.append(os.open(os.devnull, os.O_RDONLY))
            monkeypatch.setattr(socket.socket, "connect_ex", _force_poll_connect_ex)
            stream = HttpClient(
                f"http://127.0.0.1:{port}", key="k", timeout_s=2.0
            ).open_sse("/v1/leases/events", read_timeout=2.0)
            stream.connect()
            try:
                assert stream._sock is not None and stream._sock.fileno() >= 1024
                assert list(stream.events()) == []
            finally:
                stream.close()
    finally:
        for fd in fds:
            os.close(fd)
        if raised:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_prepare_skips_busy_alternate_without_blocking_free_primary(
    tmp_path: Path,
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p_cl = prepare(cfg, {"v": 1, "session_id": "shared-a", "provider": "claude"})
        release(cfg, {**p_cl, "native_session_id": "nat-cl"})
        p_other = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "other-res",
                "provider": "claude",
                "resume_id": "nat-cl",
            },
        )
        p_cx = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "shared-a",
                "provider": "codex",
                "alternate_providers": ["claude"],
            },
        )
        assert p_cx["provider"] == "codex"
        release(cfg, p_cx)

        p_fallback = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "shared-a",
                "provider": "claude",
                "alternate_providers": ["codex"],
            },
        )
        assert p_fallback["provider"] == "codex"
        release(cfg, {**p_fallback, "native_session_id": "nat-cx"})
        p_other_cx = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "other-cx",
                "provider": "codex",
                "resume_id": "nat-cx",
            },
        )

        leases_before = len(eng.active_leases())
        with pytest.raises(HookError) as both_busy:
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "shared-a",
                    "provider": "claude",
                    "alternate_providers": ["codex"],
                },
            )
        assert both_busy.value.exit_code == EXIT_USAGE
        assert both_busy.value.error == "container_in_use"
        assert len(eng.active_leases()) == leases_before
        release(cfg, p_other_cx)
        release(cfg, p_other)


def test_claude_prepare_releases_leases_lock_during_wait_and_transcripts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "cl-2")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        first = prepare(cfg, {"v": 1, "session_id": "sess-a", "provider": "claude"})
        release(cfg, first)
        config_dir = Path(first["host_config_dir"])
        _seed_old_claude_account(config_dir)
        lock_dir = Path(claude_lock_dirs(str(config_dir))[0][0])
        lock_dir.mkdir(parents=True)

        in_transcript, resume_transcript = _block_transcript_sync(
            monkeypatch, config_dir
        )
        thr, holder, _ = _start_prepare_until_epoch2(cfg, "sess-a")
        assert thr.is_alive()

        other = prepare(cfg, {"v": 1, "session_id": "sess-b", "provider": "claude"})
        release(cfg, other)
        lock_dir.rmdir()

        assert in_transcript.wait(timeout=5.0)
        other2 = prepare(cfg, {"v": 1, "session_id": "sess-c", "provider": "claude"})
        release(cfg, other2)
        resume_transcript.set()
        thr.join(timeout=5.0)
        assert "err" not in holder and holder["res"]["lease_epoch"] == 2
        release(cfg, holder["res"])


def test_claude_prepare_rejects_lease_expired_during_lock_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        first = prepare(cfg, {"v": 1, "session_id": "sess-exp", "provider": "claude"})
        release(cfg, first)
        config_dir = Path(first["host_config_dir"])
        cred_file = config_dir / ".credentials.json"
        lock_dir = Path(claude_lock_dirs(str(config_dir))[0][0])
        lock_dir.mkdir(parents=True)

        writes: list[str] = []
        orig_write = hook_claude_write.write_claude_files

        def _spy_write(*args: Any, **kwargs: Any) -> Any:
            writes.append("called")
            return orig_write(*args, **kwargs)

        monkeypatch.setattr(hook_claude_write, "write_claude_files", _spy_write)
        thr, holder, rec = _start_prepare_until_epoch2(cfg, "sess-exp")
        rec["local_expires_at"] = time.time() - 60.0
        rec["expires_at"] = time.time() - 60.0
        save_lease_record(cfg.containers_root, "sess-exp", rec)
        lock_dir.rmdir()
        thr.join(timeout=5.0)
        assert isinstance(holder.get("err"), HookError)
        assert holder["err"].error == "lease_superseded"
        assert writes == [] and not cred_file.exists()
        assert eng.active_leases() == []


def test_prepare_preserves_alternate_fallback_order_when_primary_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
        {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p_cl = prepare(cfg, {"v": 1, "session_id": "ord-a", "provider": "claude"})
        release(cfg, {**p_cl, "native_session_id": "nat-ord"})
        p_other = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "ord-holder",
                "provider": "claude",
                "resume_id": "nat-ord",
            },
        )
        p_first = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "ord-a",
                "provider": "claude",
                "alternate_providers": ["codex", "agy"],
            },
        )
        assert p_first["provider"] == "codex"
        release(cfg, p_first)

        eng.reload(
            parse_config(
                {
                    "state_dir": str(tmp_path / "state"),
                    "probe_s": 0,
                    "clients": [
                        {"name": "runner1", "key": RUNNER_KEY, "role": "runner"}
                    ],
                    "accounts": [
                        {
                            "id": "cl-1",
                            "provider": "claude",
                            "home": str(tmp_path / "cl-1"),
                        },
                        {
                            "id": "ag-1",
                            "provider": "agy",
                            "home": str(tmp_path / "ag-1"),
                        },
                    ],
                }
            )
        )
        p_second = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "ord-a",
                "provider": "claude",
                "alternate_providers": ["codex", "agy"],
            },
        )
        assert p_second["provider"] == "agy"
        release(cfg, p_second)

        def _fake_no_account(_cfg: Any, body: dict[str, Any]) -> dict[str, Any]:
            details = (
                {"reason": "all_cooldown", "retry_after_s": 60.0}
                if body["provider"] == "codex"
                else {"reason": "no_scoped_account", "retry_after_s": None}
            )
            raise HookError(EXIT_NO_ACCOUNT, "no_available_account", details)

        with monkeypatch.context() as m:
            m.setattr(hook_protocol, "_acquire_from_daemon", _fake_no_account)
            with pytest.raises(HookError) as combined:
                prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": "ord-a",
                        "provider": "claude",
                        "alternate_providers": ["codex", "agy"],
                    },
                )
        assert combined.value.exit_code == EXIT_NO_ACCOUNT
        assert combined.value.details == {
            "reason": "all_cooldown",
            "retry_after_s": 60.0,
        }

        newer: list[dict[str, Any]] = []
        orig_acq = hook_protocol._acquire_from_daemon

        def _interleave_newer(cfg_in: Any, body: dict[str, Any]) -> dict[str, Any]:
            try:
                return orig_acq(cfg_in, body)
            except HookError:
                if body["provider"] == "codex" and not newer:
                    newer.append(
                        prepare(
                            cfg_in,
                            {"v": 1, "session_id": "ord-a", "provider": "agy"},
                        )
                    )
                raise

        with monkeypatch.context() as m:
            m.setattr(hook_protocol, "_acquire_from_daemon", _interleave_newer)
            with pytest.raises(HookError) as stale:
                prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": "ord-a",
                        "provider": "claude",
                        "alternate_providers": ["codex", "agy"],
                    },
                )
        assert stale.value.exit_code == EXIT_NO_ACCOUNT
        assert stale.value.details["reason"] is None
        assert len(newer) == 1
        active_ord = [ls for ls in eng.active_leases() if ls.lease_id == "ord-a"]
        assert len(active_ord) == 1
        assert active_ord[0].lease_epoch == newer[0]["lease_epoch"]
        release(cfg, newer[0])
        release(cfg, p_other)


def test_exec_agy_bwrap_resolves_symlinked_home_mount_destinations(
    tmp_path: Path,
) -> None:
    accounts = [{"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        real_home = tmp_path / "real-home"
        real_home.mkdir()
        link_home = tmp_path / "link-home"
        link_home.symlink_to(real_home)
        fake_bin = tmp_path / "bin"
        capture = tmp_path / "bwrap.json"
        write_shim(
            fake_bin / "bwrap",
            "import json, os, sys\n"
            f"open({str(capture)!r}, 'w', encoding='utf-8').write("
            "json.dumps({'argv': sys.argv[1:], 'home': os.environ.get('HOME')}))\n",
        )
        cfg = HookConfig(
            daemon.base_url,
            RUNNER_KEY,
            str(link_home / ".agent-containers"),
            str(link_home),
        )
        rc = run_exec(
            cfg,
            ["--provider", "agy", "--", "agy", "-p", "hi"],
            {"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        )
        assert rc == 0
        seen = json.loads(capture.read_text("utf-8"))
        assert seen["home"] == str(link_home)
        bi = seen["argv"].index("--bind")
        assert seen["argv"][bi + 2] == str(real_home / ".gemini")


def test_claude_write_retries_contention_independently_of_wait_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p1 = prepare(cfg, {"v": 1, "session_id": "retry-cap", "provider": "claude"})
        rec = load_lease_record(cfg.containers_root, p1["lease_id"])
        assert rec is not None
        owner = hook_state.LeaseOwner(
            p1["lease_id"], p1["lease_epoch"], rec["lease_token"]
        )
        ids: dict[str, str] = {
            "claude_user_id": "a" * 64,
            "claude_machine_id": "b" * 64,
        }
        orig_try = hook_claude_write.try_leases_lock
        now_t = [0.0]
        misses = [15]

        def _flaky_try(root: str) -> Any:
            if misses[0] > 0:
                misses[0] -= 1
                now_t[0] += 0.05
                return contextlib.nullcontext(None)
            return orig_try(root)

        orig_locks = hook_claude_write.ClaudeCredLocks

        @contextlib.contextmanager
        def _slow_locks(path: str) -> Any:
            now_t[0] += 10.0
            with orig_locks(path) as check:
                yield check

        spec = hook_claude_write.ClaudeWrite(
            {"credentials": {"accessToken": "retried-ok"}}, ids
        )
        with monkeypatch.context() as mp:
            mp.setattr(hook_claude_write.time, "monotonic", lambda: now_t[0])
            mp.setattr(hook_claude_write, "try_leases_lock", _flaky_try)
            mp.setattr(hook_claude_write, "ClaudeCredLocks", _slow_locks)
            assert hook_claude_write.write_claude_leased(
                cfg.containers_root, owner, spec
            )
            assert misses[0] == 0

            mp.setattr(hook_claude_write, "ClaudeCredLocks", orig_locks)
            misses[0] = 1000
            with pytest.raises(TimeoutError, match="leases lock"):
                hook_claude_write.write_claude_leased(cfg.containers_root, owner, spec)
        release(cfg, p1)
