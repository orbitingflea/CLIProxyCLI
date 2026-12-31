"""Regression tests for CLI args, exec WatchRunner lifecycle, watch, and imports."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    RenewLoopProbe,
    hook_cfg,
    live_hook_daemon,
    start_sync_stub,
    wait_until,
    write_shim,
)
from test_daemon_pool import FakeClock
from test_daemon_server import RUNNER_KEY

from cliproxycli.config import parse_config
from cliproxycli.hook import exec_cmd
from cliproxycli.hook import watch as hook_watch
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.exec_cmd import run_exec
from cliproxycli.hook.http_client import parse_base_url
from cliproxycli.hook.state import EXIT_USAGE
from cliproxycli.hook.watch import WatchRunner


@pytest.mark.parametrize(
    ("sub", "extra"),
    [
        ("prepare", ["--url", "http://127.0.0.1:8731"]),
        ("prepare", ["--help"]),
        ("prepare", ["--key=top-secret-value"]),
        ("release", ["--unknown"]),
        ("watch", ["--containers-dir", "/tmp/other"]),
        ("watch", ["positional"]),
    ],
)
def test_cli_rejects_extra_args_for_prepare_release_and_watch(
    sub: str, extra: list[str]
) -> None:
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        [sub, *extra],
        in_stream=io.StringIO("{}"),
        out_stream=out,
        err_stream=err,
        env={"CLIPROXYCLI_KEY": "k"},
    )
    assert rc == EXIT_USAGE
    assert out.getvalue() == ""
    payload = json.loads(err.getvalue())
    assert payload["error"] == "unexpected_argument"
    assert payload["subcommand"] == sub
    assert "arg" not in payload
    assert "top-secret-value" not in err.getvalue()

    for bad_args in (
        ["--key=top-secret-value", "prepare"],
        ["--key", "top-secret-value", "prepare"],
    ):
        out2, err2 = io.StringIO(), io.StringIO()
        rc2 = hook_cli_main(
            bad_args,
            in_stream=io.StringIO("{}"),
            out_stream=out2,
            err_stream=err2,
        )
        assert rc2 == EXIT_USAGE
        assert "top-secret-value" not in err2.getvalue()
        assert json.loads(err2.getvalue()) == {
            "v": 1,
            "error": "unknown_flag",
            "flag": "--key",
        }


def test_exec_preserves_cwd_scope_across_daemon_restart(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    sub = allowed / "work"
    sub.mkdir(parents=True)
    accounts = [
        {
            "id": "cx-1",
            "provider": "codex",
            "home": str(tmp_path / "cx-1"),
            "allowed_cwd_prefixes": [str(allowed)],
        }
    ]
    spec = HookDaemonSpec(lease_ttl_s=60.0, use_fake_clock=False)
    started_flag, stop_flag, fake_bin = (
        tmp_path / "started",
        tmp_path / "stop",
        tmp_path / "bin",
    )
    write_shim(
        fake_bin / "codex",
        "import pathlib, time\n"
        f"pathlib.Path({str(started_flag)!r}).write_text('ok')\n"
        f"while not pathlib.Path({str(stop_flag)!r}).exists():\n"
        "    time.sleep(0.02)\n",
    )
    observed: dict[str, Any] = {}
    with contextlib.ExitStack() as stack:
        _, eng1, daemon1 = stack.enter_context(
            live_hook_daemon(tmp_path / "d1", accounts, spec)
        )
        port = parse_base_url(daemon1.base_url)[1]
        hcfg = hook_cfg(tmp_path, daemon1.base_url)

        def _restart_daemon() -> None:
            try:
                assert wait_until(started_flag.exists)
                daemon1.stop()
                eng1.close()
                _, eng2, _ = stack.enter_context(
                    live_hook_daemon(
                        tmp_path / "d1",
                        accounts,
                        HookDaemonSpec(
                            lease_ttl_s=60.0, port=port, use_fake_clock=False
                        ),
                    )
                )
                assert wait_until(lambda: bool(eng2.active_leases()))
                lease = eng2.active_leases()[0]
                observed.update(
                    {
                        "count": len(eng2.active_leases()),
                        "cwd": lease.cwd,
                        "model": lease.model,
                        "eng2": eng2,
                    }
                )
            except BaseException as exc:
                observed["error"] = exc
            finally:
                stop_flag.write_text("go", encoding="utf-8")

        thr = threading.Thread(target=_restart_daemon)
        try:
            thr.start()
            rc = run_exec(
                hcfg,
                ["--cwd", str(sub), "--model", "gpt-5", "--", "codex"],
                {"HOME": hcfg.host_home, "PATH": str(fake_bin)},
            )
            thr.join(timeout=15.0)
            assert "error" not in observed, observed.get("error")
            assert rc == 0
            eng2 = observed.pop("eng2")
            assert observed == {
                "count": 1,
                "cwd": str(sub),
                "model": "gpt-5",
            }
            assert eng2.active_leases() == []
        finally:
            stop_flag.write_text("go", encoding="utf-8")
            thr.join(timeout=15.0)


def test_watch_renew_transient_error_and_non_200_backoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    retried = threading.Event()

    def _flaky(_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        retried.set()
        return 200, {
            "results": [
                {
                    "status": "ok",
                    "lease_id": "s-short",
                    "lease_epoch": 1,
                    "expires_at": time.time() + 60.0,
                }
            ]
        }

    stub = start_sync_stub(_flaky, emit_connected=False)
    try:
        clock = FakeClock(time.time())
        with monkeypatch.context() as mp:
            mp.setattr(time, "time", clock)
            mp.setattr(hook_watch, "_monotonic", clock)
            cfg = hook_cfg(tmp_path / "t1", stub.base_url)
            w = WatchRunner(cfg, out_stream=io.StringIO(), renew_interval_s=300.0)
            probe = RenewLoopProbe(w)
            orig_req = w._client.request_json
            failed_once = False

            def _req_with_oserror(*args: Any, **kwargs: Any) -> Any:
                nonlocal failed_once
                if not failed_once:
                    failed_once = True
                    raise OSError("transient disconnect")
                return orig_req(*args, **kwargs)

            mp.setattr(w._client, "request_json", _req_with_oserror)
            expiry = clock() + 0.6
            w.handle_command(
                {
                    "cmd": "track",
                    "lease_id": "s-short",
                    "lease_epoch": 1,
                    "provider": "claude",
                    "host_config_dir": str(tmp_path / "c1"),
                    "lease_token": "tok-1",
                    "expires_at": expiry,
                }
            )
            scheduled = w._tracked["s-short"].next_renew_at
            assert failed_once and scheduled is not None
            assert clock() < scheduled < expiry
            w.start()
            try:
                assert probe.wait_parked(1)
                assert probe.waits[0] <= 0.6
                clock.advance(0.4)
                assert clock() < expiry
                w._renew_wake.set()
                assert retried.wait(timeout=10.0)
            finally:
                w.stop()
    finally:
        stub.close()
    _assert_non_200_backoff(monkeypatch, tmp_path)


def _assert_non_200_backoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    clock = FakeClock(time.time())
    stub500 = start_sync_stub(
        lambda _body: (500, {"error": "down"}),
        emit_connected=False,
    )
    try:
        with monkeypatch.context() as mp:
            mp.setattr(time, "time", clock)
            mp.setattr(hook_watch, "_monotonic", clock)
            cfg2 = hook_cfg(tmp_path / "t2", stub500.base_url)
            w2 = WatchRunner(cfg2, out_stream=io.StringIO(), renew_interval_s=300.0)
            probe2 = RenewLoopProbe(w2)
            w2.handle_command(
                {
                    "cmd": "track",
                    "lease_id": "s-exp",
                    "lease_epoch": 1,
                    "provider": "claude",
                    "host_config_dir": str(tmp_path / "c2"),
                    "lease_token": "tok-2",
                    "expires_at": clock() - 5.0,
                }
            )
            w2.start()
            try:
                assert stub500.wait_sse_hits(1)
                assert len(stub500.calls) == 1
                assert probe2.cycle(2)
                assert len(stub500.calls) == 1

                clock.advance(5.0)
                w2._renew_wake.set()
                assert stub500.wait_sync_calls(2)
                assert probe2.cycle(2)
                assert len(stub500.calls) == 2
                assert min(probe2.waits) == pytest.approx(5.0)
            finally:
                w2.stop()
    finally:
        stub500.close()


def test_exec_stops_renewing_after_restart_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        eng,
        daemon,
    ):
        sync_calls = 0
        orig_sync = eng.sync

        def _counting_sync(*args: Any, **kwargs: Any) -> Any:
            nonlocal sync_calls
            sync_calls += 1
            return orig_sync(*args, **kwargs)

        probes: list[tuple[WatchRunner, RenewLoopProbe]] = []

        def _probed_watch(*args: Any, **kwargs: Any) -> WatchRunner:
            kwargs.setdefault("renew_interval_s", 0.05)
            runner = WatchRunner(*args, **kwargs)
            probes.append((runner, RenewLoopProbe(runner)))
            return runner

        monkeypatch.setattr(eng, "sync", _counting_sync)
        monkeypatch.setattr(exec_cmd, "WatchRunner", _probed_watch)
        started, stop_flag, fake_bin = (
            tmp_path / "started",
            tmp_path / "stop",
            tmp_path / "bin",
        )
        write_shim(
            fake_bin / "claude",
            "import pathlib, time\n"
            f"pathlib.Path({str(started)!r}).write_text('ok')\n"
            f"while not pathlib.Path({str(stop_flag)!r}).exists():\n"
            "    time.sleep(0.02)\n",
        )
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        err = io.StringIO()
        obs: dict[str, Any] = {}

        def _remove_account_and_observe() -> None:
            try:
                assert wait_until(
                    lambda: (
                        started.exists()
                        and daemon.hub.stream_count() >= 1
                        and sync_calls >= 3
                    )
                )
                eng.reload(
                    parse_config(
                        {
                            "state_dir": str(tmp_path / "state"),
                            "probe_s": 0,
                            "lease_ttl_s": 3600.0,
                            "clients": [
                                {"name": "runner1", "key": RUNNER_KEY, "role": "runner"}
                            ],
                            "accounts": [],
                        }
                    )
                )
                assert wait_until(lambda: "restart_required" in err.getvalue())
                runner, probe = probes[0]
                assert wait_until(
                    lambda: all(
                        entry.next_renew_at is None
                        for entry in runner._tracked.values()
                    )
                )
                assert probe.cycle(1)
                calls_after_notice = sync_calls
                assert probe.cycle(2)
                obs["extra_syncs"] = sync_calls - calls_after_notice
            except BaseException as exc:
                obs["error"] = exc
            finally:
                stop_flag.write_text("go", encoding="utf-8")

        thr = threading.Thread(target=_remove_account_and_observe)
        try:
            thr.start()
            rc = run_exec(
                hcfg,
                ["--", "claude"],
                {"HOME": hcfg.host_home, "PATH": str(fake_bin)},
                err_stream=err,
            )
            thr.join(timeout=15.0)
            assert "error" not in obs, obs.get("error")
            assert rc == 0
            assert obs["extra_syncs"] == 0 and eng.active_leases() == []
        finally:
            stop_flag.write_text("go", encoding="utf-8")
            thr.join(timeout=15.0)
