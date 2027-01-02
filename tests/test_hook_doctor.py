"""Unit and end-to-end tests for `cliproxycli-hook doctor` and config diagnostics."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _hook_helpers import HookDaemonSpec, hook_cfg, live_hook_daemon, write_shim
from test_daemon_server import RUNNER_KEY, USAGE_KEY

from cliproxycli.config import parse_config
from cliproxycli.daemon.codec import UsageResponseMeta, format_usage_statuses
from cliproxycli.daemon.types import AccountRuntimeStatus
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.doctor import format_doctor_human, run_doctor
from cliproxycli.hook.forwarder import listeners as forwarder_listeners
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.state import (
    EXIT_USAGE,
    HookError,
    resolve_hook_config,
    save_lease_record,
)
from cliproxycli.hook.terminal import BASHRC_SOURCE_LINE
from cliproxycli.model import AccountSpec, QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import AccountMeta

_SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _free_contiguous_ports(count: int = 3) -> int:
    for _ in range(50):
        base = _free_port()
        if base > 65535 - count:
            continue
        socks: list[socket.socket] = []
        try:
            for offset in range(count):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("127.0.0.1", base + offset))
                socks.append(s)
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("could not find contiguous free loopback ports")


def _by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in report["checks"]}


def test_hook_config_fails_loud_on_malformed_or_explicit_missing(
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"

    hook_json.write_text('{"key": "top-secret-key", broken}', encoding="utf-8")
    hook_json.chmod(0o600)
    with pytest.raises(HookError) as err:
        resolve_hook_config({"home": str(tmp_path)}, env={})
    assert (err.value.exit_code, err.value.error) == (EXIT_USAGE, "invalid_hook_config")
    assert err.value.details["path"] == str(hook_json)
    assert "top-secret-key" not in json.dumps(err.value.to_payload())

    hook_json.write_text("[]", encoding="utf-8")
    with pytest.raises(HookError) as arr_err:
        resolve_hook_config({"home": str(tmp_path)}, env={})
    assert arr_err.value.error == "invalid_hook_config"
    assert "JSON object" in arr_err.value.details["detail"]

    missing_explicit = tmp_path / "custom-hook.json"
    with pytest.raises(HookError) as miss_err:
        resolve_hook_config(
            {"home": str(tmp_path)},
            env={"CLIPROXYCLI_HOOK_CONFIG": str(missing_explicit)},
        )
    assert (miss_err.value.exit_code, miss_err.value.error) == (
        EXIT_USAGE,
        "hook_config_not_found",
    )
    assert miss_err.value.details["path"] == str(missing_explicit)

    hook_json.unlink()
    hook_json.mkdir()
    with pytest.raises(HookError) as dir_err:
        resolve_hook_config({"home": str(tmp_path)}, env={})
    assert dir_err.value.error == "hook_config_unreadable"

    hook_json.rmdir()
    hook_json.symlink_to(tmp_path / "missing-target.json")
    with pytest.raises(HookError) as sym_err:
        resolve_hook_config({"home": str(tmp_path)}, env={})
    assert sym_err.value.error == "hook_config_not_found"

    bad_key = tmp_path / "bad.key"
    bad_key.write_bytes(b"\xff\xfe")
    bad_key.chmod(0o600)
    with pytest.raises(HookError) as key_err:
        resolve_hook_config(
            {"home": str(tmp_path / "no-file-home"), "key_file": str(bad_key)},
            env={},
        )
    assert key_err.value.error == "key_file_unreadable"

    fresh_home = tmp_path / "no-file-home"
    fresh_home.mkdir()
    cfg = resolve_hook_config(
        {"home": str(fresh_home)}, env={"CLIPROXYCLI_KEY": "env-only-key"}
    )
    assert cfg.client_key == "env-only-key"


def test_doctor_end_to_end_healthy_daemon_read_only_and_secret_free(
    tmp_path: Path,
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
        {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
    ]
    spec = HookDaemonSpec(use_fake_clock=False, refresh=("cl-1", "cx-1", "ag-1"))
    home = tmp_path / "client-home"
    home.mkdir()
    fake_bin = tmp_path / "bin"
    for tool in ("claude", "codex", "agy", "bwrap"):
        write_shim(fake_bin / tool, "pass\n")
    cfg_dir = home / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    containers_dir = home / ".agent-containers"

    with live_hook_daemon(tmp_path / "d", accounts, spec) as (_, _, daemon):
        assert daemon.proxy_address is not None
        px_host, px_port = daemon.proxy_address
        hook_json = cfg_dir / "hook.json"
        hook_json.write_text(
            json.dumps(
                {
                    "url": daemon.base_url,
                    "proxy_url": f"http://{px_host}:{px_port}",
                    "key": RUNNER_KEY,
                }
            ),
            encoding="utf-8",
        )
        hook_json.chmod(0o600)

        out, err = io.StringIO(), io.StringIO()
        rc = hook_cli_main(
            ["--home", str(home), "doctor"],
            in_stream=io.StringIO(),
            out_stream=out,
            err_stream=err,
            env={"HOME": str(home), "PATH": str(fake_bin)},
        )
        assert rc == 0
        assert err.getvalue() == ""
        raw_json = out.getvalue()
        assert RUNNER_KEY not in raw_json
        assert "@example.com" not in raw_json
        assert not containers_dir.exists()

        report = json.loads(raw_json)
        assert report["v"] == 1
        assert report["ok"] is True
        assert report["offline"] is False
        checks = _by_name(report)
        assert checks["config"]["status"] == "ok"
        assert checks["config"]["key_source"] == "hook.json:key"
        assert checks["daemon"]["status"] == "ok"
        for prov in ("claude", "codex", "agy"):
            assert checks["daemon"]["accounts_by_provider"][prov]["total"] == 1
            assert checks["daemon"]["accounts_by_provider"][prov]["healthy"] == 1
        assert checks["proxy_ca"]["status"] == "ok"
        assert checks["proxy_ca"]["bytes"] > 100
        assert checks["proxy"]["status"] == "ok"
        assert checks["proxy"]["mode"] == "direct"
        assert checks["binaries"]["status"] == "ok"
        assert checks["containers"]["status"] == "ok"
        assert checks["containers"]["exists"] is False
        assert checks["templates"]["status"] == "ok"
        assert checks["terminal"]["status"] == "skip"

        human_out, human_err = io.StringIO(), io.StringIO()
        assert (
            hook_cli_main(
                ["--home", str(home), "doctor", "--human"],
                in_stream=io.StringIO(),
                out_stream=human_out,
                err_stream=human_err,
                env={"HOME": str(home), "PATH": str(fake_bin)},
            )
            == 0
        )
        text = human_out.getvalue()
        assert human_err.getvalue() == ""
        assert "cliproxycli-hook doctor: OK" in text and "[OK]" in text
        assert RUNNER_KEY not in text and "@example.com" not in text


def test_doctor_local_forwarder_live_and_unreachable(tmp_path: Path) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    spec = HookDaemonSpec(use_fake_clock=False, refresh=("cl-1",))
    home = tmp_path / "home"
    home.mkdir()

    with live_hook_daemon(tmp_path / "d", accounts, spec) as (_, _, daemon):
        base_port = _free_contiguous_ports(3)
        dead_base = _free_contiguous_ports(3)
        while abs(dead_base - base_port) < 3:
            dead_base = _free_contiguous_ports(3)
        assert daemon.proxy_address is not None
        ready = threading.Event()
        stop_loop: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

        def _run_fwd() -> None:
            async def _main() -> None:
                stop = asyncio.Event()
                stop_loop.append((asyncio.get_running_loop(), stop))
                async with forwarder_listeners(daemon.proxy_address, base_port):
                    ready.set()
                    await stop.wait()

            asyncio.run(_main())

        thr = threading.Thread(target=_run_fwd, daemon=True)
        thr.start()
        try:
            assert ready.wait(timeout=5.0)
            rep_ok = run_doctor(
                {
                    "home": str(home),
                    "url": daemon.base_url,
                    "proxy_url": f"local:{base_port}",
                },
                env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            )
            assert rep_ok["ok"] is True
            proxy_ok = _by_name(rep_ok)["proxy"]
            assert proxy_ok["status"] == "ok"
            assert proxy_ok["mode"] == "local_forwarder"
            assert all(info["reachable"] for info in proxy_ok["ports"].values())
            assert "local forwarder" in format_doctor_human(rep_ok)
        finally:
            if stop_loop:
                loop, ev = stop_loop[0]
                loop.call_soon_threadsafe(ev.set)
            thr.join(timeout=5.0)

        rep_fail = run_doctor(
            {
                "home": str(home),
                "url": daemon.base_url,
                "proxy_url": f"local:{dead_base}",
            },
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude",),
        )
        assert rep_fail["ok"] is False
        proxy_fail = _by_name(rep_fail)["proxy"]
        assert proxy_fail["status"] == "fail"
        assert proxy_fail["error"] == "forwarder_unreachable"
        assert list(proxy_fail["ports"]) == ["claude"]
        assert f"--upstream <proxy-url> --port {dead_base}" in proxy_fail["detail"]


def test_doctor_daemon_auth_unreachable_and_exhausted_warnings(tmp_path: Path) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {
            "id": "cx-1",
            "provider": "codex",
            "home": str(tmp_path / "cx-1"),
            "disabled": True,
        },
    ]
    spec = HookDaemonSpec(use_fake_clock=False, refresh=("cl-1",))
    home = tmp_path / "home"
    home.mkdir()

    with live_hook_daemon(tmp_path / "d", accounts, spec) as (_, engine, daemon):
        base_cfg = engine.config
        engine.reload(
            parse_config(
                {
                    "state_dir": base_cfg.state_dir,
                    "probe_s": 0,
                    "clients": [
                        {"name": "runner1", "key": RUNNER_KEY, "role": "runner"},
                        {"name": "usage1", "key": USAGE_KEY, "role": "usage"},
                    ],
                    "accounts": accounts,
                }
            )
        )
        rep_unauth = run_doctor(
            {"home": str(home), "url": daemon.base_url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": "wrong-secret-key", "PATH": ""},
        )
        assert rep_unauth["ok"] is False
        checks = _by_name(rep_unauth)
        assert checks["daemon"]["status"] == "fail"
        assert checks["daemon"]["error"] == "unauthorized"
        assert checks["daemon"]["http_status"] == 401
        assert checks["proxy_ca"]["status"] == "skip"
        assert "wrong-secret-key" not in json.dumps(rep_unauth)

        rep_usage = run_doctor(
            {"home": str(home), "url": daemon.base_url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": USAGE_KEY, "PATH": ""},
        )
        assert rep_usage["ok"] is False
        uchk = _by_name(rep_usage)
        assert uchk["daemon"]["status"] == "fail"
        assert uchk["daemon"]["error"] == "insufficient_role"
        assert uchk["daemon"]["client_role"] == "usage"
        assert uchk["proxy_ca"]["status"] == "skip"

        rep_warn = run_doctor(
            {"home": str(home), "url": daemon.base_url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude", "codex"),
        )
        assert rep_warn["ok"] is True
        dchk = _by_name(rep_warn)["daemon"]
        assert dchk["status"] == "warn"
        assert dchk["accounts_by_provider"]["codex"]["disabled"] == 1
        assert dchk["accounts_by_provider"]["codex"]["healthy"] == 0
        assert "codex" in dchk["detail"]

    dead_port = _free_port()
    rep_down = run_doctor(
        {"home": str(home), "url": f"http://127.0.0.1:{dead_port}", "timeout_s": "1"},
        env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
    )
    assert rep_down["ok"] is False
    down_checks = _by_name(rep_down)
    assert down_checks["daemon"]["error"] == "daemon_unreachable"
    assert down_checks["proxy_ca"]["status"] == "skip"


def test_doctor_proxy_ca_503_and_invalid_pem_via_stub(tmp_path: Path) -> None:
    ca_reply: list[tuple[int, bytes]] = [(503, b'{"error":"proxy_unavailable"}')]
    usage_reply: list[tuple[int, bytes]] = [
        (
            200,
            json.dumps(
                {
                    "now": time.time(),
                    "pool_id": "p1",
                    "visibility_scope": "full",
                    "accounts": [
                        {
                            "provider": "claude",
                            "disabled": False,
                            "health": "healthy",
                            "limited_until": time.time() + 120.0,
                            "active_leases": 2,
                        }
                    ],
                }
            ).encode("utf-8"),
        )
    ]

    class _Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def do_GET(self) -> None:
            if self.path == "/v1/usage":
                status, payload = usage_reply[0]
                self.send_response(status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/v1/ca.pem":
                status, body = ca_reply[0]
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    thr = threading.Thread(target=server.serve_forever, daemon=True)
    thr.start()
    home = tmp_path / "home"
    home.mkdir()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        rep1 = run_doctor(
            {"home": str(home), "url": url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude",),
        )
        assert rep1["ok"] is False
        c1 = _by_name(rep1)
        assert c1["daemon"]["status"] == "warn"
        assert c1["daemon"]["accounts_by_provider"]["claude"]["limited"] == 1
        assert c1["daemon"]["accounts_by_provider"]["claude"]["active_leases"] == 2
        assert c1["proxy_ca"]["status"] == "fail"
        assert c1["proxy_ca"]["error"] == "proxy_unavailable"

        ca_reply[0] = (
            200,
            b"-----BEGIN CERTIFICATE-----\n"
            b"bm90LWEtcmVhbC14NTA5LWNlcnRpZmljYXRl\n"
            b"-----END CERTIFICATE-----\n",
        )
        rep2 = run_doctor(
            {"home": str(home), "url": url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude",),
        )
        assert _by_name(rep2)["proxy_ca"]["error"] == "invalid_proxy_ca"

        usage_reply[0] = (500, b'{"error":"leaked-server-secret"}')
        rep3 = run_doctor(
            {"home": str(home), "url": url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude",),
        )
        assert _by_name(rep3)["daemon"]["error"] == "http_500"
        assert "leaked-server-secret" not in json.dumps(rep3)

        usage_reply[0] = (502, b"<html>Bad Gateway</html>")
        rep4 = run_doctor(
            {"home": str(home), "url": url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude",),
        )
        assert _by_name(rep4)["daemon"]["error"] == "http_502"
        assert _by_name(rep4)["daemon"]["http_status"] == 502
    finally:
        server.shutdown()
        server.server_close()
        thr.join(timeout=3.0)


def test_doctor_usage_semantics_unknown_quota_and_malformed_entry(
    tmp_path: Path,
) -> None:
    now = time.time()
    usage_payload = {
        "now": now,
        "pool_id": "leaked-not-a-uuid",
        "visibility_scope": "leaked-scope",
        "client_role": "leaked-role",
        "accounts": [
            {"provider": ["bad-unhashable"], "health": "healthy"},
            {
                "provider": "claude",
                "disabled": False,
                "health": "needs_login",
                "read_at": None,
            },
            {
                "provider": "claude",
                "disabled": False,
                "health": "unknown",
                "read_at": None,
            },
            {
                "provider": "codex",
                "disabled": False,
                "health": "healthy",
                "availability": "limited",
                "read_at": now - 5.0,
            },
        ],
    }

    class _Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def do_GET(self) -> None:
            if self.path == "/v1/usage":
                body = json.dumps(usage_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(503)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    thr = threading.Thread(target=server.serve_forever, daemon=True)
    thr.start()
    home = tmp_path / "home"
    home.mkdir()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        rep = run_doctor(
            {"home": str(home), "url": url},
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
            providers=("claude", "codex", "agy"),
        )
        dchk = _by_name(rep)["daemon"]
        assert dchk["status"] == "warn"
        assert dchk["pool_id"] is None
        assert dchk["visibility_scope"] is None
        assert "client_role" not in dchk
        assert "leaked-" not in json.dumps(rep)
        by_prov = dchk["accounts_by_provider"]
        assert by_prov["claude"]["unknown"] == 1
        assert by_prov["claude"]["unhealthy"] == 1
        assert by_prov["codex"]["limited"] == 1
        assert by_prov["codex"]["healthy"] == 0
        assert by_prov["agy"]["total"] == 0
        assert "agy" in dchk["detail"] and "codex" in dchk["detail"]
    finally:
        server.shutdown()
        server.server_close()
        thr.join(timeout=3.0)


def test_doctor_config_issues_accumulate_without_leaking_secrets(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    cfg_dir = home / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"
    hook_json.write_text('{"key": "inline-secret-value"}', encoding="utf-8")
    hook_json.chmod(0o644)

    rep_bad = run_doctor(
        {
            "home": str(home),
            "url": "http://user:url-secret@bad\uffffhost:notaport",
            "proxy_url": "http://proxyuser:proxy-secret@127.0.0.1:notaport",
            "timeout_s": "0",
        },
        env={
            "HOME": str(home),
            "CLIPROXYCLI_KEY": "bad-header-secret\nX-Injected: 1",
            "PATH": "",
        },
    )
    assert rep_bad["ok"] is False
    dumped = json.dumps(rep_bad) + format_doctor_human(rep_bad)
    for leaked in (
        "inline-secret-value",
        "url-secret",
        "proxy-secret",
        "bad-header-secret",
    ):
        assert leaked not in dumped
    checks_bad = _by_name(rep_bad)
    issue_codes = {item["error"] for item in checks_bad["config"]["issues"]}
    assert {
        "unsafe_file_mode",
        "invalid_server_url",
        "invalid_proxy_url",
        "invalid_timeout_s",
        "invalid_client_key",
    }.issubset(issue_codes)
    assert checks_bad["config"]["server_url"] is None
    assert checks_bad["config"]["proxy_url"] is None
    assert checks_bad["daemon"]["status"] == "skip"
    assert checks_bad["proxy_ca"]["status"] == "skip"
    assert checks_bad["proxy"]["status"] == "skip"

    with pytest.raises(HttpError) as hdr_err:
        HttpClient(
            "http://127.0.0.1:1", key="newline-secret\r\nX-Bad: 1"
        ).request_bytes("GET", "/v1/usage")
    assert "newline-secret" not in str(hdr_err.value)

    rep_short = run_doctor(
        {"home": str(home), "url": "http://127.0.0.1:8731/bad\u00e9path"},
        env={"HOME": str(home), "CLIPROXYCLI_KEY": "too-short", "PATH": ""},
        offline=True,
    )
    short_issues = {item["error"] for item in _by_name(rep_short)["config"]["issues"]}
    assert {"invalid_server_url", "invalid_client_key"}.issubset(short_issues)

    hook_json.write_text("{broken", encoding="utf-8")
    hook_json.chmod(0o600)
    rep_broken = run_doctor(
        {"home": str(home)},
        env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
    )
    bchk = _by_name(rep_broken)
    assert bchk["config"]["error"] == "invalid_hook_config"
    assert bchk["daemon"]["status"] == "skip"
    assert bchk["proxy_ca"]["status"] == "skip"
    assert bchk["proxy"]["status"] == "skip"


def test_doctor_offline_and_local_checks(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cfg_dir = home / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"
    hook_json.write_text('{"key": "inline-secret-value"}', encoding="utf-8")
    hook_json.chmod(0o600)

    containers = home / ".agent-containers"
    containers.mkdir(mode=0o755)
    containers.chmod(0o755)
    active_cdir = containers / "sess-active"
    active_cdir.mkdir(mode=0o700)
    save_lease_record(
        str(containers),
        "sess-active",
        {
            "lease_id": "sess-active",
            "lease_epoch": 1,
            "lease_token": "tok-a",
            "provider": "claude",
            "container_dir": str(active_cdir),
            "expires_at": time.time() + 3600.0,
        },
    )
    save_lease_record(
        str(containers),
        "sess-stale",
        {
            "lease_id": "sess-stale",
            "lease_epoch": 1,
            "lease_token": "tok-s",
            "provider": "claude",
            "container_dir": str(containers / "sess-stale"),
            "expires_at": time.time() - 60.0,
        },
    )
    (home / ".claude").mkdir()
    (home / ".claude" / "CLAUDE.md").write_text("# rules\n", encoding="utf-8")
    (cfg_dir / "terminal.bashrc").write_text("# custom bashrc\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    write_shim(fake_bin / "agy", "pass\n")

    rep_off = run_doctor(
        {"home": str(home), "url": f"http://127.0.0.1:{_free_port()}"},
        env={"HOME": str(home), "PATH": str(fake_bin)},
        providers=("claude", "agy"),
        offline=True,
    )
    assert rep_off["ok"] is True and rep_off["offline"] is True
    c_off = _by_name(rep_off)
    assert c_off["daemon"]["status"] == "skip"
    assert c_off["proxy_ca"]["status"] == "skip"
    assert c_off["proxy"]["status"] == "skip"
    assert c_off["binaries"]["status"] == "warn"
    assert "claude" in c_off["binaries"]["detail"]
    assert "bwrap" in c_off["binaries"]["detail"]
    assert "claude" in format_doctor_human(rep_off)
    assert c_off["containers"]["status"] == "warn"
    assert c_off["containers"]["active_leases"] == 1
    assert c_off["containers"]["stale_leases"] == 1
    assert c_off["templates"]["status"] == "warn"
    assert c_off["templates"]["drift_count"] >= 1
    assert c_off["terminal"]["status"] == "skip"
    assert c_off["terminal"]["snippet_exists"] is True

    (cfg_dir / "terminal.bashrc").unlink()
    (home / ".bashrc").write_bytes(BASHRC_SOURCE_LINE + b"\n")
    rep_broken_term = run_doctor(
        {"home": str(home)},
        env={"HOME": str(home), "PATH": str(fake_bin)},
        offline=True,
    )
    assert _by_name(rep_broken_term)["terminal"]["status"] == "warn"

    symlink_root = tmp_path / "sym-containers"
    symlink_root.symlink_to(containers)
    rep_sym = run_doctor(
        {"home": str(home), "containers_dir": str(symlink_root)},
        env={"HOME": str(home), "PATH": str(fake_bin)},
        offline=True,
    )
    assert rep_sym["ok"] is True
    assert _by_name(rep_sym)["containers"]["active_leases"] == 1


def test_doctor_containers_broken_symlink_fails_and_skips_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    broken_sym = tmp_path / "broken-containers"
    broken_sym.symlink_to(tmp_path / "does-not-exist")
    rep_broken_sym = run_doctor(
        {"home": str(home), "containers_dir": str(broken_sym)},
        env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        offline=True,
    )
    assert rep_broken_sym["ok"] is False
    sym_checks = _by_name(rep_broken_sym)
    assert sym_checks["containers"]["error"] == "invalid_containers_dir"
    assert sym_checks["templates"]["status"] == "skip"

    def _deny(_self: Path) -> bool:
        raise PermissionError("permission denied")

    monkeypatch.setattr(Path, "is_file", _deny)
    rep_perm = run_doctor(
        {"home": str(home)},
        env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        offline=True,
    )
    assert _by_name(rep_perm)["terminal"]["status"] == "warn"


def test_doctor_cli_flags_help_errors_and_lazy_import(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    assert hook_cli_main(["doctor", "--help"], out_stream=out, err_stream=err) == 0
    assert "doctor" in out.getvalue() and "--offline" in out.getvalue()

    out2, err2 = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        ["doctor", "--provider", "bogus"], out_stream=out2, err_stream=err2
    )
    assert rc == EXIT_USAGE
    assert json.loads(err2.getvalue())["error"] == "invalid_provider"
    with pytest.raises(HookError) as api_err:
        run_doctor(providers=["bogus"], offline=True)
    assert api_err.value.error == "invalid_provider"

    out3, err3 = io.StringIO(), io.StringIO()
    rc3 = hook_cli_main(
        ["doctor", "--secret-flag=dont-echo"], out_stream=out3, err_stream=err3
    )
    assert rc3 == EXIT_USAGE
    assert "dont-echo" not in err3.getvalue()
    assert json.loads(err3.getvalue()) == {"v": 1, "error": "unknown_flag"}

    script = (
        f"import sys; sys.path.insert(0, {_SRC_DIR!r})\n"
        "import cliproxycli.hook.cli as cli\n"
        "assert 'cliproxycli.hook.doctor' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    hcfg = hook_cfg(tmp_path, "http://127.0.0.1:1")
    out4, err4 = io.StringIO(), io.StringIO()
    rc4 = hook_cli_main(
        ["--home", hcfg.host_home, "--url", hcfg.server_url, "doctor", "--offline"],
        out_stream=out4,
        err_stream=err4,
        env={"HOME": hcfg.host_home, "CLIPROXYCLI_KEY": hcfg.client_key, "PATH": ""},
    )
    assert rc4 == 0
    assert json.loads(out4.getvalue())["ok"] is True


def test_daemon_usage_availability_reflects_quota_floor_and_capacity() -> None:
    now = 1_000_000.0
    exhausted = AccountRuntimeStatus(
        spec=AccountSpec("cl-ex", "claude"),
        snapshot=UsageSnapshot(
            "cl-ex",
            "claude",
            "healthy",
            now - 5.0,
            QuotaWindows(WindowUsage(0.99, now + 3600.0), None),
        ),
        active_load=0.0,
        active_leases=0,
        cooldown_until=None,
        meta=AccountMeta(),
        display_label="cl-ex",
    )
    capped = AccountRuntimeStatus(
        spec=AccountSpec("cl-cap", "claude", max_concurrent_leases=1),
        snapshot=UsageSnapshot(
            "cl-cap",
            "claude",
            "healthy",
            now - 5.0,
            QuotaWindows(WindowUsage(0.1, now + 3600.0), None),
        ),
        active_load=1.0,
        active_leases=1,
        cooldown_until=None,
        meta=AccountMeta(),
        display_label="cl-cap",
    )
    strict_empty = AccountRuntimeStatus(
        spec=AccountSpec("cl-empty", "claude", leave_when_used_up=True),
        snapshot=UsageSnapshot("cl-empty", "claude", "healthy", now - 5.0),
        active_load=0.0,
        active_leases=0,
        cooldown_until=None,
        meta=AccountMeta(),
        display_label="cl-empty",
    )
    payload = format_usage_statuses(
        [exhausted, capped, strict_empty],
        now,
        meta=UsageResponseMeta(
            "00000000-0000-4000-8000-000000000001", "full", client_role="runner"
        ),
    )
    by_id = {a["id"]: a["availability"] for a in payload["accounts"]}
    assert by_id == {
        "cl-ex": "limited",
        "cl-cap": "limited",
        "cl-empty": "unhealthy",
    }
