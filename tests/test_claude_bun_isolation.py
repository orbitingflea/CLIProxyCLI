"""Isolation tests for BunWorker and version helpers in `claude_bun`."""

from __future__ import annotations

import json
import os
import shutil
import socket
import ssl
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _reset_credit_helpers import (
    NOW,
    LocalTlsServer,
    claude_balance,
    make_localhost_tls,
    write_script,
)

from cliproxycli.providers import claude_bun
from cliproxycli.providers.claude_bun import BunSender, BunWorker, PreSendError
from cliproxycli.providers.claude_credits import (
    ClaudeCredits,
    ClaudeResetCreditsService,
    credit_owner,
)
from cliproxycli.reset_claims import ResetClaims

BUN_BIN = shutil.which("bun") or ""
NODE_BIN = shutil.which("node") or ""
POISON_ENV: dict[str, str] = {
    "NODE_TLS_REJECT_UNAUTHORIZED": "0",
    "NODE_OPTIONS": "--require=/tmp/evil.js",
    "BUN_CONFIG_VERBOSE_FETCH": "curl",
    "XDG_CONFIG_HOME": "/tmp/evil-xdg",
    "ANTHROPIC_API_KEY": "sk-ant-poison",
    "CLIPROXYCLI_TEST_SECRET": "secret-value",
}


def _write_echo_bun(path: Path) -> Path:
    return write_script(
        path,
        """
import json, os, sys
for _line in sys.stdin:
    payload = {"cwd": os.getcwd(), "env": dict(os.environ)}
    print(json.dumps({"status": 200, "text": json.dumps(payload)}), flush=True)
""",
    )


def test_bun_worker_isolates_cwd_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poisoned_cwd = tmp_path / "daemon_cwd"
    poisoned_cwd.mkdir()
    (poisoned_cwd / "bunfig.toml").write_text('preload = ["./evil.js"]\n', "utf-8")
    (poisoned_cwd / ".env").write_text("HTTPS_PROXY=http://127.0.0.1:9999\n", "utf-8")
    monkeypatch.chdir(poisoned_cwd)
    for key, val in POISON_ENV.items():
        monkeypatch.setenv(key, val)

    fake_bun = _write_echo_bun(tmp_path / "fake_bun.py")
    worker = BunWorker(str(fake_bun), ("fake", 1, 1))
    try:
        answer = worker.call({"x": 1}, timeout=5.0)
        observed = json.loads(answer["text"])
        cwd = observed["cwd"]
        env = observed["env"]
        assert cwd != str(poisoned_cwd)
        assert not os.path.exists(os.path.join(cwd, "bunfig.toml"))
        assert not os.path.exists(os.path.join(cwd, ".env"))
        assert stat.S_IMODE(os.stat(cwd).st_mode) == 0o700
        assert env.get("HOME") == cwd
        assert env.get("TMPDIR") == cwd
        for key in POISON_ENV:
            assert key not in env
    finally:
        worker.stop()
    assert not os.path.exists(cwd)


def test_bun_worker_preserves_daemon_proxy_and_ca_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_file = tmp_path / "corp-ca.pem"
    ca_file.write_text("corp-ca\n", encoding="utf-8")
    override_ca = tmp_path / "override-ca.pem"
    override_ca.write_text("override-ca\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", "./corp-ca.pem")
    monkeypatch.setenv("SSL_CERT_FILE", "./corp-ca.pem")
    monkeypatch.setenv("NODE_TLS_REJECT_UNAUTHORIZED", "0")

    fake_bun = _write_echo_bun(tmp_path / "fake_bun.py")
    worker = BunWorker(str(fake_bun), ("fake", 1, 1))
    try:
        env = json.loads(worker.call({"x": 1}, timeout=5.0)["text"])["env"]
        assert env.get("HTTPS_PROXY") == "http://127.0.0.1:3128"
        assert env.get("NO_PROXY") == "localhost,127.0.0.1"
        assert env.get("NODE_EXTRA_CA_CERTS") == str(ca_file.resolve())
        assert env.get("SSL_CERT_FILE") == str(ca_file.resolve())
        assert "NODE_TLS_REJECT_UNAUTHORIZED" not in env
    finally:
        worker.stop()

    worker2 = BunWorker(str(fake_bun), ("fake", 1, 1), ca_cert_path=str(override_ca))
    try:
        env2 = json.loads(worker2.call({"x": 1}, timeout=5.0)["text"])["env"]
        assert env2.get("NODE_EXTRA_CA_CERTS") == str(override_ca.resolve())
    finally:
        worker2.stop()


def test_bun_worker_resolves_relative_symlink_and_empty_path_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dir = tmp_path / "real_dir"
    nested = real_dir / "nested"
    nested.mkdir(parents=True)
    _write_echo_bun(real_dir / "fake_bun.py")
    ca_file = real_dir / "ca.pem"
    ca_file.write_text("fake-ca\n", encoding="utf-8")
    link = tmp_path / "link_nested"
    link.symlink_to(nested)
    monkeypatch.chdir(tmp_path)

    worker = BunWorker(
        "link_nested/../fake_bun.py",
        ("fake", 1, 1),
        ca_cert_path="link_nested/../ca.pem",
    )
    try:
        observed = json.loads(worker.call({"x": 1}, timeout=5.0)["text"])
        cwd = observed["cwd"]
        assert cwd != str(tmp_path)
        assert observed["env"].get("NODE_EXTRA_CA_CERTS") == str(ca_file.resolve())
    finally:
        worker.stop()
    assert not os.path.exists(cwd)

    monkeypatch.chdir(real_dir)
    monkeypatch.setenv("PATH", f":{os.environ.get('PATH', '')}")
    bare_worker = BunWorker("fake_bun.py", ("fake", 1, 1))
    try:
        observed2 = json.loads(bare_worker.call({"x": 1}, timeout=5.0)["text"])
        assert observed2["cwd"] != str(real_dir)
    finally:
        bare_worker.stop()


def test_bun_worker_cleans_up_workdir_on_spawn_and_call_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "tmp_root"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    with pytest.raises(OSError):
        BunWorker(str(tmp_path / "missing-bun"), ("missing", 1, 1))
    assert list(scratch.iterdir()) == []

    cwd_record = tmp_path / "dying_cwd.txt"
    dying_bun = write_script(
        tmp_path / "dying_bun.py",
        f"import os, sys\nopen({str(cwd_record)!r}, 'w').write(os.getcwd())\n"
        "sys.stdin.readline()\nsys.exit(1)\n",
    )
    worker = BunWorker(str(dying_bun), ("dying", 1, 1))
    with pytest.raises(OSError, match="bun gave no answer"):
        worker.call({"x": 1}, timeout=5.0)
    recorded = Path(cwd_record.read_text(encoding="utf-8"))
    assert recorded.parent == scratch
    assert not recorded.exists()
    assert list(scratch.iterdir()) == []


def test_version_helpers_isolate_cwd_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poisoned_cwd = tmp_path / "daemon_cwd"
    poisoned_cwd.mkdir()
    monkeypatch.chdir(poisoned_cwd)
    for key, val in POISON_ENV.items():
        monkeypatch.setenv(key, val)

    cl_dump = tmp_path / "claude_seen.json"
    bun_dump = tmp_path / "bun_seen.json"
    fake_cl = write_script(
        tmp_path / "fake_claude.py",
        f"""
import json, os
doc = {{"cwd": os.getcwd(), "env": dict(os.environ)}}
open({str(cl_dump)!r}, "w").write(json.dumps(doc))
print("2.1.77 (Claude Code)")
""",
    )
    fake_bun = write_script(
        tmp_path / "fake_bun_ver.py",
        f"""
import json, os
doc = {{"cwd": os.getcwd(), "env": dict(os.environ)}}
open({str(bun_dump)!r}, "w").write(json.dumps(doc))
print("1.4.5")
""",
    )
    sender = BunSender(str(fake_bun), str(fake_cl))
    cl_ver, _, _ = sender.claude_versions()
    bun_ver, _ = sender.bun_version(str(fake_bun))
    assert cl_ver == "2.1.77"
    assert bun_ver == "1.4.5"

    cl_seen = json.loads(cl_dump.read_text(encoding="utf-8"))
    bun_seen = json.loads(bun_dump.read_text(encoding="utf-8"))
    for seen in (cl_seen, bun_seen):
        assert seen["cwd"] != str(poisoned_cwd)
        assert not os.path.exists(seen["cwd"])
        assert seen["env"].get("HOME") == seen["cwd"]
        for key in POISON_ENV:
            assert key not in seen["env"]
    assert cl_seen["env"].get("DISABLE_TELEMETRY") == "1"


@pytest.mark.skipif(not BUN_BIN, reason="bun not installed on PATH")
def test_real_bun_worker_ignores_daemon_cwd_bunfig_dotenv_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poisoned_cwd = tmp_path / "poisoned_cwd"
    poisoned_cwd.mkdir()
    marker = tmp_path / "preload_ran.txt"
    preload_js = poisoned_cwd / "preload.js"
    preload_js.write_text(
        f'require("node:fs").writeFileSync({json.dumps(str(marker))}, "ran");\n'
        'process.stdout.write("POISON\\n");\n',
        encoding="utf-8",
    )
    (poisoned_cwd / "bunfig.toml").write_text(
        f"preload = [{json.dumps(str(preload_js))}]\n", encoding="utf-8"
    )
    (poisoned_cwd / ".env").write_text(
        "HTTPS_PROXY=http://127.0.0.1:9\nNODE_TLS_REJECT_UNAUTHORIZED=0\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(poisoned_cwd)
    for key, val in POISON_ENV.items():
        monkeypatch.setenv(key, val)

    srv = LocalTlsServer(tmp_path)
    request = {
        "method": "GET",
        "url": f"{srv.base_url}/api/oauth/usage",
        "headers": [["Accept", "application/json"]],
        "body": None,
        "timeout_ms": 5000,
    }
    trusted = BunWorker(BUN_BIN, ("real", 1, 1), ca_cert_path=srv.ca)
    # Without ca_cert_path, inherited NODE_TLS_REJECT_UNAUTHORIZED=0 must NOT
    # allow connecting to an untrusted self-signed localhost TLS server.
    untrusted = BunWorker(BUN_BIN, ("real", 1, 1))
    try:
        assert trusted.call(request, timeout=7.0).get("status") == 200
        assert "error" in untrusted.call(request, timeout=7.0)
        assert not marker.exists()
    finally:
        trusted.stop()
        untrusted.stop()
        srv.stop()


def test_close_during_version_check_prevents_worker_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = tmp_path / "started"
    bun = write_script(
        tmp_path / "bun",
        f"""
import sys
if "--version" in sys.argv:
    print("1.4.5")
else:
    open({str(started)!r}, "w").close()
    for line in sys.stdin:
        print('{{"status": 200, "text": "ok"}}', flush=True)
""",
    )
    claude = write_script(tmp_path / "claude", 'print("2.1.77")')
    sender = BunSender(str(bun), str(claude))
    version = sender.bun_version

    def close(path: str, deadline: float | None) -> tuple[str, tuple[str, int, int]]:
        result = version(path, deadline)
        sender.close()
        return result

    monkeypatch.setattr(sender, "bun_version", close)
    try:
        with pytest.raises(OSError):
            sender("cl-1", "https://example.test", "fake", None)
        assert not started.exists()
    finally:
        sender.close()


def test_bun_worker_resolves_ssl_cert_dir_list_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    certs = tmp_path / "certs"
    extra = tmp_path / "extra"
    sub = tmp_path / "sub"
    certs.mkdir()
    extra.mkdir()
    sub.mkdir()
    link_certs = tmp_path / "link_certs"
    link_certs.symlink_to(certs)
    monkeypatch.chdir(tmp_path)
    fake_bun = _write_echo_bun(tmp_path / "fake_bun.py")

    for raw, expected in (
        ("certs:extra", f"{certs.resolve()}:{extra.resolve()}"),
        ("link_certs:sub/../extra", f"{certs.resolve()}:{extra.resolve()}"),
        ("certs:", f"{certs.resolve()}:"),
    ):
        monkeypatch.setenv("SSL_CERT_DIR", raw)
        worker = BunWorker(str(fake_bun), ("fake", 1, 1))
        try:
            env = json.loads(worker.call({"x": 1}, timeout=5.0)["text"])["env"]
            assert env.get("SSL_CERT_DIR") == expected
        finally:
            worker.stop()


def test_bun_sender_preserves_symlink_argv0_for_shims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = tmp_path / "real" / "nested"
    nested.mkdir(parents=True)
    launcher = write_script(
        tmp_path / "real" / "launcher",
        """
import json, os, sys
name = os.path.basename(sys.argv[0])
if "--version" in sys.argv:
    if name == "bun":
        print("1.4.5")
    elif name == "claude":
        print("2.1.77 (Claude Code)")
    else:
        print("wrong-shim 0.0.0")
else:
    for _line in sys.stdin:
        payload = {"argv0": name, "cwd": os.getcwd()}
        print(json.dumps({"status": 200, "text": json.dumps(payload)}), flush=True)
""",
    )
    bun_link = tmp_path / "real" / "bun"
    claude_link = tmp_path / "real" / "claude"
    bun_link.symlink_to(launcher)
    claude_link.symlink_to(launcher)
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(nested)
    monkeypatch.chdir(tmp_path)

    sender = BunSender("dir_link/../bun", "dir_link/../claude")
    try:
        status, text = sender("acct-1", "https://example.invalid", "fake", None)
        assert status == 200
        observed = json.loads(text)
        assert observed["argv0"] == "bun"
        assert observed["cwd"] != str(tmp_path)
    finally:
        sender.close()


def test_bun_sender_stops_replaced_workers_when_respawn_fails(
    tmp_path: Path,
) -> None:
    shim = write_script(
        tmp_path / "launcher",
        """
import json, os, sys
if "--version" in sys.argv:
    print("1.4.5")
else:
    for _line in sys.stdin:
        payload = {"cwd": os.getcwd(), "pid": os.getpid()}
        print(json.dumps({"status": 200, "text": json.dumps(payload)}), flush=True)
""",
    )
    bun = tmp_path / "bun"
    bun.symlink_to(shim)
    claude = write_script(tmp_path / "claude", 'print("2.1.77")')
    sender = BunSender(str(bun), str(claude))
    try:
        _, text = sender("acct-1", "https://example.invalid", "fake", None)
        first = json.loads(text)
        workdir = Path(first["cwd"])
        pid = int(first["pid"])
        assert workdir.exists()

        with shim.open("a", encoding="utf-8") as stream:
            stream.write("\n")

        base_popen = subprocess.Popen

        def fail_worker(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            if "-e" in cmd:
                raise OSError("simulated spawn failure")
            return base_popen(cmd, *args, **kwargs)

        with (
            patch("subprocess.Popen", fail_worker),
            pytest.raises(PreSendError, match="bun: OSError"),
        ):
            sender("acct-1", "https://example.invalid", "fake", None)

        deadline = time.monotonic() + 2.0
        while workdir.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not workdir.exists()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        sender.close()


def test_bun_sender_reserves_worker_against_idle_and_stop_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bun = write_script(
        tmp_path / "bun",
        """
import json, sys
if "--version" in sys.argv:
    print("1.4.5")
else:
    for _line in sys.stdin:
        print(json.dumps({"status": 200, "text": "ok"}), flush=True)
""",
    )
    claude = write_script(tmp_path / "claude", 'print("2.1.77")')
    sender = BunSender(str(bun), str(claude))
    try:
        assert sender("a1", "https://example.invalid", "tok", None) == (200, "ok")
        worker = sender._workers["a1"]
        orig_call = worker.call

        def race_idle(
            request: dict[str, Any],
            timeout: float,
            begin_by: float | None = None,
            *,
            reserved: bool = False,
        ) -> dict[str, Any]:
            assert reserved is True
            worker.used = time.monotonic() - claude_bun.IDLE_S - 10.0
            assert sender("a2", "https://example.invalid", "tok", None) == (200, "ok")
            assert sender._workers.get("a1") is worker
            return orig_call(request, timeout, begin_by, reserved=reserved)

        monkeypatch.setattr(worker, "call", race_idle)
        assert sender("a1", "https://example.invalid", "tok", None) == (200, "ok")
        monkeypatch.undo()

        assert worker.reserve(worker.seen) is True
        worker.stop()
        with pytest.raises(PreSendError, match="bun has ended"):
            worker.call({"x": 1}, timeout=2.0, reserved=True)
        assert worker._p is None
    finally:
        sender.close()


@pytest.mark.parametrize(
    "bad_reply",
    [
        "{}",
        '{"status": "200", "text": "ok"}',
        '{"status": true, "text": "ok"}',
        '{"status": 200}',
        '{"status": 999, "text": "ok"}',
    ],
)
def test_bun_malformed_reply_does_not_escape_reset_claims(
    tmp_path: Path, bad_reply: str
) -> None:
    bun = write_script(
        tmp_path / "bun",
        f"""
import sys
if "--version" in sys.argv:
    print("1.4.5")
else:
    for _line in sys.stdin:
        print({bad_reply!r}, flush=True)
""",
    )
    claude = write_script(tmp_path / "claude", 'print("2.1.77")')
    sender = BunSender(str(bun), str(claude))
    try:
        now = time.time()
        claims = ResetClaims(str(tmp_path / "state"))
        os.makedirs(tmp_path / "state", exist_ok=True)
        svc = ClaudeResetCreditsService(
            lambda acct, url, tok, body, begin_by: (
                (200, claude_balance(["g1"], ends_at="2099-01-01T00:00:00Z"))
                if body is None
                else sender(acct, url, tok, body, begin_by)
            ),
            time.time,
            claims,
        )
        account = ClaudeCredits("cl-1")
        login = account.bind("tok", now + 3600.0, "org-1", "user-1")
        res = svc.claim(login, "g1")
        assert not res.ok and res.error == "unconfirmed"
    finally:
        sender.close()


def test_presend_error_allows_retry_and_claim_caps_begin_by_and_surrogate_owner(
    tmp_path: Path,
) -> None:
    assert credit_owner("org-1", "user\ud800") is None

    seen_begin_by: list[float] = []
    attempt = 0

    def send(
        acct: str, url: str, tok: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        nonlocal attempt
        if body is None:
            return 200, claude_balance(["g1"])
        seen_begin_by.append(begin_by)
        attempt += 1
        if attempt == 1:
            raise PreSendError("no bun on PATH")
        return 200, '{"result":"reset"}'

    claims = ResetClaims(str(tmp_path))
    svc = ClaudeResetCreditsService(send, lambda: NOW, claims)
    account = ClaudeCredits("cl-1")
    login = account.bind("tok", NOW + 3.0, "org-1", "user-1")

    first = svc.claim(login, "g1")
    assert not first.ok and first.error == "upstream_error"
    assert first.retryable is True

    svc.configure(send=send, read_interval_s=600.0, retry_interval_s=30.0)
    second = svc.claim(login, "g1")
    assert second.ok and second.outcome == "reset"
    assert seen_begin_by == [NOW + 3.0, NOW + 3.0]


@pytest.mark.skipif(not (BUN_BIN or NODE_BIN), reason="neither bun nor node on PATH")
def test_bun_js_handles_aborted_response_and_pre_send_deadline(tmp_path: Path) -> None:
    runtime = BUN_BIN or NODE_BIN
    crt, key = make_localhost_tls(tmp_path)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(crt), str(key))
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def serve_truncated() -> None:
        try:
            raw, _ = srv.accept()
            conn = ctx.wrap_socket(raw, server_side=True)
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\npartial")
            conn.close()
        except OSError:
            return

    t = threading.Thread(target=serve_truncated, daemon=True)
    t.start()
    worker = BunWorker(runtime, ("rt", 1, 1), ca_cert_path=str(crt))
    try:
        t0 = time.monotonic()
        aborted = worker.call(
            {
                "method": "GET",
                "url": f"https://localhost:{port}/truncated",
                "headers": [["Accept", "application/json"]],
                "body": None,
                "timeout_ms": 5000,
            },
            timeout=6.0,
        )
        assert time.monotonic() - t0 < 2.0
        assert aborted == {"error": "aborted"}

        expired = worker.call(
            {
                "method": "GET",
                "url": f"https://localhost:{port}/never",
                "headers": [["Accept", "application/json"]],
                "body": None,
                "timeout_ms": 5000,
                "begin_by_ms": 1,
            },
            timeout=6.0,
        )
        assert expired == {"error": "too late to begin", "pre_send": True}
    finally:
        worker.stop()
        srv.close()
        t.join(timeout=2.0)
