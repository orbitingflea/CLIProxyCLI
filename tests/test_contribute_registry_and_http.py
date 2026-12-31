"""Tests for Registry state machine, HTTP/SO_PEERCRED security, CLI, and daemon."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from socketserver import UnixStreamServer

import pytest
from _contribute_helpers import (
    connect_without_insert,
    extract_nonce,
    make_test_settings,
    post_json,
    running_server,
    scratch_dir,
    unix_request,
    write_agy_token,
    write_claude_login,
    write_codex_auth,
    write_pool_config,
)
from test_daemon_server import RUNNER_KEY, SIGN_KEY, _FakeClock, _install_fake_adapters

import cliproxycli.contribute.registry as registry_module
from cliproxycli.config import load_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.contribute.cli import EXIT_UNSUPPORTED_PLATFORM
from cliproxycli.contribute.cli import main as contribute_cli_main
from cliproxycli.contribute.common import account_id
from cliproxycli.contribute.registry import PROVIDER_HANDLERS, Registry
from cliproxycli.contribute.web import STATIC, Server
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.model import PROVIDERS


def test_provider_handler_table_and_naming_collisions(tmp_path: Path) -> None:
    assert set(PROVIDER_HANDLERS) == set(PROVIDERS)
    accounts_dir = tmp_path / "accounts"
    accounts_dir.mkdir()
    (accounts_dir / "alice").symlink_to(tmp_path / "missing-target")
    assert account_id("Alice@example.invalid", ["alice-2"], accounts_dir) == "alice-3"
    assert account_id("@@@example.invalid", [], accounts_dir) == "account"

    pool_cfg = write_pool_config(
        tmp_path / "config.toml",
        tmp_path / "pool",
        extra=(
            '[email_slugs]\n"x@example.invalid" = "fake-2"\n'
            f'[[accounts]]\nid = "fake"\nprovider = "codex"\n'
            f'home = "{tmp_path}/cx"\n'
            f'[[accounts]]\nid = "other"\nprovider = "claude"\n'
            f'slug = "fake-3"\nhome = "{tmp_path}/cl"\n'
        ),
    )
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    pending = registry.accounts / ".pending-first/home"
    write_claude_login(pending, uuid="u-new", email="fake@example.invalid")
    assert registry.save("gate@example.invalid", "test.invalid", pending) == (
        "active",
        "fake@example.invalid",
    )
    with pytest.raises(ValueError, match="used twice"):
        registry.append("fake", "claude")
    cfg = load_config(pool_cfg)
    assert [a.spec.id for a in cfg.accounts] == ["fake", "other", "fake-4"]


def test_members_of_one_codex_workspace_get_their_own_accounts(tmp_path: Path) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    for turn, name in enumerate(("ann", "bob", "ann")):
        pending = registry.accounts / f".pending-{turn}/home"
        email = f"{name}@example.invalid"
        write_codex_auth(
            pending, email=email, token=f"FAKE-{turn}", user_id=f"user-{name}"
        )
        assert registry.save(email, "test.invalid", pending, "codex")[1] == email
    accounts = load_config(pool_cfg).accounts
    assert [a.spec.id for a in accounts] == ["ann", "bob"]
    refreshes = [
        json.loads((Path(a.home) / "auth.json").read_text())["tokens"]["refresh_token"]
        for a in accounts
    ]
    assert refreshes == ["FAKE-2-refresh", "FAKE-1-refresh"]


@pytest.mark.parametrize("inline", ["empty", "populated", "multiline"])
def test_registry_expands_inline_accounts_array(tmp_path: Path, inline: str) -> None:
    existing = tmp_path / "existing"
    write_claude_login(existing, uuid="other-acct", email="other@example.invalid")
    home_json = json.dumps(str(existing))
    entry = f'{{ id = "kept", provider = "claude", home = {home_json} }}'
    decl = {
        "empty": "accounts = [] # original note\n",
        "populated": f'"accounts" = [{entry}] # original note\n',
        "multiline": f"'accounts' = [\n# original note\n{entry},\n]\n",
    }[inline]
    pool_cfg = write_pool_config(
        tmp_path / "config.toml",
        tmp_path / "pool",
        top_extra=decl + "poll_interval_s = 7\n",
    )
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    pending = registry.accounts / ".pending-new/home"
    write_claude_login(pending)
    assert registry.save("gate@example.invalid", "test.invalid", pending)[0] == "active"
    cfg = load_config(pool_cfg)
    assert [a.spec.id for a in cfg.accounts] == (
        ["fake"] if inline == "empty" else ["kept", "fake"]
    )
    assert cfg.poll_interval_s == 7.0
    assert "# original note" in pool_cfg.read_text(encoding="utf-8")


@pytest.mark.parametrize("after_replace", [False, True])
def test_registry_retries_notifications_only_after_config_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_replace: bool
) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    original = pool_cfg.read_text(encoding="utf-8")
    reload_calls: list[bool] = []
    refresh_calls: list[str] = []

    def _fail_reload() -> None:
        raise RuntimeError("reload down")

    def _fail_refresh(_aid: str) -> None:
        raise RuntimeError("refresh down")

    registry = Registry(
        pool_cfg,
        tmp_path / "intake",
        _fail_reload,
        refresh_account=_fail_refresh,
    )
    pending = registry.new_pending() / "home"
    write_claude_login(pending)

    real_atomic = registry_module.atomic_write_bytes

    def _faulty_atomic(path: Path, content: bytes, *, fsync: bool) -> None:
        if path == pool_cfg:
            if after_replace:
                real_atomic(path, content, fsync=fsync)
            raise OSError("injected write failure")
        real_atomic(path, content, fsync=fsync)

    with monkeypatch.context() as patch:
        patch.setattr(registry_module, "atomic_write_bytes", _faulty_atomic)
        with pytest.raises(OSError):
            registry.save("gate@example.invalid", "test.invalid", pending)
        assert after_replace or pool_cfg.read_text(encoding="utf-8") == original

    recovered = Registry(
        pool_cfg,
        tmp_path / "intake",
        lambda: reload_calls.append(True),
        refresh_account=refresh_calls.append,
    )
    recovered.recover()
    if not after_replace:
        assert pool_cfg.read_text(encoding="utf-8") == original
        assert not (registry.accounts / "fake").exists()
        assert reload_calls == []
        with sqlite3.connect(recovered.database) as db:
            assert db.execute("select phase from contributions").fetchall() == [
                ("failed",)
            ]
        return
    assert [a.spec.id for a in load_config(pool_cfg).accounts] == ["fake"]
    assert reload_calls == [True]
    with sqlite3.connect(recovered.database) as db:
        assert db.execute("select phase from contributions").fetchall() == [("active",)]

    relogin_pending = registry.accounts / ".pending-relogin/home"
    write_claude_login(relogin_pending, token="FAKE-relogin")
    assert registry.save("gate@example.invalid", "test.invalid", relogin_pending) == (
        "refresh-failed",
        "fake@example.invalid",
    )
    recovered.recover()
    assert refresh_calls == ["fake"]
    with sqlite3.connect(recovered.database) as db:
        assert db.execute(
            "select phase from contributions order by record_id"
        ).fetchall() == [("active",), ("relogin",)]


def test_audit_insert_failure_cleans_up_moved_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(
        pool_cfg, tmp_path / "intake", lambda: pytest.fail("unexpected reload")
    )
    pending = registry.accounts / ".pending-new/home"
    write_claude_login(pending)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_without_insert)
        with pytest.raises(sqlite3.DatabaseError):
            registry.save("gate@example.invalid", "test.invalid", pending)
    assert not load_config(pool_cfg).accounts
    assert not list(registry.accounts.iterdir())


def test_registry_saves_account_below_a_folder_with_an_emoji(tmp_path: Path) -> None:
    state = tmp_path / "\U0001f600"
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, state, lambda: None)
    pending = registry.accounts / ".pending-new/home"
    write_claude_login(pending)
    registry.save("gate@example.invalid", "test.invalid", pending)
    homes = [account.home for account in load_config(pool_cfg).accounts]
    assert homes == [str(state / "accounts" / "fake" / "home")]


def test_http_security_headers_and_peercred() -> None:
    with scratch_dir("http-") as name:
        root = Path(name)
        settings = make_test_settings(root)
        with running_server(settings):
            sock = settings.socket
            status, page, hdrs = unix_request(sock, "GET", "/add-account/claude")
            assert status == 200 and b"Add a Claude account" in page
            assert hdrs["Cache-Control"] == "no-store"
            assert hdrs["Referrer-Policy"] == "no-referrer"
            assert hdrs["X-Content-Type-Options"] == "nosniff"
            assert "default-src 'none'" in hdrs["Content-Security-Policy"]

            nonce = extract_nonce(page)
            for origin in ("null", "https://other.invalid", ""):
                assert (
                    unix_request(
                        sock,
                        "POST",
                        "/add-account/start",
                        {"nonce": nonce},
                        **{"Origin": origin, "Sec-Fetch-Site": "same-origin"},
                    )[0]
                    == 403
                )
            assert (
                unix_request(
                    sock,
                    "POST",
                    "/add-account/start",
                    {"nonce": nonce},
                    Origin="https://test.invalid",
                )[0]
                == 403
            )
            for path in (
                "/add-account/list",
                "/add-account/status",
                "/add-account/claude?x=1",
            ):
                assert unix_request(sock, "GET", path)[:2] == (404, b"Not found.\n")
            assert post_json(sock, "submit", {"nonce": "wrong", "code": "x"})[0] == 403
            no_email = unix_request(
                sock, "GET", "/add-account/claude", **{"X-Auth-Email": ""}
            )
            assert no_email[0] == 403
            for path in ("/add-account/start", "/add-account/unknown"):
                assert unix_request(sock, "POST", path, Host="other.invalid")[0] == 403
            assert unix_request(sock, "POST", "/add-account/unknown")[0] == 404
            st_css, _, hdrs_css = unix_request(sock, "GET", "/add-account/form.css")
            assert st_css == 200 and hdrs_css["Content-Type"] == "text/css"

        wrong_sock = str(root / "peer.sock")
        with running_server(
            make_test_settings(root, peer_uid=os.getuid() + 1, socket=wrong_sock)
        ):
            with socket.socket(socket.AF_UNIX) as client:
                client.connect(wrong_sock)
                reply = b""
                # The server may close before or after the request is sent.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    client.sendall(
                        b"GET /add-account/claude HTTP/1.0\r\n"
                        b"Host: test.invalid\r\n"
                        b"X-Auth-Email: forged@example.invalid\r\n\r\n"
                    )
                    reply = client.recv(4096)
            assert reply == b""


@pytest.mark.parametrize("burst_size", [8, 16])
def test_unix_server_queue_handles_concurrent_bursts_without_eagain(
    burst_size: int,
) -> None:
    assert Server.request_queue_size == max(UnixStreamServer.request_queue_size, 16)
    expected_css = (STATIC / "form.css").read_bytes()
    raw_req = (
        b"GET /add-account/form.css HTTP/1.1\r\n"
        b"Host: test.invalid\r\n"
        b"X-Auth-Email: gate@example.invalid\r\n"
        b"Connection: close\r\n\r\n"
    )
    with scratch_dir(f"burst-{burst_size}-") as name:
        settings = make_test_settings(Path(name))
        with Server(settings) as server, contextlib.ExitStack() as stack:
            acquired = 0
            try:
                while server.slots.acquire(blocking=False):
                    acquired += 1
                assert acquired == 16
            finally:
                for _ in range(acquired):
                    server.slots.release()

            clients: list[socket.socket] = []
            for _ in range(burst_size):
                client = stack.enter_context(
                    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                )
                client.setblocking(False)
                client.connect(settings.socket)
                client.setblocking(True)
                client.settimeout(10.0)
                client.sendall(raw_req)
                clients.append(client)

            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.01},
                daemon=True,
            )
            thread.start()
            try:
                for client in clients:
                    resp = http.client.HTTPResponse(client)
                    resp.begin()
                    assert (resp.status, resp.read()) == (200, expected_css)
            finally:
                server.shutdown()
                thread.join(timeout=5.0)


def test_cli_exit_78_preserves_caller_umask(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with scratch_dir("cli78-") as name:
        missing = Path(name) / "missing.toml"
        old_umask = os.umask(0o077)
        try:
            assert contribute_cli_main(["--config", str(missing)]) == 78
        finally:
            os.umask(old_umask)
        assert "Intake configuration unavailable: FileNotFoundError" in (
            capsys.readouterr().out
        )


def test_cli_non_linux_fails_fast(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    assert contribute_cli_main([]) == EXIT_UNSUPPORTED_PLATFORM
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "darwin" in captured.err and "linux" in captured.err

    src_dir = str((Path(__file__).resolve().parents[1] / "src").resolve())
    script = (
        f"import sys; sys.path.insert(0, {src_dir!r})\n"
        "sys.modules['fcntl'] = None\n"
        "sys.modules['pwd'] = None\n"
        "sys.platform = 'win32'\n"
        "from cliproxycli.contribute.cli import main\n"
        "raise SystemExit(main([]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_UNSUPPORTED_PLATFORM, proc.stderr
    assert proc.stdout == ""
    assert "win32" in proc.stderr and "linux" in proc.stderr


def test_end_to_end_live_daemon_management_reload_and_refresh() -> None:
    with scratch_dir("daemon-") as name:
        root = Path(name)
        pool_cfg = write_pool_config(
            root / "config.toml",
            root / "pool",
            top_extra="probe_s = 0\n",
            extra=(
                '[[clients]]\nname = "runner1"\n'
                f'key = "{RUNNER_KEY}"\nrole = "runner"\n'
            ),
        )
        store = ConfigStore.load(pool_cfg)
        engine = PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY))
        clock = _FakeClock(time.time())
        _install_fake_adapters(engine, clock)
        daemon = CLIProxyDaemon(
            engine,
            options=DaemonOptions(
                port=0, proxy_port=0, management_port=0, start_pool=False
            ),
        ).start()
        try:
            assert daemon.management_url is not None
            settings = make_test_settings(root, management_url=daemon.management_url)
            registry = Registry(
                pool_cfg,
                root / "intake",
                settings.reload,
                refresh_account=settings.refresh_account,
            )

            p_cl = registry.accounts / ".pending-cl/home"
            write_claude_login(p_cl, uuid="cl-1", email="cl@example.invalid")
            res_cl = registry.save("g@example.invalid", "test.invalid", p_cl, "claude")
            assert res_cl == ("active", "cl@example.invalid")

            p_cx = registry.accounts / ".pending-cx/home"
            write_codex_auth(p_cx, account_id="cx-1", email="cx@example.invalid")
            res_cx = registry.save("g@example.invalid", "test.invalid", p_cx, "codex")
            assert res_cx == ("active", "cx@example.invalid")

            p_ag = registry.accounts / ".pending-ag/home"
            write_agy_token(p_ag, email="ag@example.invalid")
            res_ag = registry.save("g@example.invalid", "test.invalid", p_ag, "agy")
            assert res_ag == ("active", "ag@example.invalid")

            actual_accts = sorted(
                (a.spec.id, a.spec.provider) for a in engine.config.accounts
            )
            assert actual_accts == [
                ("ag", "agy"),
                ("cl", "claude"),
                ("cx", "codex"),
            ]

            _install_fake_adapters(engine, clock)
            p_re = registry.accounts / ".pending-re/home"
            write_claude_login(
                p_re,
                uuid="cl-1",
                email="cl@example.invalid",
                token="FAKE-relogin-live",
                expires_at=2_500_000_000_000,
            )
            res_re = registry.save("g@example.invalid", "test.invalid", p_re, "claude")
            assert res_re == ("relogin", "cl@example.invalid")
            reloaded_cred = json.loads(
                (registry.accounts / "cl/home/.credentials.json").read_bytes()
            )
            assert (
                reloaded_cred["claudeAiOauth"]["accessToken"]
                == "FAKE-relogin-live-access"
            )
        finally:
            daemon.stop()
            engine.close()
