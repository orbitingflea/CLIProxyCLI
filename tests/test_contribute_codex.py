"""Tests for Codex device-code and browser-callback contribution flows."""

from __future__ import annotations

import json
import logging
import os
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from _contribute_helpers import (
    StubManagementServer,
    codex_auth_doc,
    extract_nonce,
    make_test_settings,
    poll_codex_http,
    post_json,
    running_server,
    scratch_dir,
    unix_request,
    write_codex_auth,
    write_pool_config,
)

from cliproxycli.contribute.codex import clean_codex_home, prepare_codex
from cliproxycli.contribute.codex_browser import (
    AUTH_URL,
    CodexBrowserLogin,
    _parse_authorize_url,
)
from cliproxycli.contribute.intake import Intake
from cliproxycli.contribute.registry import Registry
from cliproxycli.providers.base import token_hash
from cliproxycli.tokens import PLACEHOLDER_CODEX_REFRESH_TOKEN

STATE = "state-CodexBrowser123456"
CODE = "ac_FAKE-codex-browser-code"
AUTH_PREFIX = "https://auth.openai.com/oauth/authorize?"
REDIR_1455 = "http%3A%2F%2F127.0.0.1%3A1455%2Fauth%2Fcallback"
BANNER = (
    "\x1b[36mOpen this URL in your browser:\x1b[0m\n"
    "  https://auth.openai.com/codex/device\n\n"
    "Enter code: \x1b[1mABCD-12345\x1b[0m\n"
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cb(port: int, host: str = "127.0.0.1", qs: str = "") -> str:
    query = qs or f"code={CODE}&state={STATE}"
    return f"http://{host}:{port}/auth/callback?{query}"


def _fake_codex(root: Path, name: str = "fake", **opts: Any) -> tuple[str, ...]:
    doc = codex_auth_doc(token=opts.get("token", "FAKE-browser"))
    fixed_port = opts.get("fixed_port", 0)
    redirect_to = opts.get("redirect_to", "local")
    bad_url = opts.get("bad_url", "")
    bad_auth = opts.get("write_bad_auth", False)
    script = root / f"fake-codex-{name}.py"
    log_path = root / f"seen-{name}.json"
    script.write_text(
        "import http.server, json, os, pathlib, sys, time\n"
        "from urllib.parse import parse_qs, quote, urlsplit\n"
        "assert 'OPENAI_API_KEY' not in os.environ\n"
        "assert os.environ['CODEX_HOME'] == os.environ['HOME']\n"
        "assert os.environ['BROWSER'] == '/bin/true'\n"
        "assert os.environ['NO_COLOR'] == '1'\n"
        "home = pathlib.Path(os.environ['CODEX_HOME'])\n"
        "if sys.argv[1:] == [\n"
        "    'login', '--device-auth', '-c', 'analytics.enabled=false'\n"
        "]:\n"
        f"    sys.stdout.write({BANNER!r}); sys.stdout.flush(); time.sleep(0.05)\n"
        f"    (home / 'auth.json').write_text({json.dumps(doc)!r})\n"
        "    (home / 'log').mkdir(exist_ok=True)\n"
        "    (home / 'log/codex.log').write_text('noise')\n"
        "    sys.exit(0)\n"
        "assert sys.argv[1:] == ['login', '-c', 'analytics.enabled=false'], sys.argv\n"
        f"if {bad_url!r}:\n"
        f"    print({bad_url!r}, flush=True); sys.exit(0)\n"
        "seen, done = [], {'stop': False, 'rc': 0}\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        seen.append(self.path); p = urlsplit(self.path)\n"
        "        if p.path == '/auth/callback':\n"
        "            qs = parse_qs(p.query)\n"
        f"            if qs.get('state') != [{STATE!r}]:\n"
        "                self.send_response(400); self.end_headers(); return\n"
        f"            if qs.get('code') != [{CODE!r}]:\n"
        "                self.send_response(200)\n"
        "                self.end_headers(); done.update(rc=1, stop=True); return\n"
        f"            text = '{{broken' if {bad_auth!r} else {json.dumps(doc)!r}\n"
        "            (home / 'auth.json').write_text(text)\n"
        "            (home / 'runtime.tmp').write_text('x')\n"
        f"            if {redirect_to!r} == 'local':\n"
        "                loc = f'http://127.0.0.1:{srv.server_port}/success?ok=1'\n"
        "            else:\n"
        "                loc, done['stop'] = 'https://chatgpt.com/ok', True\n"
        "            self.send_response(302); self.send_header('Location', loc)\n"
        "            self.end_headers(); return\n"
        "        if p.path == '/success':\n"
        "            self.send_response(200); self.end_headers()\n"
        "            self.wfile.write(b'ok'); done['stop'] = True; return\n"
        "        self.send_response(404); self.end_headers()\n"
        f"srv = http.server.HTTPServer(('127.0.0.1', {fixed_port}), H)\n"
        "srv.timeout = 0.05\n"
        "raw_cb = f'http://127.0.0.1:{srv.server_port}/auth/callback'\n"
        "cb = quote(raw_cb, safe='')\n"
        f"url = '{AUTH_PREFIX}response_type=code&client_id=t'\n"
        "url += '&redirect_uri=' + cb + '&code_challenge=abc'\n"
        f"url += '&code_challenge_method=S256&state={STATE}'\n"
        "sys.stdout.write('Starting.\\n\\x1b[34m' + url[:-4])\n"
        "sys.stdout.flush(); time.sleep(0.02)\n"
        "sys.stdout.write(url[-4:] + '\\x1b[0m\\n'); sys.stdout.flush()\n"
        "while not done['stop']: srv.handle_request()\n"
        "srv.server_close()\n"
        f"pathlib.Path({str(log_path)!r}).write_text(json.dumps(seen))\n"
        "sys.exit(done['rc'])\n",
        encoding="utf-8",
    )
    return (sys.executable, str(script))


def test_codex_browser_validation_and_local_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "FAKE-inherited")
    with scratch_dir("cx-br-") as name:
        root = Path(name)
        argv = _fake_codex(root, "basic")
        login = CodexBrowserLogin(
            make_test_settings(root, codex_login_argv=argv),
            root / "accounts/.pending-1/home",
        )
        try:
            url = login.authorize()
            assert url.startswith(AUTH_PREFIX)
            port = login.callback_port
            assert 1024 <= port <= 65535 and login.state == STATE
            cb_ip = _cb(port)
            cb_host = _cb(
                port, "localhost", f"scope=openid+profile&code={CODE}&state={STATE}"
            )
            assert login.accepts(cb_ip) and login.accepts(cb_host)
            for bad in (
                "",
                CODE,
                " " + cb_ip,
                cb_ip + "\n",
                cb_ip + "#frag",
                cb_ip.replace("http://", "https://"),
                _cb(port + 1),
                _cb(port, "evil.invalid"),
                _cb(port, "u@127.0.0.1"),
                f"http://127.0.0.1:{port}/other?code={CODE}&state={STATE}",
                _cb(port, qs=f"code={CODE}&state=wrong-1234"),
                _cb(port, qs=f"code=&state={STATE}"),
                _cb(port, qs=f"code=a&code=b&state={STATE}"),
                _cb(port, qs=f"error=denied&code={CODE}&state={STATE}"),
            ):
                assert not login.accepts(bad), bad
            login.submit(cb_host)
            assert (login.home / "auth.json").is_file()
            assert json.loads((root / "seen-basic.json").read_text()) == [
                f"/auth/callback?code={CODE}&state={STATE}",
                "/success?ok=1",
            ]
        finally:
            login.stop()

        ext = CodexBrowserLogin(
            make_test_settings(
                root, codex_login_argv=_fake_codex(root, "ext", redirect_to="external")
            ),
            root / "accounts/.pending-ext/home",
        )
        try:
            ext.authorize()
            ext.submit(_cb(ext.callback_port))
            assert json.loads((root / "seen-ext.json").read_text()) == [
                f"/auth/callback?code={CODE}&state={STATE}"
            ]
        finally:
            ext.stop()


def test_codex_browser_rejects_bad_authorize_url() -> None:
    bad_urls = (
        f"{AUTH_PREFIX}response_type=token&redirect_uri={REDIR_1455}"
        f"&code_challenge=a&code_challenge_method=S256&state={STATE}",
        f"{AUTH_PREFIX}response_type=code&redirect_uri={REDIR_1455}"
        f"&code_challenge=a&code_challenge_method=plain&state={STATE}",
        f"{AUTH_PREFIX}response_type=code"
        "&redirect_uri=http%3A%2F%2F127.0.0.1%3A80%2Fauth%2Fcallback"
        f"&code_challenge=a&code_challenge_method=S256&state={STATE}",
        f"{AUTH_PREFIX}response_type=code&redirect_uri={REDIR_1455}"
        "&code_challenge=a&code_challenge_method=S256&state=short",
    )
    assert not AUTH_URL.search(b"https://evil.invalid/oauth/authorize?state=a")
    for bad_url in bad_urls:
        assert _parse_authorize_url(bad_url) is None
    with scratch_dir("cx-bad-") as name:
        root = Path(name)
        argv = _fake_codex(root, "bad", bad_url=bad_urls[0])
        login = CodexBrowserLogin(
            make_test_settings(root, codex_login_argv=argv),
            root / "accounts/.pending-1/home",
        )
        with pytest.raises(RuntimeError, match="login unavailable"):
            login.authorize()


def test_codex_browser_releases_port_after_exit() -> None:
    with scratch_dir("cx-exit-") as name:
        root = Path(name)
        argv = _fake_codex(root, fixed_port=_free_port())
        settings = make_test_settings(root, codex_login_argv=argv)

        def start(email: str) -> str:
            sock = settings.socket
            headers = {"X-Auth-Email": email}
            page = unix_request(sock, "GET", "/add-account/codex", **headers)[1]
            nonce = extract_nonce(page)
            status, _ = post_json(
                sock, "codex/browser/start", {"nonce": nonce}, **headers
            )
            assert status == 200
            return nonce

        with running_server(settings) as server:
            first = start("first@example.invalid")
            login = server.intake.transactions[first].login
            assert isinstance(login, CodexBrowserLogin)
            login.process.terminate()
            assert login.exited(5)
            start("second@example.invalid")
            assert first not in server.intake.transactions
            assert not login.home.exists()
            assert server.intake.running == 1


def test_codex_http_device_browser_coordination_and_relogin() -> None:
    with (
        closing(StubManagementServer()) as stub,
        scratch_dir("cx-http-") as name,
    ):
        root = Path(name)
        port = _free_port()
        settings = make_test_settings(
            root,
            hosts=("test.invalid", "other.invalid"),
            codex_login_argv=_fake_codex(root, "coord", fixed_port=port),
            management_url=stub.base_url,
        )
        with running_server(settings) as server:
            sock = settings.socket
            cb = _cb(port)

            st_page, page, hdrs = unix_request(sock, "GET", "/add-account/codex")
            assert st_page == 200 and b"Get login link" in page
            assert b"Get device code" in page
            assert hdrs["Cache-Control"] == "no-store"

            a1 = extract_nonce(page)
            assert post_json(sock, "codex/browser/start", {"nonce": a1})[0] == 200

            other = {"Host": "other.invalid", "Origin": "https://other.invalid"}
            nonce = extract_nonce(
                unix_request(sock, "GET", "/add-account/codex", **other)[1]
            )
            assert (
                post_json(sock, "codex/browser/start", {"nonce": nonce}, **other)[0]
                == 409
            )
            b_hdr = {"X-Auth-Email": "other@example.invalid"}
            b1 = extract_nonce(
                unix_request(sock, "GET", "/add-account/codex", **b_hdr)[1]
            )
            assert (
                post_json(sock, "codex/browser/start", {"nonce": b1}, **b_hdr)[0] == 409
            )
            dev_st, dev_data = post_json(sock, "codex/start", {"nonce": b1}, **b_hdr)
            assert dev_st == 200
            assert dev_data == {
                "url": "https://auth.openai.com/codex/device",
                "code": "ABCD-12345",
            }
            assert (
                post_json(
                    sock,
                    "codex/browser/submit",
                    {"nonce": b1, "callback": cb},
                    **b_hdr,
                )[0]
                == 403
            )
            assert poll_codex_http(sock, b1, **b_hdr) == {
                "result": "added",
                "email": "codex@example.invalid",
            }
            saved_home = settings.state / "accounts/codex/home"
            assert [p.name for p in saved_home.iterdir()] == ["auth.json"]
            assert (saved_home / "auth.json").stat().st_mode & 0o777 == 0o600

            a2 = extract_nonce(unix_request(sock, "GET", "/add-account/codex")[1])
            assert post_json(sock, "codex/browser/start", {"nonce": a2})[0] == 200
            assert (
                post_json(sock, "codex/browser/submit", {"nonce": a1, "callback": cb})[
                    0
                ]
                == 403
            )
            assert post_json(
                sock, "codex/browser/submit", {"nonce": a2, "callback": cb}
            ) == (
                200,
                {"result": "logged in again", "email": "codex@example.invalid"},
            )

            assert server.intake.running == 0
            assert server.intake.codex_browser is None
            assert not list((settings.state / "accounts").glob(".pending-*"))
            assert [c[0] for c in stub.calls] == [
                "/v1/management/reload",
                "/v1/management/accounts/codex/refresh",
            ]


def test_codex_rejects_dummy_refresh_and_symlinks(tmp_path: Path) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    reloads: list[bool] = []
    refreshes: list[str] = []
    registry = Registry(
        pool_cfg,
        tmp_path / "intake",
        lambda: reloads.append(True),
        refresh_account=refreshes.append,
    )
    pending = registry.accounts / ".pending-placeholder/home"
    write_codex_auth(pending, refresh=PLACEHOLDER_CODEX_REFRESH_TOKEN)
    with pytest.raises(ValueError, match="missing login"):
        registry.save("gate@example.invalid", "test.invalid", pending, "codex")
    pending = registry.accounts / ".pending-email/home"
    write_codex_auth(pending, email="a\nb@example.invalid")
    with pytest.raises(ValueError, match="invalid identity"):
        registry.save("gate@example.invalid", "test.invalid", pending, "codex")

    real_auth = tmp_path / "real-auth.json"
    real_auth.write_text("{}", encoding="utf-8")
    linked = registry.accounts / ".pending-link/home"
    linked.mkdir(parents=True)
    (linked / "auth.json").symlink_to(real_auth)
    with pytest.raises(OSError, match="symbolic links"):
        registry.save("gate@example.invalid", "test.invalid", linked, "codex")

    pending_ok = registry.accounts / ".pending-rt/home"
    write_codex_auth(pending_ok, account_id="acct-rt", email="rt@example.invalid")
    arg0 = pending_ok / "tmp/arg0-linux"
    arg0.mkdir(parents=True)
    (arg0 / "apply_patch").symlink_to("/bin/sh")
    saved = registry.save("gate@example.invalid", "test.invalid", pending_ok, "codex")
    assert saved == ("active", "rt@example.invalid")
    saved_home = registry.accounts / "rt/home"
    assert [p.name for p in saved_home.iterdir()] == ["auth.json"]

    (saved_home / "auth.json").unlink()
    restore = registry.accounts / ".pending-restore/home"
    write_codex_auth(
        restore, account_id="acct-rt", email="rt@example.invalid", token="FAKE-restored"
    )
    assert registry.save("gate@example.invalid", "test.invalid", restore, "codex") == (
        "relogin",
        "rt@example.invalid",
    )
    assert refreshes == ["rt"]
    assert reloads == [True]

    other_src = tmp_path / "other-src"
    write_codex_auth(other_src, account_id="acct-other", email="other@example.invalid")
    with pytest.raises(ValueError, match="belongs to another account"):
        prepare_codex(saved_home, other_src)

    with sqlite3.connect(registry.database) as db:
        rows = db.execute(
            "select pool_id, phase, provider, account_uuid "
            "from contributions order by record_id"
        ).fetchall()
    assert rows == [
        ("rt", "active", "codex", token_hash("acct-rt/user-codex-1")),
        ("rt", "relogin", "codex", token_hash("acct-rt/user-codex-1")),
    ]
    assert b"FAKE-restored" not in registry.database.read_bytes()


def test_codex_prepare_refuses_unreadable_and_repairs_corrupt(
    tmp_path: Path,
) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    first = registry.accounts / ".pending-first/home"
    write_codex_auth(first, account_id="acct-cx", email="cx@example.invalid")
    assert registry.save("g@example.invalid", "test.invalid", first, "codex")[0] == (
        "active"
    )
    saved = registry.accounts / "cx/home"
    auth = saved / "auth.json"
    pending = registry.accounts / ".pending-next/home"
    write_codex_auth(
        pending, account_id="acct-cx", email="cx@example.invalid", token="FAKE-next"
    )

    if os.geteuid() != 0:
        write_codex_auth(saved, account_id="acct-other", email="other@example.invalid")
        auth.chmod(0o000)
        try:
            with pytest.raises(OSError):
                registry.save("g@example.invalid", "test.invalid", pending, "codex")
        finally:
            auth.chmod(0o600)
        assert "acct-other" in auth.read_text(encoding="utf-8")

    auth.unlink()
    os.mkfifo(auth, 0o600)
    with pytest.raises(OSError):
        registry.save("g@example.invalid", "test.invalid", pending, "codex")
    assert auth.is_fifo()

    # Corrupt auth.json in the recorded home can still be repaired by its owner.
    auth.unlink()
    auth.write_text("{broken", encoding="utf-8")
    assert registry.save("g@example.invalid", "test.invalid", pending, "codex")[0] == (
        "relogin"
    )
    assert "FAKE-next-refresh" in auth.read_text(encoding="utf-8")

    link_target = tmp_path / "link-target"
    link_target.symlink_to(tmp_path / "real-target", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink home"):
        prepare_codex(link_target, pending)

    ownerless = tmp_path / "ownerless"
    write_codex_auth(ownerless, account_id="")
    with pytest.raises(ValueError, match="invalid identity"):
        prepare_codex(tmp_path / "empty-target", ownerless)


def test_codex_clean_refuses_symlinks(tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    write_codex_auth(victim)
    keep = victim / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    sym_home = tmp_path / "sym-home"
    sym_home.symlink_to(victim, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink in home"):
        clean_codex_home(sym_home)
    assert keep.is_file()

    sym_auth_home = tmp_path / "sym-auth-home"
    sym_auth_home.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    outside.chmod(0o644)
    (sym_auth_home / "auth.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink in home"):
        clean_codex_home(sym_auth_home)
    assert outside.stat().st_mode & 0o777 == 0o644


def test_codex_browser_never_logs_callback_or_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with scratch_dir("cx-sec-") as name:
        root = Path(name)
        argv = _fake_codex(root, "sec", token="FAKE-secret-tok", write_bad_auth=True)
        intake = Intake(make_test_settings(root, codex_login_argv=argv))
        try:
            nonce = intake.issue("gate@example.invalid", "test.invalid", "codex")
            owner = (nonce, "gate@example.invalid", "test.invalid", CodexBrowserLogin)
            login = intake.start(*owner)
            assert isinstance(login, CodexBrowserLogin)
            with caplog.at_level(logging.ERROR, "cliproxycli.contribute"):
                res = intake.submit(*owner, _cb(login.callback_port))
            assert res == {"result": "failed", "reason": "Login failed. Start again."}
            assert CODE not in caplog.text
            assert "FAKE-secret-tok" not in caplog.text
        finally:
            intake.close()
