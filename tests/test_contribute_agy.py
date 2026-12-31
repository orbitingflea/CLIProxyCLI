"""Tests for Antigravity (`agy`) login, cleanup, adoption, and HTTP flows."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from _contribute_helpers import (
    StubManagementServer,
    agy_token_doc,
    extract_nonce,
    make_test_settings,
    post_json,
    running_server,
    scratch_dir,
    unix_request,
    write_agy_token,
    write_pool_config,
)

from cliproxycli.contribute.agy import (
    CALLBACK,
    AgyLogin,
    clean_agy_home,
    prepare_agy,
)
from cliproxycli.contribute.registry import Registry
from cliproxycli.providers.agy import TOKEN_FILE
from cliproxycli.providers.base import token_hash
from cliproxycli.tokens import PLACEHOLDER_AGY_REFRESH_TOKEN

STATE = "state-AgyLogin12345678"
CODE = "4/0A_FAKE-agy-code"
AUTH_URL = (
    "https://accounts.google.com/o/oauth2/auth?"
    "response_type=code&client_id=test"
    "&redirect_uri=https%3A%2F%2Fantigravity.google%2Foauth-callback"
    f"&code_challenge=abc&code_challenge_method=S256&state={STATE}"
)


def _fake_agy(root: Path, name: str, bad_url: str = "") -> tuple[str, ...]:
    doc = agy_token_doc("Agy.User@Example.invalid", "FAKE-agy-tok")
    script = root / f"fake-agy-{name}.py"
    script.write_text(
        "import json, os, pathlib, sys, time\n"
        "assert os.environ['AGY_CLI_FORCE_FILE_TOKEN_STORAGE'] == '1'\n"
        "assert os.environ['AGY_ACP_FORCE_FILE_TOKEN_STORAGE'] == '1'\n"
        "assert os.environ['AGY_CLI_DISABLE_AUTO_UPDATE'] == 'true'\n"
        "assert os.environ['BROWSER'] == '/bin/true'\n"
        "assert sys.argv[1:] == ['acp', '--login', '--disable-telemetry'], sys.argv\n"
        f"url = {bad_url or AUTH_URL!r}\n"
        f"if {bool(bad_url)!r}:\n"
        "    print(url, flush=True); sys.exit(0)\n"
        "sys.stdout.write('\\x1b[32m' + url[:-5]); sys.stdout.flush()\n"
        "time.sleep(0.02)\n"
        "sys.stdout.write(url[-5:] + '\\x1b[0m\\n'); sys.stdout.flush()\n"
        "line = sys.stdin.readline().strip()\n"
        "if not line:\n"
        "    sys.exit(1)\n"
        "home = pathlib.Path(os.environ['HOME'])\n"
        f"target = home / {TOKEN_FILE!r}\n"
        "target.parent.mkdir(parents=True, exist_ok=True)\n"
        f"target.write_text({json.dumps(doc)!r})\n"
        "(target.parent / 'cli.log').write_text('log')\n"
        "(home / '.cache').mkdir(exist_ok=True)\n",
        encoding="utf-8",
    )
    return (sys.executable, str(script))


def _clutter(home: Path) -> None:
    cli = (home / TOKEN_FILE).parent
    (cli / "conversation_summaries.db").write_text("db", encoding="utf-8")
    (cli / "log").mkdir()
    (cli / "log/cli.log").write_text("log", encoding="utf-8")
    (home / ".gemini/settings.json").write_text("{}", encoding="utf-8")
    (home / ".gemini/link").symlink_to("/bin/sh")
    (home / ".cache").mkdir()
    (home / "stray").symlink_to("/etc")


def test_agy_login_url_validation_code_and_callback() -> None:
    with scratch_dir("agy-login-") as name:
        root = Path(name)
        login = AgyLogin(
            make_test_settings(root, agy_login_argv=_fake_agy(root, "ok")),
            root / "accounts/.pending-1/home",
        )
        try:
            assert login.authorize() == AUTH_URL
            assert login.state == STATE
            cb_ok = f"{CALLBACK}?state={STATE}&code={CODE}"
            assert login.accepts(CODE)
            assert login.accepts(cb_ok)
            for bad in (
                "",
                " " + CODE,
                f"{CALLBACK}?state=wrong-state&code={CODE}",
                f"{CALLBACK}?state={STATE}&code=",
                f"{CALLBACK}?state={STATE}&code={CODE}#frag",
                f"https://evil.invalid/oauth-callback?state={STATE}&code={CODE}",
            ):
                assert not login.accepts(bad), bad
            login.submit(cb_ok)
            assert (login.home / TOKEN_FILE).is_file()
        finally:
            login.stop()

        for bad_url in (
            AUTH_URL.replace("accounts.google.com", "evil.invalid"),
            AUTH_URL.replace("S256", "plain"),
            AUTH_URL.replace(STATE, "short"),
            AUTH_URL.replace("antigravity.google", "evil.invalid"),
        ):
            bad_login = AgyLogin(
                make_test_settings(
                    root, agy_login_argv=_fake_agy(root, "bad", bad_url=bad_url)
                ),
                root / "accounts/.pending-bad/home",
            )
            with pytest.raises(RuntimeError, match="login unavailable"):
                bad_login.authorize()


def test_agy_register_cleanup_relogin_and_symlink_rejection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    reloads: list[bool] = []
    refreshes: list[str] = []
    registry = Registry(
        pool_cfg,
        tmp_path / "intake",
        lambda: reloads.append(True),
        refresh_account=refreshes.append,
    )
    pending = registry.accounts / ".pending-new/home"
    write_agy_token(pending, email="New.User@Example.invalid", token="FAKE-new")
    _clutter(pending)
    assert registry.save("gate@example.invalid", "test.invalid", pending, "agy") == (
        "active",
        "New.User@Example.invalid",
    )
    assert reloads == [True]
    home = registry.accounts / "new-user/home"
    token = home / TOKEN_FILE
    assert [p.name for p in home.iterdir()] == [".gemini"]
    assert [p.name for p in token.parent.iterdir()] == [token.name]
    assert token.stat().st_mode & 0o777 == 0o600

    relogin_pending = registry.accounts / ".pending-relogin/home"
    write_agy_token(
        relogin_pending, email="new.user@example.INVALID", token="FAKE-relogin"
    )
    assert registry.save(
        "gate@example.invalid", "test.invalid", relogin_pending, "agy"
    ) == ("relogin", "new.user@example.INVALID")
    assert refreshes == ["new-user"]
    assert json.loads(token.read_bytes()) == agy_token_doc(
        "new.user@example.INVALID", "FAKE-relogin"
    )

    token.unlink()
    token.parent.rmdir()
    restore_pending = registry.accounts / ".pending-restore/home"
    write_agy_token(
        restore_pending, email="NEW.USER@example.invalid", token="FAKE-restore"
    )
    assert registry.save(
        "gate@example.invalid", "test.invalid", restore_pending, "agy"
    ) == ("relogin", "NEW.USER@example.invalid")
    restored_doc = json.loads(token.read_bytes())
    assert restored_doc["token"]["access_token"] == "ya29.FAKE-restore"

    with sqlite3.connect(registry.database) as db:
        rows = db.execute(
            "select pool_id, phase, provider, account_uuid from contributions "
            "order by record_id"
        ).fetchall()
    assert rows == [
        ("new-user", "active", "agy", "new.user@example.invalid"),
        ("new-user", "relogin", "agy", "new.user@example.invalid"),
        ("new-user", "relogin", "agy", "new.user@example.invalid"),
    ]
    assert b"FAKE-restore" not in registry.database.read_bytes()

    other_src = tmp_path / "other-src"
    write_agy_token(other_src, email="other@example.invalid", token="FAKE-other")
    with pytest.raises(ValueError, match="belongs to another account"):
        prepare_agy(home, other_src)

    same_src = registry.accounts / ".pending-same/home"
    write_agy_token(same_src, email="New.User@example.invalid", token="FAKE-ok")
    with caplog.at_level("INFO", logger="cliproxycli.contribute"):
        assert (
            registry.save("g@example.invalid", "test.invalid", same_src, "agy")[0]
            == "relogin"
        )
    assert token_hash("1//FAKE-ok") in caplog.text
    assert token_hash("1//FAKE-restore") in caplog.text
    assert "FAKE-" not in caplog.text

    linked_home = tmp_path / "linked-home"
    (linked_home / ".gemini/antigravity-cli").mkdir(parents=True)
    (linked_home / TOKEN_FILE).symlink_to(same_src / TOKEN_FILE)
    with pytest.raises(ValueError, match="symlink in agy home"):
        clean_agy_home(linked_home)


@pytest.mark.parametrize(
    "case", ["token", "cli", "gemini", "dummy", "email", "access", "missing"]
)
def test_agy_rejects_symlinks_and_bad_tokens(tmp_path: Path, case: str) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    before = pool_cfg.read_bytes()
    pending = registry.accounts / ".pending-bad/home"
    real = tmp_path / "real"
    write_agy_token(real)
    if case in ("token", "cli", "gemini"):
        pending.mkdir(parents=True)
        part = {"token": TOKEN_FILE, "cli": ".gemini/antigravity-cli"}.get(
            case, ".gemini"
        )
        link_path = pending / part
        link_path.parent.mkdir(parents=True, exist_ok=True)
        link_path.symlink_to(real / part)
        expected = "symlink in agy home"
    elif case == "missing":
        (pending / ".gemini/antigravity-cli").mkdir(parents=True)
        expected = "missing login"
    else:
        doc = agy_token_doc()
        if case == "dummy":
            doc["token"]["refresh_token"] = PLACEHOLDER_AGY_REFRESH_TOKEN
        elif case == "access":
            doc["token"]["access_token"] = ""
        else:
            doc["id_token_email"] = "bad email@example.invalid"
        write_agy_token(pending)
        (pending / TOKEN_FILE).write_text(json.dumps(doc), encoding="utf-8")
        expected = "invalid identity" if case == "email" else "missing login"
    with pytest.raises(ValueError, match=expected):
        registry.save("gate@example.invalid", "test.invalid", pending, "agy")
    assert pool_cfg.read_bytes() == before


def test_agy_http_add_and_relogin_end_to_end() -> None:
    with (
        closing(StubManagementServer()) as stub,
        scratch_dir("agy-http-") as name,
    ):
        root = Path(name)
        settings = make_test_settings(
            root,
            agy_login_argv=_fake_agy(root, "http"),
            management_url=stub.base_url,
        )
        with running_server(settings):
            sock = settings.socket
            st, page, hdrs = unix_request(sock, "GET", "/add-account/agy")
            assert st == 200 and b"Add an Antigravity account" in page
            assert hdrs["Cache-Control"] == "no-store"

            for expected in ("added", "logged in again"):
                nonce = extract_nonce(unix_request(sock, "GET", "/add-account/agy")[1])
                st_start, data = post_json(sock, "agy/start", {"nonce": nonce})
                assert st_start == 200 and data == {"url": AUTH_URL}
                st_sub, res = post_json(
                    sock, "agy/submit", {"nonce": nonce, "code": CODE}
                )
                assert st_sub == 200
                assert res == {
                    "result": expected,
                    "email": "Agy.User@Example.invalid",
                }
            assert [c[0] for c in stub.calls] == [
                "/v1/management/reload",
                "/v1/management/accounts/agy-user/refresh",
            ]
