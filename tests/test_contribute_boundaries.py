import os
import socket
import struct
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
from _contribute_helpers import (
    make_test_settings,
    scratch_dir,
    write_agy_token,
    write_claude_login,
    write_pool_config,
)

from cliproxycli.config import load_config
from cliproxycli.contribute.agy import AgyLogin, agy_home_uuid
from cliproxycli.contribute.claude import ClaudeLogin
from cliproxycli.contribute.codex import CodexLogin
from cliproxycli.contribute.codex_browser import CodexBrowserLogin
from cliproxycli.contribute.common import expandable_accounts
from cliproxycli.contribute.intake import Intake
from cliproxycli.contribute.registry import Registry
from cliproxycli.contribute.web import Server
from cliproxycli.providers.agy import TOKEN_FILE


def test_cleanup_releases_child_lock_after_leader_exit(tmp_path: Path) -> None:
    argv = (
        sys.executable,
        "-c",
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "if not os.fork(): time.sleep(15)",
    )
    login = CodexLogin(
        make_test_settings(tmp_path, codex_login_argv=argv), tmp_path / "home"
    )
    try:
        os.waitid(os.P_PID, login.process.pid, os.WEXITED | os.WNOWAIT)
        assert login.exited()
        with pytest.raises(ChildProcessError):
            os.waitid(os.P_PID, login.process.pid, os.WEXITED | os.WNOWAIT)
        assert login.exited()
        login.finish()
        login.stop()
        assert not login.reader.is_alive()
    finally:
        login.stop()


def test_scratch_validation_resolves_all_inputs(tmp_path: Path) -> None:
    with scratch_dir("paths-") as name:
        root = Path(name)
        settings = make_test_settings(root)
        (root / "link").symlink_to(tmp_path)
        write_pool_config(tmp_path / "config.toml", root / "pool")
        for invalid in (
            replace(settings, config=root / "link/config.toml"),
            replace(settings, state=root / "../other"),
        ):
            with pytest.raises(ValueError, match="scratch"):
                invalid.validate(load_config(settings.config))
            with pytest.raises(ValueError, match="scratch"):
                invalid.validate_pool_config(load_config(settings.config))
        with pytest.raises(ValueError, match="invalid mode"):
            replace(settings, mode=cast(Any, "other")).validate(
                load_config(settings.config)
            )


def test_shutdown_ends_open_logins_and_restart_reuses_socket_path() -> None:
    argv = (
        sys.executable,
        "-c",
        "import time; print('https://auth.openai.com/codex/device ABCD-1234', "
        "flush=True); time.sleep(15)",
    )
    owner = ("a@example.invalid", "test.invalid")
    with scratch_dir("shutdown-") as name:
        settings = make_test_settings(Path(name), codex_login_argv=argv)
        with Server(settings) as server:
            intake = server.intake
            intake.start(intake.issue(*owner, "codex"), *owner, CodexLogin)
            (tx,) = intake.transactions.values()
            assert tx.login is not None
            process = tx.login.process
        assert process.returncode is not None
        assert not list((settings.state / "accounts").iterdir())
        with Server(settings), socket.socket(socket.AF_UNIX) as client:
            client.connect(settings.socket)


def test_exited_logins_release_their_slot_except_a_finished_device_login() -> None:
    state = "abcdefghijklmnop"
    pkce = (
        f"response_type=code&code_challenge=a&code_challenge_method=S256&state={state}"
    )
    links = {
        "claude": "https://claude.com/cai/oauth/authorize?scope=user:profile+"
        "user:inference&redirect_uri=https%3A%2F%2Fplatform.claude.com%2Foauth%2Fcode"
        f"%2Fcallback&{pkce}",
        "codex": "https://auth.openai.com/codex/device ABCD-1234 "
        "https://auth.openai.com/oauth/authorize?redirect_uri="
        f"http%3A%2F%2Flocalhost%3A1455%2Fauth%2Fcallback&{pkce}",
        "agy": "https://accounts.google.com/o/oauth2/auth?redirect_uri="
        f"https%3A%2F%2Fantigravity.google%2Foauth-callback&{pkce}",
    }
    argv = {k: (sys.executable, "-c", f"print({v!r})") for k, v in links.items()}
    owner = ("a@example.invalid", "test.invalid")
    with scratch_dir("exited-") as name:
        settings = make_test_settings(
            Path(name),
            login_argv=argv["claude"],
            codex_login_argv=argv["codex"],
            agy_login_argv=argv["agy"],
        )
        with Server(settings) as server:
            intake = server.intake
            device = intake.issue(*owner, "codex")
            intake.start(device, *owner, CodexLogin)
            for driver in (ClaudeLogin, CodexBrowserLogin, AgyLogin):
                nonce = intake.issue(*owner, driver.provider)
                intake.start(nonce, *owner, driver)
            deadline = time.monotonic() + 15
            while intake.running > 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert intake.running == 1
            assert list(intake.transactions) == [device]
            assert len(list((settings.state / "accounts").iterdir())) == 1


def test_large_unsigned_peer_uid() -> None:
    uid = 2**31 + 1
    with scratch_dir("peer-") as name:
        peer = Mock(spec=socket.socket)
        peer.getsockopt.return_value = struct.pack("iII", 123, uid, uid)
        with Server(make_test_settings(Path(name), peer_uid=uid)) as server:
            assert server.verify_request(peer, None)


def test_inline_accounts_parse_work_excludes_unrelated_lines() -> None:
    prefix = b"".join(f'"key{i}" = [] # a note\n'.encode() for i in range(500))
    config = prefix + b"accounts = []\n"
    with patch.object(tomllib, "loads", wraps=tomllib.loads) as loads:
        converted = expandable_accounts(config)
    assert converted.startswith(prefix)
    assert "accounts" not in tomllib.loads(converted.decode())
    assert sum(len(call.args[0]) for call in loads.call_args_list) <= 2 * len(config)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_inline_accounts_parse_work_ignores_brackets_in_comments(
    newline: bytes,
) -> None:
    config = (
        b"accounts = [\n"
        + b"# note ]\n" * 500
        + b'{ id = "kept", provider = "codex", home = """one\n]\ntwo""" },\n'
        + b"] # original\npoll_interval_s = 7\n"
    ).replace(b"\n", newline)
    with patch.object(tomllib, "loads", wraps=tomllib.loads) as loads:
        converted = expandable_accounts(config)
    assert b"[[accounts]]" in converted
    assert b"# original" in converted
    assert tomllib.loads(converted.decode()) == tomllib.loads(config.decode())
    assert sum(len(call.args[0]) for call in loads.call_args_list) <= 2 * len(config)


def test_inline_account_text_in_a_string_is_untouched() -> None:
    prefix = b'state_dir = """one\naccounts = []\ntwo"""\n'
    original = prefix + b"accounts = []\n"
    converted = expandable_accounts(original)
    assert converted.startswith(prefix)
    assert tomllib.loads(converted.decode()) == tomllib.loads(prefix.decode())


def test_nested_accounts_stay_in_their_table() -> None:
    original = b"labels = [\n'[#]',\n]\n[other]\naccounts = []"
    assert expandable_accounts(original) == original


def test_agy_home_uuid_survives_a_link_loop(tmp_path: Path) -> None:
    link = tmp_path / TOKEN_FILE
    link.parent.mkdir(parents=True)
    link.symlink_to(link)
    assert agy_home_uuid(str(tmp_path)) is None


def test_unidentified_agy_login_does_not_block_other_accounts(tmp_path: Path) -> None:
    home = tmp_path / "custom"
    write_agy_token(home)
    config = write_pool_config(
        tmp_path / "config.toml",
        tmp_path / "pool",
        extra=(
            '[[accounts]]\nid = "old"\nprovider = "agy"\ndisabled = true\n'
            f'home = "{home}"\n'
        ),
    )
    registry = Registry(config, tmp_path / "state", lambda: None)
    pending = registry.accounts / ".pending-login/home"
    write_agy_token(pending)
    registry.save("gate@test.invalid", "test.invalid", pending, "agy")
    token = home / TOKEN_FILE
    missing_email = b'{"token":{}}'
    token.write_bytes(missing_email)
    with pytest.raises(ValueError):
        registry.save("gate@test.invalid", "test.invalid", pending, "agy")
    for expected in ("active", "relogin"):
        write_agy_token(pending, email="other@test.invalid")
        result = registry.save("gate@test.invalid", "test.invalid", pending, "agy")
        assert result[0] == expected
    assert token.read_bytes() == missing_email


def test_registration_expands_escaped_accounts_key(tmp_path: Path) -> None:
    config = write_pool_config(
        tmp_path / "config.toml",
        tmp_path / "pool",
        top_extra='"\\u0061ccounts" = []\n',
    )
    registry = Registry(config, tmp_path / "state", lambda: None)
    pending = registry.accounts / ".pending-login/home"
    write_claude_login(pending)
    registry.save("gate@test.invalid", "test.invalid", pending)
    assert [a.spec.id for a in load_config(config).accounts] == ["fake"]


def test_pending_home_symlink_is_rejected_before_read(tmp_path: Path) -> None:
    config = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(config, tmp_path / "state", lambda: None)
    real = tmp_path / "real"
    write_claude_login(real)
    pending = registry.new_pending()
    linked_home = pending / "home"
    linked_home.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="login must be pending"):
        registry.save("gate@test.invalid", "test.invalid", linked_home)


def test_missing_login_program_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with scratch_dir("no-login-") as name:
        root = Path(name)
        missing = root / "missing-login"
        intake = Intake(make_test_settings(root, login_argv=(str(missing),)))
        try:
            nonce = intake.issue("gate@example.invalid", "test.invalid")
            with pytest.raises(RuntimeError, match="login unavailable"):
                intake.start(nonce, "gate@example.invalid", "test.invalid", ClaudeLogin)
        finally:
            intake.close()
        assert str(missing) in caplog.text
