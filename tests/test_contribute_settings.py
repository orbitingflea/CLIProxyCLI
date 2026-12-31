"""Tests for contribute settings, management API defaulting, and fail-closed checks."""

from __future__ import annotations

import json
import os
import pwd
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _contribute_helpers import (
    MGMT_KEY,
    StubManagementServer,
    make_test_settings,
    scratch_dir,
    write_pool_config,
)

from cliproxycli.contribute.settings import (
    Settings,
    management_post,
    validate_management_settings,
)


def _program(path: Path, mode: int = 0o755) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(mode)
    return str(path)


def _write_config(root: Path, *lines: str, **values: Any) -> Path:
    """Write a test-mode `contribute.toml` in `root` with `values` and extra `lines`."""
    table = {
        "mode": "test",
        "state": f"{root}/intake",
        "config": f"{root}/config.toml",
        "hosts": ["test.invalid"],
        "socket": f"{root}/http.sock",
        **values,
    }
    rows = [f"{key} = {json.dumps(value)}" for key, value in table.items()]
    path = root / "contribute.toml"
    path.write_text("\n".join([*rows, *lines, ""]), encoding="utf-8")
    return path


def test_management_defaults_from_pool_config_and_fails_closed_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=os.getuid()))
    with scratch_dir("mgmt-") as name:
        root = Path(name)
        pool_cfg = write_pool_config(root / "config.toml", root / "pool")
        intake_cfg = _write_config(root, login_argv=["/bin/true"])
        loaded = Settings.load(intake_cfg)
        assert loaded.management_url == "http://127.0.0.1:18733"
        assert loaded.management_key == MGMT_KEY
        assert MGMT_KEY not in repr(loaded)

        write_pool_config(pool_cfg, root / "pool", mgmt_key="")
        with pytest.raises(ValueError, match="management_url"):
            Settings.load(intake_cfg)


@pytest.mark.parametrize("mode", [0o640, 0o604])
def test_management_key_open_to_other_users_is_refused(
    monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    monkeypatch.setattr(pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=os.getuid()))
    with scratch_dir("mgmt-") as name:
        root = Path(name)
        write_pool_config(root / "config.toml", root / "pool")
        values = {"login_argv": ["/bin/true"]}
        _write_config(root, **values).chmod(mode)
        assert Settings.load(root / "contribute.toml").management_key == MGMT_KEY
        path = _write_config(root, **values, management_key="own-management-key")
        with pytest.raises(ValueError, match="chmod 600"):
            Settings.load(path)
        path.chmod(0o600)
        assert Settings.load(path).management_key == "own-management-key"


def test_management_override_rejects_non_loopback_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad_url in (
        "",
        "http://192.168.1.10:8733",
        "https://example.invalid",
        "http://127.0.0.1:8733/extra",
        "ftp://127.0.0.1:8733",
    ):
        with pytest.raises(ValueError, match="management_url"):
            validate_management_settings(bad_url, MGMT_KEY)

    with pytest.raises(ValueError, match="management_key"):
        validate_management_settings("http://127.0.0.1:8733", "short")

    validate_management_settings("http://[::1]:8733", MGMT_KEY)
    validate_management_settings("http://localhost:8733", MGMT_KEY)

    with (
        closing(StubManagementServer(redirect_to="http://127.0.0.1:1/steal")) as redir,
        pytest.raises(RuntimeError) as exc_info,
    ):
        management_post(redir.base_url, MGMT_KEY, "/v1/management/reload")
    assert MGMT_KEY not in str(exc_info.value)

    with (
        closing(StubManagementServer(status=502)) as failing,
        pytest.raises(RuntimeError) as exc_info2,
    ):
        management_post(failing.base_url, MGMT_KEY, "/v1/management/accounts/a/refresh")
    assert MGMT_KEY not in str(exc_info2.value)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    with closing(StubManagementServer()) as ok_stub:
        management_post(ok_stub.base_url, MGMT_KEY, "/v1/management/reload")
        assert ok_stub.calls == [("/v1/management/reload", f"Bearer {MGMT_KEY}")]


def test_test_mode_rejects_non_scratch_paths_and_unknown_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=os.getuid()))
    with scratch_dir("paths-") as name:
        root = Path(name)
        pool_cfg = write_pool_config(root / "config.toml", root / "pool")

        def load(**values: Any) -> Settings:
            return Settings.load(
                _write_config(root, login_argv=["/bin/true"], **values)
            )

        with pytest.raises(ValueError, match="contribute test scratch"):
            load(state=str(Path.home() / ".local/state/cliproxycli"))
        with pytest.raises(ValueError, match="unknown keys"):
            load(unknown_option="x")

        for provider in ("claude", "codex", "agy"):
            write_pool_config(
                pool_cfg,
                root / "pool",
                extra=(
                    f'[[accounts]]\nid = "a"\nprovider = "{provider}"\n'
                    f'home = "{Path.home()}/outside-{provider}"\n'
                ),
            )
            with pytest.raises(ValueError, match="contribute test scratch"):
                load()

        write_pool_config(
            pool_cfg,
            root / "pool",
            extra=(
                f'[[accounts]]\nid = "a"\nprovider = "codex"\n' f'home = "{root}/cx"\n'
            ),
        )
        assert load().mode == "test"


@pytest.fixture(name="production_loader")
def _production_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Settings]:
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("HOME", str(tmp_path))
    uids = {"caddy": 1001, "proxy": 1002}
    monkeypatch.setattr(
        pwd, "getpwnam", lambda user: SimpleNamespace(pw_uid=uids[user])
    )
    write_pool_config(tmp_path / "config.toml", tmp_path / "pool")

    def _load(*lines: str, **values: Any) -> Settings:
        values = {"mode": "production", **values}
        return Settings.load(_write_config(tmp_path, *lines, **values))

    return _load


@pytest.mark.parametrize("key", ["state", "config"])
def test_empty_paths_are_rejected(
    production_loader: Callable[..., Settings], key: str
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        production_loader(**{key: ""})


def test_production_defaults_peer_user_and_executable_validation(
    production_loader: Callable[..., Settings], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="invalid paths or command"):
        production_loader()

    claude = _program(tmp_path / "bin/claude")
    codex = _program(tmp_path / "bin/codex")
    agy = _program(tmp_path / "bin/agy")

    loaded = production_loader()
    assert loaded.login_argv == (claude,)
    assert loaded.codex_login_argv == (codex,)
    assert loaded.agy_login_argv == (agy,)
    assert loaded.peer_uid == 1001
    assert production_loader('peer_user = "proxy"').peer_uid == 1002

    (tmp_path / "bin/agy").unlink()
    assert production_loader().agy_login_argv == ()
    local_agy = _program(tmp_path / ".local/bin/agy")
    assert production_loader().agy_login_argv == (local_agy,)

    plain = _program(tmp_path / "plain", 0o644)
    for bad in (
        [f'login_argv = ["sh", {json.dumps(claude)}]'],
        ['login_argv = ["claude"]'],
        [f"login_argv = [{json.dumps(plain)}]"],
        [f'login_argv = [{json.dumps(claude + ".missing")}]'],
        [f"login_argv = [{json.dumps(claude)}]", '[login_env]\nFOO = "1"'],
        ['codex_login_argv = ["codex"]'],
        ['agy_login_argv = ["/bin/sh", "-c", "agy"]'],
    ):
        with pytest.raises(ValueError, match="one absolute executable"):
            production_loader(*bad)


def test_subprocess_environments_strip_secrets_and_enforce_telemetry_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "FAKE-anthropic-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "FAKE-openai-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "FAKE-gemini-secret")
    with scratch_dir("env-") as name:
        root = Path(name)
        settings = make_test_settings(
            root,
            login_env=(
                ("DISABLE_TELEMETRY", "0"),
                ("AGY_CLI_FORCE_FILE_TOKEN_STORAGE", "0"),
                ("AGY_ACP_FORCE_FILE_TOKEN_STORAGE", "0"),
                ("EXTRA_TEST", "yes"),
            ),
        )
        home = root / "private"
        claude_env = settings.claude_environment(home)
        assert "ANTHROPIC_API_KEY" not in claude_env
        assert claude_env["HOME"] == claude_env["CLAUDE_CONFIG_DIR"] == str(home)
        assert claude_env["DISABLE_TELEMETRY"] == "1"
        assert claude_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
        assert claude_env["DISABLE_AUTOUPDATER"] == "1"
        assert claude_env["EXTRA_TEST"] == "yes"

        codex_env = settings.codex_environment(home)
        assert "OPENAI_API_KEY" not in codex_env
        assert codex_env["HOME"] == codex_env["CODEX_HOME"] == str(home)
        assert codex_env["NO_COLOR"] == "1"

        agy_env = settings.agy_environment(home)
        assert "GEMINI_API_KEY" not in agy_env
        assert agy_env["HOME"] == str(home)
        assert agy_env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] == "1"
        assert agy_env["AGY_ACP_FORCE_FILE_TOKEN_STORAGE"] == "1"
        assert agy_env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
