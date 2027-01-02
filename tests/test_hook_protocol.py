"""Tests for hook CLI, platform guard, direct mode, sticky account, and release."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    hook_cfg,
    live_hook_daemon,
    run_hook_cli,
)
from test_daemon_server import RUNNER_KEY

from cliproxycli.hook import (
    HookError,
    WatchRunner,
    prepare,
    release,
    resolve_hook_config,
    run_exec,
    run_gc,
)
from cliproxycli.hook import main as hook_cli_main
from cliproxycli.hook import protocol as proto
from cliproxycli.hook.container_links import BY_NATIVE_DIR
from cliproxycli.hook.lease_store import LAST_ACCOUNT_FILE, lease_record_path
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_NO_ACCOUNT,
    EXIT_UNSUPPORTED_PLATFORM,
    EXIT_USAGE,
)
from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage


def test_hook_cli_is_strictly_stdlib_only() -> None:
    src_dir = (Path(__file__).resolve().parents[1] / "src").resolve()
    cli_path = src_dir / "cliproxycli" / "hook" / "cli.py"
    script = (
        f"import io, sys\n"
        f"cli_path = {str(cli_path)!r}\n"
        "buf = io.StringIO()\n"
        "old_argv, old_out = sys.argv, sys.stdout\n"
        "sys.argv, sys.stdout = [cli_path, '--help'], buf\n"
        "try:\n"
        "    with open(cli_path, encoding='utf-8') as fh:\n"
        "        code = compile(fh.read(), cli_path, 'exec')\n"
        "    try:\n"
        "        exec(code, {'__name__': '__main__', '__file__': cli_path, "
        "'__package__': ''})\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0, exc.code\n"
        "    else:\n"
        "        raise AssertionError('cli --help did not exit')\n"
        "finally:\n"
        "    sys.argv, sys.stdout = old_argv, old_out\n"
        "assert 'cliproxycli-hook' in buf.getvalue()\n"
        "import cliproxycli\n"
        "import cliproxycli.hook.cli\n"
        "import cliproxycli.hook.container_gc\n"
        "core_forbidden = (\n"
        "    'h11', 'cryptography', 'starlette', 'uvicorn',\n"
        "    'fcntl', 'threading', 'shutil', 'subprocess', 'sqlite3',\n"
        "    'cliproxycli.contribute',\n"
        "    'cliproxycli.hook.terminal',\n"
        "    'cliproxycli.hook.terminal_sessions',\n"
        ")\n"
        "loaded = [m for m in core_forbidden if m in sys.modules]\n"
        "assert not loaded, f'unexpected modules: {loaded}'\n"
        "from cliproxycli import __version__\n"
        "from cliproxycli.config import Config\n"
        "from cliproxycli.hook.state import HookConfig\n"
        "from cliproxycli.hook.protocol import prepare\n"
        "assert __version__ and Config and HookConfig and prepare\n"
        "pkg_forbidden = (\n"
        "    'h11', 'cryptography', 'starlette', 'uvicorn',\n"
        "    'fcntl', 'cliproxycli.contribute',\n"
        ")\n"
        "loaded_pkg = [m for m in pkg_forbidden if m in sys.modules]\n"
        "assert not loaded_pkg, f'unexpected pkg modules: {loaded_pkg}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["gc", "marker"], "unknown_flag"),
        (["gc", "--key=marker"], "unknown_flag"),
        (["templates", "check", "marker"], "unknown_flag"),
        (["exec", "--key=marker", "--", "codex"], "unknown_flag"),
        (["exec", "--provider", "marker", "--", "codex"], "unknown_provider"),
        (["exec", "--", "KEY=marker"], "unknown_provider"),
        (["exec", "--provider", "agy", "--", "KEY=marker"], "unsupported_exec_command"),
    ],
)
def test_hook_omits_rejected_arguments(
    args: list[str], error: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"HOME": str(tmp_path), "CLIPROXYCLI_KEY": "test"}
    assert hook_cli_main(args, env=env, in_stream=io.StringIO()) == EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["error"] == error
    assert "marker" not in captured.err


@pytest.mark.parametrize(
    "argv",
    [
        ["--url", "--key", "top-secret-value", "prepare"],
        ["top-secret-value", "prepare"],
    ],
)
def test_cli_unknown_subcommand_omits_value_from_stderr(argv: list[str]) -> None:
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        argv,
        in_stream=io.StringIO("{}"),
        out_stream=out,
        err_stream=err,
    )
    assert rc == EXIT_USAGE
    assert out.getvalue() == ""
    assert "top-secret-value" not in err.getvalue()
    assert json.loads(err.getvalue()) == {"v": 1, "error": "unknown_subcommand"}


def test_non_linux_fails_fast_everywhere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = hook_cfg(tmp_path, "http://127.0.0.1:8731")
    for plat in ("darwin", "win32"):
        monkeypatch.setattr(sys, "platform", plat)
        out, err = io.StringIO(), io.StringIO()
        rc = hook_cli_main(
            ["prepare"], in_stream=io.StringIO("{}"), out_stream=out, err_stream=err
        )
        assert rc == EXIT_UNSUPPORTED_PLATFORM
        assert out.getvalue() == ""
        body = json.loads(err.getvalue())
        assert body["error"] == "unsupported_platform" and body["platform"] == plat

        with pytest.raises(HookError) as e_prep:
            prepare(cfg, {"v": 1, "session_id": "s1", "provider": "claude"})
        assert e_prep.value.exit_code == EXIT_UNSUPPORTED_PLATFORM

        with pytest.raises(HookError) as e_rel:
            release(cfg, {"v": 1, "lease_id": "s1", "lease_epoch": 1})
        assert e_rel.value.exit_code == EXIT_UNSUPPORTED_PLATFORM

        with pytest.raises(HookError) as e_gc:
            run_gc(cfg)
        assert e_gc.value.exit_code == EXIT_UNSUPPORTED_PLATFORM

        with pytest.raises(HookError) as e_watch:
            WatchRunner(cfg).run(io.StringIO(""))
        assert e_watch.value.exit_code == EXIT_UNSUPPORTED_PLATFORM

        with pytest.raises(HookError) as e_exec:
            run_exec(cfg, ["claude", "-p", "hi"], {})
        assert e_exec.value.exit_code == EXIT_UNSUPPORTED_PLATFORM


def test_resolve_hook_config_precedence_and_gc_cli(tmp_path: Path) -> None:
    home = tmp_path / "u"
    cfg_dir = home / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    kf = tmp_path / "k.txt"
    kf.write_text("file-key\n", encoding="utf-8")
    kf.chmod(0o600)
    (cfg_dir / "hook.json").write_text(
        json.dumps(
            {
                "url": "http://127.0.0.1:9001",
                "proxy_url": "http://127.0.0.1:9002",
                "key_file": str(kf),
                "containers_dir": str(tmp_path / "file-c"),
            }
        ),
        encoding="utf-8",
    )
    c1 = resolve_hook_config(env={"HOME": str(home)})
    assert c1.server_url == "http://127.0.0.1:9001"
    assert c1.proxy_url == "http://127.0.0.1:9002"
    assert c1.client_key == "file-key"
    assert "file-key" not in repr(c1)

    c2 = resolve_hook_config(
        {"url": "http://127.0.0.1:9101", "proxy_url": "http://127.0.0.1:9102"},
        env={
            "HOME": str(home),
            "CLIPROXYCLI_URL": "http://127.0.0.1:9051",
            "CLIPROXYCLI_KEY": "env-key",
        },
    )
    assert c2.server_url == "http://127.0.0.1:9101"
    assert c2.proxy_url == "http://127.0.0.1:9102"
    assert c2.client_key == "env-key"

    with pytest.raises(HookError) as missing:
        resolve_hook_config(env={"HOME": str(tmp_path / "empty-home")})
    assert missing.value.exit_code == EXIT_USAGE

    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        [
            "--containers-dir",
            str(tmp_path / "gc-c"),
            "gc",
            "--dry-run",
            "--max-age-s",
            "0",
        ],
        out_stream=out,
        err_stream=err,
    )
    assert rc == 0 and json.loads(out.getvalue())["dry_run"] is True


def test_prepare_sticky_account_and_fork_isolation(tmp_path: Path) -> None:
    det_pol = {"alpha_long": 100.0, "alpha_short": 100.0, "alpha_call": 100.0}
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "cl-2")},
    ]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(policy=det_pol)) as (
        clock,
        eng,
        daemon,
    ):

        def _set_usage(u1: float, u2: float) -> None:
            with eng.lock:
                for aid, used in (("cl-1", u1), ("cl-2", u2)):
                    eng.snapshots[aid] = UsageSnapshot(
                        aid,
                        "claude",
                        "healthy",
                        clock(),
                        QuotaWindows(WindowUsage(used, clock() + 3600.0)),
                    )

        _set_usage(0.05, 0.80)
        hcfg = hook_cfg(tmp_path, daemon.base_url)

        rc1, p1 = run_hook_cli(
            hcfg,
            "prepare",
            {"v": 1, "session_id": "s1", "provider": "claude", "lane": "long"},
        )
        assert rc1 == 0 and "proxy_mode" not in p1
        assert [ls.account_id for ls in eng.active_leases()] == ["cl-1"]
        tok1 = json.loads(
            (Path(p1["host_config_dir"]) / ".credentials.json").read_text("utf-8")
        )["claudeAiOauth"]["accessToken"]
        assert "real-cl-1" not in tok1

        rc_rel, rel1 = run_hook_cli(
            hcfg, "release", {**p1, "native_session_id": "nat-1"}
        )
        assert rc_rel == 0 and rel1["status"] == "released"

        # Flip headroom so fresh picks go to cl-2, while resume sticks to cl-1.
        _set_usage(0.80, 0.05)
        p_res = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "s2",
                "provider": "claude",
                "ephemeral": True,
                "resume_id": "nat-1",
            },
        )
        assert p_res["host_config_dir"] == p1["host_config_dir"]
        assert [ls.account_id for ls in eng.active_leases()] == ["cl-1"]
        release(hcfg, {**p_res, "native_session_id": "nat-1"})

        # Fork does NOT inherit cl-1 and selects cl-2.
        p_fork = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "fork-1",
                "provider": "claude",
                "resume_id": "nat-1",
                "fork_source_dir": p1["host_config_dir"],
            },
        )
        assert p_fork["host_config_dir"] != p1["host_config_dir"]
        assert [ls.account_id for ls in eng.active_leases()] == ["cl-2"]
        assert (Path(p1["host_config_dir"]).parent / LAST_ACCOUNT_FILE).is_file()

        rc_no, err_no = run_hook_cli(
            hcfg,
            "prepare",
            {"v": 1, "session_id": "no-ag", "provider": "agy", "lane": "call"},
        )
        assert rc_no == EXIT_NO_ACCOUNT and err_no["error"] == "no_available_account"


def test_release_clears_lease_and_token_when_native_link_fails(tmp_path: Path) -> None:
    account = {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")}
    with live_hook_daemon(tmp_path, [account]) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        launch = prepare(cfg, {"v": 1, "session_id": "job", "provider": "agy"})
        token = (
            Path(launch["host_config_dir"]) / "antigravity-cli/antigravity-oauth-token"
        )
        assert token.is_file()
        (Path(cfg.containers_root) / BY_NATIVE_DIR).touch()

        rc, result = run_hook_cli(
            cfg, "release", {**launch, "native_session_id": "nat"}
        )

        assert rc == 0 and result["status"] == "released"
        assert eng.active_leases() == []
        assert not token.exists()
        assert not Path(lease_record_path(cfg.containers_root, "job")).exists()


def test_release_outage_ttl_epoch_fencing_and_prepare_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    accounts = [
        {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (clock, eng, daemon):
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        # 1. TTL prune on daemon -> local release still cleans ephemeral container.
        p_ttl = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "ttl-cl",
                "provider": "claude",
                "ephemeral": True,
            },
        )
        clock.t += eng.config.lease_ttl_s + 10.0
        eng.tick()
        rel_ttl = release(hcfg, p_ttl)
        assert rel_ttl["status"] == "stale_ignored" and rel_ttl["cleaned"] is True
        assert not Path(p_ttl["host_config_dir"]).parent.exists()

        # 2. Failed prepare rolls back Agy token and releases daemon lease.
        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("simulated disk error")

        monkeypatch.setattr("cliproxycli.hook.protocol.save_lease_record", _boom)
        with pytest.raises(OSError, match="simulated disk error"):
            prepare(hcfg, {"v": 1, "session_id": "rb-ag", "provider": "agy"})
        monkeypatch.undo()
        rb_tok = (
            Path(hcfg.containers_root)
            / "rb-ag"
            / "gemini"
            / "antigravity-cli"
            / "antigravity-oauth-token"
        )
        assert not rb_tok.exists()
        assert eng.active_leases() == []

        # 3. Epoch fencing: stale epoch must not touch newer epoch state.
        req_fenced: dict[str, Any] = {
            "v": 1,
            "session_id": "fenced",
            "provider": "agy",
            "ephemeral": False,
        }
        p_old = prepare(hcfg, req_fenced)
        p_new = prepare(hcfg, req_fenced)
        assert p_new["lease_epoch"] > p_old["lease_epoch"]
        rel_stale = release(hcfg, {**p_old, "native_session_id": "nat-stale"})
        assert rel_stale["status"] == "stale_ignored" and rel_stale["cleaned"] is False
        stale_link = Path(hcfg.containers_root) / BY_NATIVE_DIR / "agy" / "nat-stale"
        assert not stale_link.exists()

        # 4. Daemon outage: local _by_native indexing & Agy token cleanup still run.
        p_off = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "off-ag",
                "provider": "agy",
                "ephemeral": False,
            },
        )

    ag_tok = (
        Path(p_off["host_config_dir"]) / "antigravity-cli" / "antigravity-oauth-token"
    )
    assert ag_tok.is_file()
    with pytest.raises(HookError) as err:
        release(hcfg, {**p_off, "native_session_id": "nat-off"})
    assert err.value.exit_code == EXIT_DAEMON_ERROR
    assert (Path(hcfg.containers_root) / BY_NATIVE_DIR / "agy" / "nat-off").is_symlink()
    assert not ag_tok.exists()
    assert not Path(lease_record_path(hcfg.containers_root, p_off["lease_id"])).exists()


def test_resolve_hook_config_preserves_symlink_dotdot_and_rejects_empty_timeout(
    tmp_path: Path,
) -> None:
    real_parent = tmp_path / "real"
    child = real_parent / "child"
    child.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(child)
    cfg = resolve_hook_config(
        {
            "home": str(alias / ".." / "home"),
            "containers_dir": str(alias / ".." / "containers"),
        },
        env={},
        require_key=False,
    )
    assert cfg.host_home == str(real_parent / "home")
    assert cfg.containers_root == str(real_parent / "containers")

    link_home = tmp_path / "link-home"
    link_home.symlink_to(real_parent)
    logical = resolve_hook_config(
        {"home": str(link_home)},
        env={},
        require_key=False,
    )
    assert logical.host_home == str(link_home)
    assert logical.containers_root == str(link_home / ".agent-containers")

    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        ephem_cfg = resolve_hook_config(
            {
                "url": daemon.base_url,
                "home": str(alias / ".." / "home"),
                "containers_dir": str(alias / ".." / "containers"),
            },
            env={"CLIPROXYCLI_KEY": RUNNER_KEY},
        )
        launch = prepare(
            ephem_cfg,
            {
                "v": 1,
                "session_id": "dotdot-ephem",
                "provider": "claude",
                "ephemeral": True,
            },
        )
        assert release(ephem_cfg, launch)["cleaned"] is True
        assert not Path(launch["host_config_dir"]).parent.exists()

    cfg_dir = tmp_path / "u" / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "hook.json").write_text('{"timeout_s": 10}', encoding="utf-8")
    with pytest.raises(HookError) as err:
        resolve_hook_config(
            {"home": str(tmp_path / "u")},
            env={"CLIPROXYCLI_TIMEOUT_S": ""},
            require_key=False,
        )
    assert err.value.exit_code == EXIT_USAGE
    assert err.value.error == "invalid_timeout_s"


def test_prepare_rolls_back_malformed_claude_response_and_release_keeps_daemon_error(
    tmp_path: Path,
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        orig_acq = proto._acquire_from_daemon

        def _bad_claude(*args: Any, **kwargs: Any) -> dict[str, Any]:
            acq = orig_acq(*args, **kwargs)
            acq["credential"] = {"provider": "claude", "payload": {}}
            return acq

        with (
            patch.object(proto, "_acquire_from_daemon", _bad_claude),
            pytest.raises(HookError) as err,
        ):
            prepare(hcfg, {"v": 1, "session_id": "bad-cred", "provider": "claude"})
        assert err.value.exit_code == EXIT_DAEMON_ERROR
        assert err.value.error == "invalid_daemon_response"
        assert eng.active_leases() == []

        p_ok = prepare(hcfg, {"v": 1, "session_id": "rel-err", "provider": "claude"})

    with (
        patch(
            "cliproxycli.hook.protocol.cleanup_local_release",
            side_effect=PermissionError("denied"),
        ),
        pytest.raises(HookError) as rel_err,
    ):
        release(hcfg, p_ok)
    assert rel_err.value.exit_code == EXIT_DAEMON_ERROR
    assert rel_err.value.error == "daemon_unreachable"


@pytest.mark.parametrize("mode", [0o640, 0o604])
def test_client_key_open_to_other_users_is_refused(tmp_path: Path, mode: int) -> None:
    folder = tmp_path / ".config" / "cliproxycli"
    folder.mkdir(parents=True)
    hook_json, key_file = folder / "hook.json", tmp_path / "client.key"
    key_file.write_text("file-key\n", encoding="utf-8")
    home = {"home": str(tmp_path)}

    def resolve(doc: dict[str, str], opts: dict[str, str], env: dict[str, str]) -> str:
        hook_json.write_text(json.dumps(doc), encoding="utf-8")
        return resolve_hook_config({**home, **opts}, env=env).client_key

    inline, by_file = {"key": "inline-key"}, {"key_file": str(key_file)}
    from_env = {"CLIPROXYCLI_KEY_FILE": str(key_file)}
    hook_json.touch()
    hook_json.chmod(mode)
    key_file.chmod(0o600)
    assert resolve(by_file, {}, {}) == "file-key"
    cases: list[tuple[dict[str, str], dict[str, str], dict[str, str]]] = [
        (inline, {}, {}),
        (inline, {}, {"CLIPROXYCLI_KEY": "env-key"}),
        (by_file, {}, {}),
        ({}, by_file, {}),
        ({}, {}, from_env),
    ]
    key_file.chmod(mode)
    for case in cases:
        with pytest.raises(HookError) as err:
            resolve(*case)
        assert (err.value.exit_code, err.value.error) == (
            EXIT_USAGE,
            "unsafe_file_mode",
        )
        assert "chmod 600" in err.value.details["detail"]
    hook_json.chmod(0o600)
    assert resolve(inline, {}, {}) == "inline-key"
