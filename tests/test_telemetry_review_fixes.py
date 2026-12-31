"""Telemetry stays off for renamed binaries and symlinked Claude settings."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _hook_helpers import write_shim
from test_telemetry_off import _claude_adapter_with_shim, _exec_setup

from cliproxycli.hook import HookError, run_exec
from cliproxycli.hook.exec_cmd import (
    _command_kind,
    _resolve_exec_target,
)
from cliproxycli.providers.base import FAILED, OK
from cliproxycli.telemetry import enforce_claude_telemetry_settings


def test_renamed_executable_with_explicit_provider_runs_correctly(
    tmp_path: Path,
) -> None:
    seen = tmp_path / "args.json"
    shim_body = (
        "import json, sys\n"
        f"open({str(seen)!r}, 'w', encoding='utf-8')"
        ".write(json.dumps(sys.argv[1:]))\n"
    )
    with _exec_setup(tmp_path) as (hcfg, env):

        def run(provider: str, name: str, *args: str) -> list[str]:
            """Run the renamed binary `name` and return the arguments it saw."""
            shim = Path(env["PATH"]) / name
            write_shim(shim, shim_body)
            options = ["--provider", provider, "--cwd", str(tmp_path)]
            assert run_exec(hcfg, [*options, "--", str(shim), *args], env) == 0
            return json.loads(seen.read_text(encoding="utf-8"))

        args = run("agy", "agy-1.5.30", "acp")
        assert args[0] == "acp"
        assert "--gemini-dir" in args
        assert "--app-data-dir" in args
        assert "--disable-telemetry" in args

        nightly_args = run("agy", "agy-nightly", "acp", "--", "--debug")
        dd_idx = nightly_args.index("--")
        assert nightly_args[0] == "acp"
        assert "--disable-telemetry" in nightly_args[:dd_idx]
        assert "--gemini-dir" in nightly_args[:dd_idx]
        assert nightly_args[dd_idx:] == ["--", "--debug"]

        with pytest.raises(HookError) as err_info:
            run("agy", "agy-nightly", "-p", "--", "agy", "acp")
        assert err_info.value.error == "bwrap_not_found"

        assert run("codex", "codex-nightly", "exec", "--", "-prompt") == [
            "exec",
            "-c",
            "analytics.enabled=false",
            "--",
            "-prompt",
        ]
        assert run("claude", "claude-code", "-p", "hi") == ["-p", "hi"]


@pytest.mark.parametrize(
    ("cmd", "provider", "expected_kind"),
    [
        (["claude", "-p", "hi"], "claude", "cli"),
        (["codex", "exec", "--", "codex"], "codex", "cli"),
        (["codex", "acp"], "codex", "cli"),
        (["agy", "acp"], "agy", "acp"),
        (["agy", "-p", "--", "agy", "acp"], "agy", "cli"),
        (["/opt/codex-0.177", "--", "codex"], "codex", "cli"),
        (["/opt/agy-1.5.30", "-p", "--", "agy", "acp"], "agy", "cli"),
        (["/opt/antigravity", "acp", "--", "--debug"], "agy", "acp"),
        (["/opt/antigravity-1.5.30", "acp"], "agy", "acp"),
        (["/opt/claude-code", "-p", "hi"], "claude", "cli"),
    ],
)
def test_direct_and_renamed_executable_lookup(
    cmd: list[str], provider: str, expected_kind: str
) -> None:
    assert _resolve_exec_target(cmd, provider) == provider
    assert _command_kind(cmd, provider) == expected_kind


def test_daemon_claude_preserves_safe_symlinked_settings(tmp_path: Path) -> None:
    shared_settings = tmp_path / "shared-settings.json"
    shared_settings_doc = {"alwaysThinkingEnabled": True, "env": {"FOO": "bar"}}
    shared_settings.write_text(json.dumps(shared_settings_doc), encoding="utf-8")

    shared_local = tmp_path / "shared-local.json"
    shared_local_doc = {"permissions": {"allow": ["Read"]}}
    shared_local.write_text(json.dumps(shared_local_doc), encoding="utf-8")

    cl_home = tmp_path / "cl-home"
    cl_home.mkdir(mode=0o700)
    os.symlink(shared_settings, cl_home / "settings.json")
    os.symlink(shared_local, cl_home / "settings.local.json")
    adapter, cl_seen = _claude_adapter_with_shim(tmp_path, cl_home)

    snap = adapter.read_usage()
    assert snap.health == "healthy"
    assert (cl_home / "settings.json").is_symlink()
    assert os.readlink(cl_home / "settings.json") == str(shared_settings)
    assert (cl_home / "settings.local.json").is_symlink()
    assert os.readlink(cl_home / "settings.local.json") == str(shared_local)
    assert json.loads(shared_settings.read_text(encoding="utf-8")) == (
        shared_settings_doc
    )
    assert json.loads(shared_local.read_text(encoding="utf-8")) == shared_local_doc
    obs = json.loads(cl_seen.read_text(encoding="utf-8"))
    assert obs["env"] == "1"
    assert obs["settings"] == shared_settings_doc
    assert obs["local"] == shared_local_doc

    outcome, _psnap, _why = adapter.probe()
    assert outcome == OK
    assert (cl_home / "settings.json").is_symlink()
    assert (cl_home / "settings.local.json").is_symlink()


def test_daemon_claude_fails_closed_on_unsafe_symlinked_settings(
    tmp_path: Path,
) -> None:
    shared_settings = tmp_path / "shared-settings.json"
    unsafe_settings = {"alwaysThinkingEnabled": True, "env": {"DISABLE_TELEMETRY": ""}}
    shared_settings.write_text(json.dumps(unsafe_settings), encoding="utf-8")

    shared_local = tmp_path / "shared-local.json"
    shared_local.write_text(
        json.dumps({"permissions": {"allow": []}}), encoding="utf-8"
    )

    cl_home = tmp_path / "cl-home"
    cl_home.mkdir(mode=0o700)
    os.symlink(shared_settings, cl_home / "settings.json")
    os.symlink(shared_local, cl_home / "settings.local.json")
    adapter, cl_seen = _claude_adapter_with_shim(tmp_path, cl_home)

    assert adapter.read_usage().health == "unknown"
    assert not cl_seen.exists()
    assert (cl_home / "settings.json").is_symlink()
    assert json.loads(shared_settings.read_text(encoding="utf-8")) == unsafe_settings

    shared_settings.write_text(
        json.dumps({"env": {"DISABLE_TELEMETRY": "1"}}), encoding="utf-8"
    )
    unsafe_local = {"env": {"DISABLE_TELEMETRY": "0"}}
    shared_local.write_text(json.dumps(unsafe_local), encoding="utf-8")
    outcome, snap, _why = adapter.probe()
    assert outcome == FAILED and snap is None
    assert not cl_seen.exists()
    assert (cl_home / "settings.local.json").is_symlink()
    assert json.loads(shared_local.read_text(encoding="utf-8")) == unsafe_local

    broken_home = tmp_path / "cl-broken"
    broken_home.mkdir(mode=0o700)
    os.symlink(tmp_path / "missing.json", broken_home / "settings.json")
    with pytest.raises(OSError):
        enforce_claude_telemetry_settings(str(broken_home), replace_symlinks=False)
    assert (broken_home / "settings.json").is_symlink()

    fifo_target = tmp_path / "settings.fifo"
    os.mkfifo(fifo_target)
    fifo_home = tmp_path / "cl-fifo"
    fifo_home.mkdir(mode=0o700)
    os.symlink(fifo_target, fifo_home / "settings.local.json")
    with pytest.raises(OSError):
        enforce_claude_telemetry_settings(str(fifo_home), replace_symlinks=False)
    assert (fifo_home / "settings.local.json").is_symlink()
