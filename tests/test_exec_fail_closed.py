"""Fail-closed tests for `cliproxycli-hook exec` wrapper and command validation."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from _hook_helpers import write_shim
from test_daemon_server import RUNNER_KEY

from cliproxycli.hook import HookConfig, HookError, run_exec
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.exec_cmd import _resolve_exec_target
from cliproxycli.hook.state import EXIT_USAGE


@pytest.mark.parametrize(
    ("cmd", "explicit_provider", "expected_error"),
    [
        ([], None, "missing_exec_command"),
        ([], "codex", "missing_exec_command"),
        (["codex"], "bogus", "unknown_provider"),
        (["env"], None, "unknown_provider"),
        (["env"], "codex", "unsupported_exec_command"),
        (
            ["/usr/bin/env", "-i", "PATH=/bin", "claude", "-p", "hi"],
            None,
            "unknown_provider",
        ),
        (
            ["/usr/bin/env", "-i", "PATH=/bin", "claude", "-p", "hi"],
            "claude",
            "unsupported_exec_command",
        ),
        (["env", "-SSECRET_VAL"], "codex", "unsupported_exec_command"),
        (["env", "--split-string=SECRET_VAL"], None, "unknown_provider"),
        (
            ["nice", "-n10", "codex", "exec", "--", "codex"],
            "codex",
            "unsupported_exec_command",
        ),
        (["nice", "-n10", "codex", "exec", "--", "codex"], None, "unknown_provider"),
        (["sh", "-c", "codex exec hi"], "codex", "unsupported_exec_command"),
        (["claude", "-p", "hi"], "codex", "unsupported_exec_command"),
        (["/opt/agy-1.5.30", "acp"], None, "unknown_provider"),
    ],
)
def test_exec_fails_closed_on_unsupported_wrappers_and_shapes(
    cmd: list[str], explicit_provider: str | None, expected_error: str
) -> None:
    with pytest.raises(HookError) as err_info:
        _resolve_exec_target(cmd, explicit_provider)
    err = err_info.value
    assert err.exit_code == EXIT_USAGE
    assert err.error == expected_error
    payload = json.dumps(err.to_payload())
    assert "SECRET_VAL" not in payload
    if expected_error == "unsupported_exec_command":
        assert err.details.get("detail")


def test_run_exec_and_cli_fail_closed_without_launching_or_leasing(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    launched = tmp_path / "launched.txt"
    for name in ("env", "nice", "codex", "claude"):
        write_shim(
            fake_bin / name,
            f"open({str(launched)!r}, 'w', encoding='utf-8').write('ran')\n",
        )
    hcfg = HookConfig(
        "http://127.0.0.1:1", RUNNER_KEY, str(home / ".agent-containers"), str(home)
    )
    env = {"HOME": str(home), "PATH": str(fake_bin)}
    cases: list[tuple[list[str], str]] = [
        (
            ["--provider", "codex", "--", "nice", "-n10", "codex", "exec", "hi"],
            "unsupported_exec_command",
        ),
        (
            ["--provider", "claude", "--", "/usr/bin/env", "-i", "claude", "-p", "hi"],
            "unsupported_exec_command",
        ),
        (["--provider", "codex", "--", "codexify"], "unsupported_exec_command"),
        (["--", "nice", "-n10", "codex", "exec", "hi"], "unknown_provider"),
    ]
    for rest, expected_error in cases:
        with pytest.raises(HookError) as err_info:
            run_exec(hcfg, rest, env)
        assert err_info.value.exit_code == EXIT_USAGE
        assert err_info.value.error == expected_error

        out, err_buf = io.StringIO(), io.StringIO()
        rc = hook_cli_main(
            [
                "--url",
                hcfg.server_url,
                "--containers-dir",
                hcfg.containers_root,
                "--home",
                hcfg.host_home,
                "exec",
                *rest,
            ],
            in_stream=io.StringIO(""),
            out_stream=out,
            err_stream=err_buf,
            env={**env, "CLIPROXYCLI_KEY": RUNNER_KEY},
        )
        assert rc == EXIT_USAGE
        assert out.getvalue() == ""
        body = json.loads(err_buf.getvalue())
        assert body["error"] == expected_error
        assert body.get("detail")
    assert not launched.exists()
