"""Tests for the optional standalone terminal client (`cliproxycli-hook terminal`)."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from _hook_helpers import HookDaemonSpec, live_hook_daemon
from test_daemon_server import RUNNER_KEY

SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())


def test_end_to_end_bash_with_real_daemon_and_env_sanitization(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    root = home / ".agent-containers"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    out_file = tmp_path / "observed.json"

    hook_script = bin_dir / "cliproxycli-hook"
    hook_script.write_text(
        f"#!/bin/sh\nexec env PYTHONPATH={shlex.quote(SRC_DIR)} "
        f'{shlex.quote(sys.executable)} -m cliproxycli.hook "$@"\n',
        encoding="utf-8",
    )
    hook_script.chmod(0o700)

    fake_codex = bin_dir / "codex"
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, uuid\n"
        "from pathlib import Path\n"
        "codex_home = Path(os.environ['CODEX_HOME'])\n"
        "if 'resume' not in sys.argv[1:]:\n"
        "    sid = str(uuid.uuid4())\n"
        "    sdir = codex_home / 'sessions/2026/01/02'\n"
        "    sdir.mkdir(parents=True, exist_ok=True)\n"
        "    roll = sdir / f'rollout-2026-01-02-{sid}.jsonl'\n"
        "    meta = {'type': 'session_meta', 'payload': {'source': 'cli'}}\n"
        "    roll.write_text(json.dumps(meta) + '\\n')\n"
        "nested = subprocess.run(\n"
        "    ['bash', '--noprofile', '-ic', 'declare -F'],\n"
        "    input='', capture_output=True, text=True, check=True,\n"
        ").stdout\n"
        f"Path({str(out_file)!r}).write_text(json.dumps({{\n"
        "    'argv': sys.argv[1:],\n"
        "    'codex_home': str(codex_home),\n"
        "    'terminal_active': os.environ.get('CLI_PROXY_TERMINAL_ACTIVE'),\n"
        "    'has_key': 'CLIPROXYCLI_KEY' in os.environ,\n"
        "    'has_url': 'CLIPROXYCLI_URL' in os.environ,\n"
        "    'nested_funcs': nested,\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o700)

    accounts = [
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "acct-cx-1")},
    ]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        _,
        daemon,
    ):
        env = {
            "HOME": str(home),
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "CLIPROXYCLI_URL": daemon.base_url,
            "CLIPROXYCLI_KEY": RUNNER_KEY,
            "CLIPROXYCLI_CONTAINERS_DIR": str(root),
        }
        subprocess.run(
            [str(hook_script), "terminal", "install"],
            env=env,
            check=True,
            capture_output=True,
        )
        run1 = subprocess.run(
            ["bash", "--noprofile", "-ic", "codex"],
            cwd=home,
            env=env,
            input="",
            capture_output=True,
            text=True,
            check=False,
        )
        assert run1.returncode == 0, (run1.stdout, run1.stderr)
        first = json.loads(out_file.read_text(encoding="utf-8"))
        assert first["terminal_active"] == "1"
        assert first["has_key"] is False
        assert first["has_url"] is False
        assert "codex" not in first["nested_funcs"]
        assert "--no-daemon" in first["argv"]

        run2 = subprocess.run(
            ["bash", "--noprofile", "-ic", "codex resume --last"],
            cwd=home,
            env=env,
            input="",
            capture_output=True,
            text=True,
            check=False,
        )
        assert run2.returncode == 0, (run2.stdout, run2.stderr)
        second = json.loads(out_file.read_text(encoding="utf-8"))
        assert second["codex_home"] == first["codex_home"]
        assert "resume" in second["argv"]
