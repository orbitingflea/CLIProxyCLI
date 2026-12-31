"""Regression tests for proxy-mode wire-fuzz `hook_exec` secret scanning (#177)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from e2e import wire_fuzz_exec as exec_mod
from e2e.wire_fuzz_netns import LaunchOpts, NetnsConfig, NetnsLauncher
from e2e.wire_fuzz_spec import WireFuzzSpec, curated_smoke_specs
from test_daemon_server import (
    PROXY_KEY,
    SIGN_KEY,
    _FakeClock,
    _install_fake_adapters,
)

from cliproxycli.config import parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.hook.state import HookConfig


def _write_shim(path: Path, body: str) -> None:
    py_path = path.with_suffix(".py")
    py_path.write_text(body, encoding="utf-8")
    path.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -S "
        f'{shlex.quote(str(py_path))} "$@"\n',
        encoding="utf-8",
    )
    os.chmod(path, 0o755)


def _make_bwrap_passthrough(bin_dir: Path) -> None:
    _write_shim(
        bin_dir / "bwrap",
        "import subprocess, sys\n"
        "idx = sys.argv.index('--')\n"
        "sys.exit(subprocess.run(sys.argv[idx + 1 :], check=False).returncode)\n",
    )


def _make_provider_shim(
    bin_dir: Path,
    provider: str,
    record_path: Path,
    containers_root: Path,
    *,
    leak_secret: str = "",
) -> None:
    body = (
        "import json, os, pathlib, sys\n"
        f"rec = pathlib.Path({str(record_path)!r})\n"
        f"leak_secret = {leak_secret!r}\n"
        f"croot = {str(containers_root)!r}\n"
        "if leak_secret:\n"
        "    cfg = os.environ.get('CLAUDE_CONFIG_DIR')\n"
        "    cfg = cfg or os.environ.get('CODEX_HOME')\n"
        "    if cfg:\n"
        "        target = pathlib.Path(cfg) / 'leaked.txt'\n"
        "    else:\n"
        "        borrows = sorted(pathlib.Path(croot).glob('borrow-*'))\n"
        "        assert borrows, 'missing ephemeral container'\n"
        "        target = borrows[0] / 'gemini' / 'leaked.txt'\n"
        "    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text(leak_secret, encoding='utf-8')\n"
        "keys = ('CLAUDE_CODE_OAUTH_TOKEN', 'OPENAI_API_KEY', 'GEMINI_API_KEY')\n"
        "rec.write_text(\n"
        "    json.dumps({\n"
        "        'argv': sys.argv,\n"
        "        'proxy': os.getenv('HTTPS_PROXY', '').startswith('http://'),\n"
        "        'disabled': os.getenv('DISABLE_TELEMETRY') == '1',\n"
        "        'gzip': os.getenv('CLAUDE_CODE_GZIP_REQUEST_BODIES'),\n"
        "        'present': [key for key in keys if key in os.environ],\n"
        "    }),\n"
        "    encoding='utf-8',\n"
        ")\n"
    )
    _write_shim(bin_dir / provider, body)


def _run_hook_exec_case(
    tmp_path: Path,
    provider: str,
    *,
    leak_secret: str = "",
) -> tuple[dict[str, Any], dict[str, Any] | None, Path]:
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "probe_s": 0,
            "clients": [
                {
                    "name": "proxy-runner",
                    "key": PROXY_KEY,
                    "role": "runner",
                }
            ],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
                {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
                {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    for aid in ("cl-1", "cx-1", "ag-1"):
        eng.refresh_account(aid)
    srv = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    ).start()
    try:
        scratch = tmp_path / "scratch"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(parents=True)
        record_path = tmp_path / "recorded.json"
        launcher = NetnsLauncher(
            NetnsConfig(
                scratch=scratch,
                ca_crt=str(tmp_path / "ca.crt"),
                proxy_sock=str(tmp_path / "proxy.sock"),
                bin_dir=str(bin_dir),
            )
        )
        launcher.home.mkdir(parents=True, exist_ok=True)
        launcher.work.mkdir(parents=True, exist_ok=True)
        croot = launcher.home / ".agent-containers"
        _make_bwrap_passthrough(bin_dir)
        _make_provider_shim(
            bin_dir,
            provider,
            record_path,
            croot,
            leak_secret=leak_secret,
        )
        spec = WireFuzzSpec(
            case_id=f"test_177_px_{provider}_hook_exec",
            seed=177,
            provider=provider,
            mode="host",
            driver="hook_exec",
            pollute_caller_env=True,
            prompt="ping 177",
        )
        secret_tok = f"REAL-SECRET-{provider}-177"
        ctx = exec_mod._CaseCtx(
            spec=spec,
            launcher=launcher,
            proxy=mock.MagicMock(),
            bridge=mock.MagicMock(),
            cred_proxy_bridge=None,
            hcfg=HookConfig(
                srv.base_url,
                PROXY_KEY,
                str(croot),
                str(launcher.home),
            ),
            eng=eng,
            cfg_path=tmp_path / "config.toml",
            state_dir=state_dir,
            sid="sid-177",
            target_home=launcher.home,
            ext_root=tmp_path / "ext",
            faults=mock.MagicMock(),
            secrets=(secret_tok,),
            now_int=int(clock()),
        )

        def _direct_oneshot(
            lchr: NetnsLauncher,
            cmd: list[str],
            opts: LaunchOpts,
        ) -> dict[str, Any]:
            env = lchr.clean_env(lchr.home)
            if opts.extra_env:
                env.update(opts.extra_env)
            proc = subprocess.run(
                cmd,
                cwd=str(lchr.work),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=45.0,
                check=False,
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }

        with mock.patch.object(exec_mod, "run_oneshot", side_effect=_direct_oneshot):
            res = exec_mod._run_case2_hook_exec(ctx)
        recorded = (
            json.loads(record_path.read_text(encoding="utf-8"))
            if record_path.exists()
            else None
        )
        return res, recorded, croot
    finally:
        srv.stop()
        eng.close()


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_issue_177_proxy_mode_hook_exec_runs_and_preserves_telemetry_off(
    tmp_path: Path, provider: str
) -> None:
    res, recorded, _ = _run_hook_exec_case(tmp_path, provider)
    assert res["returncode"] == 0, res["stderr"]
    assert res["secret_leaked"] == ""
    assert recorded is not None
    assert recorded["proxy"]
    env = recorded["present"]
    if provider == "claude":
        assert recorded["disabled"]
        assert recorded["gzip"] == "1"
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    elif provider == "codex":
        assert "OPENAI_API_KEY" not in env
        argv = recorded["argv"]
        assert "-c" in argv and "analytics.enabled=false" in argv
    else:
        assert "GEMINI_API_KEY" not in env


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_issue_177_proxy_mode_hook_exec_detects_ephemeral_secret_leak(
    tmp_path: Path, provider: str
) -> None:
    secret_tok = f"REAL-SECRET-{provider}-177"
    res, recorded, croot = _run_hook_exec_case(
        tmp_path, provider, leak_secret=secret_tok
    )
    assert res["returncode"] == 0, res["stderr"]
    assert recorded is not None
    assert not list(croot.glob("borrow-*"))
    assert res["secret_leaked"].endswith("leaked.txt")


def test_issue_177_proxy_smoke_specs_include_hook_exec() -> None:
    specs = curated_smoke_specs(177, ("claude", "codex", "agy"))
    hook_exec_provs = {s.provider for s in specs if s.driver == "hook_exec"}
    assert {"claude", "codex"} <= hook_exec_provs
