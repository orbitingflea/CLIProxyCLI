"""End-to-end tests for proxy_mode hook integration, WatchRunner, and exec."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import parse_ndjson, wait_until, write_shim
from test_daemon_server import PROXY_KEY, RUNNER_KEY, _proxy_https_request
from test_forced_switch_proxy import _start_proxy_stack

from cliproxycli.config import parse_config
from cliproxycli.daemon import (
    CLIProxyDaemon,
    DaemonOptions,
    HttpServerLimits,
    PoolEngine,
)
from cliproxycli.hook import (
    HookConfig,
    WatchRunner,
    prepare,
    release,
    run_exec,
)
from cliproxycli.hook.container import PROXY_CA_FILE
from cliproxycli.hook.launch import (
    DEFAULT_NO_PROXY,
)


@contextlib.contextmanager
def _live_proxy_stack(
    tmp_path: Path,
) -> Generator[
    tuple[Any, PoolEngine, CLIProxyDaemon, list[dict[str, str]]], None, None
]:
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0,
            "clients": [
                {"name": "host1", "key": RUNNER_KEY, "role": "runner"},
                {"name": "sandbox1", "key": PROXY_KEY, "role": "runner"},
            ],
            "accounts": [
                {
                    "id": "cl-1",
                    "provider": "claude",
                    "home": str(tmp_path / "cl-1"),
                    "cutoff_5h": 0.90,
                    "leave_when_used_up": True,
                },
                {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
                {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
            ],
        }
    )
    with _start_proxy_stack(
        cfg,
        refresh=("cl-1",),
        daemon_options=DaemonOptions(
            http_limits=HttpServerLimits(sse_heartbeat_s=0.5),
            start_pool=False,
        ),
    ) as (daemon, eng, _ca, clock, upstream_seen):
        yield clock, eng, daemon, upstream_seen


def test_proxy_mode_prepare_tunnel_and_release_end_to_end(tmp_path: Path) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, _eng, daemon, upstream_seen):
        home = tmp_path / "machine-b-home"
        home.mkdir()
        hcfg = HookConfig(
            server_url=daemon.base_url,
            client_key=PROXY_KEY,
            containers_root=str(home / ".agent-containers"),
            host_home=str(home),
        )
        # Host mode Claude: zero real tokens on disk, real token injected by proxy.
        prep = prepare(
            hcfg,
            {"v": 1, "session_id": "px-cl", "provider": "claude", "mode": "host"},
        )
        assert "proxy_mode" not in prep
        assert prep["mounts"] == []
        assert prep["env"]["CLAUDE_CONFIG_DIR"] == prep["host_config_dir"]
        assert prep["env"]["NO_PROXY"] == DEFAULT_NO_PROXY
        assert "HTTP_PROXY" not in prep["env"]
        assert prep["env"]["CLAUDE_CODE_GZIP_REQUEST_BODIES"] == "1"
        ca_path = prep["env"]["SSL_CERT_FILE"]
        assert ca_path == os.path.join(hcfg.containers_root, PROXY_CA_FILE)
        assert Path(ca_path).is_file()
        assert "real-cl-1-v1" not in json.dumps(prep)
        cred_file = Path(prep["host_config_dir"]) / ".credentials.json"
        assert "real-cl-1-v1" not in cred_file.read_text("utf-8")
        assert "PRIVATE KEY" not in Path(ca_path).read_text("utf-8")

        code, body = _proxy_https_request(
            prep["env"]["HTTPS_PROXY"], ca_path, "api.anthropic.com", "/v1/messages"
        )
        assert code == 200
        assert json.loads(body)["auth"] == "Bearer real-cl-1-v1"
        assert upstream_seen[-1]["authorization"] == "Bearer real-cl-1-v1"

        # Sandbox mode Codex: mounts include RO proxy CA file alongside config dir.
        sb_home = str(tmp_path / "sb-home")
        prep_sb = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "px-cx-sb",
                "provider": "codex",
                "mode": "sandbox",
                "target_home": sb_home,
            },
        )
        assert {"src": ca_path, "dst": ca_path, "rw": False} in prep_sb["mounts"]
        assert prep_sb["env"]["SSL_CERT_FILE"] == ca_path
        assert "CLAUDE_CODE_GZIP_REQUEST_BODIES" not in prep_sb["env"]

        # Explicit proxy_url overrides the daemon-advertised proxy host and port.
        assert daemon.proxy_address is not None
        px_host, px_port = daemon.proxy_address
        tun_cfg = HookConfig(
            server_url=daemon.base_url,
            client_key=PROXY_KEY,
            containers_root=hcfg.containers_root,
            host_home=str(home),
            proxy_url=f"http://{px_host}:{px_port:d}",
        )
        prep_tun = prepare(
            tun_cfg,
            {"v": 1, "session_id": "px-tun", "provider": "claude", "mode": "host"},
        )
        assert f"@{px_host}:{px_port:d}" in prep_tun["env"]["HTTPS_PROXY"]

        # Release revokes proxy tunnel immediately (407).
        rel = release(
            hcfg,
            {
                "v": 1,
                "lease_id": prep["lease_id"],
                "lease_epoch": prep["lease_epoch"],
            },
        )
        assert rel["status"] == "released"
        assert (
            _proxy_https_request(
                prep["env"]["HTTPS_PROXY"], ca_path, "api.anthropic.com", "/v1/messages"
            )[0]
            == 407
        )


def test_watch_runner_report_forced_switch(tmp_path: Path) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, _eng, daemon, _upstream_seen):
        dir_home = tmp_path / "dir-home"
        dir_home.mkdir()
        dir_cfg = HookConfig(
            daemon.base_url,
            RUNNER_KEY,
            str(dir_home / ".agent-containers"),
            str(dir_home),
        )
        p_dir = prepare(
            dir_cfg,
            {"v": 1, "session_id": "w-dir", "provider": "claude", "lane": "long"},
        )
        out_dir = io.StringIO()
        w_dir = WatchRunner(dir_cfg, out_stream=out_dir, initial_backoff_s=0.05)
        w_dir.start()
        try:
            assert wait_until(lambda: daemon.hub.stream_count() >= 1, timeout_s=3.0)
            w_dir.handle_command(
                {
                    "cmd": "track",
                    "lease_id": p_dir["lease_id"],
                    "lease_epoch": p_dir["lease_epoch"],
                    "provider": "claude",
                    "host_config_dir": p_dir["host_config_dir"],
                }
            )
            w_dir.handle_command(
                {
                    "cmd": "report",
                    "lease_id": p_dir["lease_id"],
                    "lease_epoch": p_dir["lease_epoch"],
                    "five_hour": {"used_fraction": 0.95},
                }
            )
            assert wait_until(lambda: bool(out_dir.getvalue().strip()), timeout_s=3.0)
            lines = parse_ndjson(out_dir)
            assert len(lines) == 1
            assert lines[0]["event"] == "restart_required"
            assert lines[0]["reason"] == "cutoff_reached"
        finally:
            w_dir.stop()


def test_watch_runner_proxy_client_revocation(tmp_path: Path) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, eng, daemon, _upstream_seen):
        px_home = tmp_path / "px-home"
        px_home.mkdir()
        px_cfg = HookConfig(
            daemon.base_url,
            PROXY_KEY,
            str(px_home / ".agent-containers"),
            str(px_home),
        )
        p_px = prepare(
            px_cfg, {"v": 1, "session_id": "w-px", "provider": "codex", "lane": "long"}
        )
        out_px = io.StringIO()
        w_px = WatchRunner(px_cfg, out_stream=out_px, initial_backoff_s=0.05)
        w_px.handle_command(
            {
                "cmd": "track",
                "lease_id": p_px["lease_id"],
                "lease_epoch": p_px["lease_epoch"],
                "provider": "codex",
                "host_config_dir": p_px["host_config_dir"],
            }
        )
        connected = threading.Event()
        orig_sync_all = w_px._sync_all_tracked

        def _sync_and_signal() -> None:
            orig_sync_all()
            connected.set()

        with patch.object(w_px, "_sync_all_tracked", _sync_and_signal):
            w_px.start()
            try:
                assert connected.wait(timeout=10.0)
                eng.revoke_client("sandbox1")
                assert wait_until(
                    lambda: bool(out_px.getvalue().strip()), timeout_s=10.0
                )
                ev = json.loads(out_px.getvalue().splitlines()[0])
                assert ev["event"] == "restart_required"
                assert ev["reason"] == "client_revoked"
            finally:
                w_px.stop()


def test_run_exec_env_scrub_and_agy_bwrap(tmp_path: Path) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, eng, daemon, _seen):
        home = tmp_path / "exec-home"
        home.mkdir()
        fake_bin = tmp_path / "fake-bin"
        fake_bin.mkdir()
        dbus_val = "unix:path=/run/user/1000/bus"

        # Proxy-mode Codex exec scrubs CODEX_*/OPENAI_*/lowercase proxy vars.
        px_cfg = HookConfig(
            daemon.base_url, PROXY_KEY, str(home / ".agent-containers"), str(home)
        )
        cx_out = tmp_path / "cx-exec.json"
        write_shim(
            fake_bin / "codex",
            "import json, os, sys\n"
            "d = {'argv': sys.argv[1:], 'env': dict(os.environ)}\n"
            f"open({str(cx_out)!r}, 'w', encoding='utf-8').write(json.dumps(d))\n",
        )
        rc = run_exec(
            px_cfg,
            ["--cwd", str(tmp_path), "--", "codex", "exec", "hi"],
            {
                "HOME": str(home),
                "PATH": str(fake_bin),
                "OPENAI_API_KEY": "leaked-key",
                "CODEX_EXTRA": "drop-me",
                "CLIPROXYCLI_KEY": "secret-runner-key",
                "CLIPROXYCLI_URL": daemon.base_url,
                "https_proxy": "http://evil:9999",
            },
        )
        assert rc == 0
        obs = json.loads(cx_out.read_text("utf-8"))
        assert obs["argv"] == ["exec", "hi", "-c", "analytics.enabled=false"]
        assert "OPENAI_API_KEY" not in obs["env"] and "CODEX_EXTRA" not in obs["env"]
        assert "CLIPROXYCLI_KEY" not in obs["env"]
        assert "CLIPROXYCLI_URL" not in obs["env"]
        assert "https_proxy" not in obs["env"]
        assert obs["env"]["HTTPS_PROXY"].startswith("http://v1.")
        assert obs["env"]["SSL_CERT_FILE"].endswith(PROXY_CA_FILE)
        assert eng.active_leases() == []

        # Direct-mode `agy acp` runs directly with native flags and keeps D-Bus.
        dir_cfg = HookConfig(
            daemon.base_url, RUNNER_KEY, str(home / ".agent-containers"), str(home)
        )
        acp_out = tmp_path / "agy-acp.json"
        write_shim(
            fake_bin / "agy",
            "import json, os, sys\n"
            "e = os.environ\n"
            "d = {'argv': sys.argv[1:], 'dbus': e.get('DBUS_SESSION_BUS_ADDRESS'), "
            "'ftok': e.get('AGY_ACP_FORCE_FILE_TOKEN_STORAGE')}\n"
            f"open({str(acp_out)!r}, 'w', encoding='utf-8').write(json.dumps(d))\n",
        )
        assert (
            run_exec(
                dir_cfg,
                ["--cwd", str(tmp_path), "--", "agy", "acp"],
                {
                    "HOME": str(home),
                    "PATH": str(fake_bin),
                    "DBUS_SESSION_BUS_ADDRESS": dbus_val,
                },
            )
            == 0
        )
        acp_obs = json.loads(acp_out.read_text("utf-8"))
        assert acp_obs["argv"][:2] == ["acp", "--gemini-dir"]
        assert acp_obs["argv"][3:] == [
            "--app-data-dir",
            "antigravity-cli",
            "--disable-telemetry",
        ]
        assert acp_obs["dbus"] == dbus_val and acp_obs["ftok"] == "1"

        # Direct-mode `agy -p` uses bwrap bind mount on ~/.gemini.
        cli_out = tmp_path / "agy-cli.json"
        write_shim(
            fake_bin / "bwrap",
            "import json, os, sys\n"
            "a = sys.argv[1:]; bi = a.index('--bind'); sep = a.index('--')\n"
            "dbus = os.environ.get('DBUS_SESSION_BUS_ADDRESS')\n"
            "d = {'dst': a[bi + 2], 'cmd': a[sep + 1:], 'dbus': dbus}\n"
            f"open({str(cli_out)!r}, 'w', encoding='utf-8').write(json.dumps(d))\n",
        )
        assert (
            run_exec(
                dir_cfg,
                ["--cwd", str(tmp_path), "--", "agy", "-p", "hi"],
                {
                    "HOME": str(home),
                    "PATH": str(fake_bin),
                    "DBUS_SESSION_BUS_ADDRESS": dbus_val,
                },
            )
            == 0
        )
        cli_obs = json.loads(cli_out.read_text("utf-8"))
        assert cli_obs["dst"] == os.path.join(str(home), ".gemini")
        assert cli_obs["cmd"] == ["agy", "-p", "hi"]
        assert cli_obs["dbus"] == dbus_val


def test_prepare_script_under_python_s_reuses_ca_bundle(tmp_path: Path) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, _eng, daemon, _seen):
        home = tmp_path / "script-home"
        home.mkdir()
        repo_root = Path(__file__).resolve().parents[1]
        cli_path = repo_root / "src" / "cliproxycli" / "hook" / "cli.py"
        base_cmd = [
            sys.executable,
            "-S",
            str(cli_path),
            "--url",
            daemon.base_url,
            "--home",
            str(home),
            "--containers-dir",
            str(home / ".agent-containers"),
            "prepare",
        ]
        env = {**os.environ, "CLIPROXYCLI_KEY": PROXY_KEY}
        ca_stat: tuple[int, int] | None = None
        for idx in range(3):
            payload = json.dumps(
                {
                    "v": 1,
                    "session_id": f"script-{idx:02d}",
                    "provider": "claude",
                    "lane": "call",
                    "mode": "host",
                    "ephemeral": True,
                }
            ).encode("utf-8")
            res = subprocess.run(
                base_cmd, input=payload, env=env, capture_output=True, check=True
            )
            out = json.loads(res.stdout.decode("utf-8"))
            assert out["v"] == 1 and "proxy_mode" not in out
            st = Path(out["env"]["SSL_CERT_FILE"]).stat()
            if ca_stat is None:
                ca_stat = (st.st_ino, st.st_mtime_ns)
            else:
                assert (st.st_ino, st.st_mtime_ns) == ca_stat


@pytest.mark.parametrize("mode", ["host", "sandbox"])
def test_prepare_with_local_forwarder_url_works_in_host_and_sandbox(
    tmp_path: Path, mode: str
) -> None:
    with _live_proxy_stack(tmp_path) as (_clock, _eng, daemon, _seen):
        home = tmp_path / f"fwd-{mode}-home"
        home.mkdir()
        hcfg = HookConfig(
            daemon.base_url,
            PROXY_KEY,
            str(home / ".agent-containers"),
            str(home),
            proxy_url="local:8734",
        )
        req: dict[str, Any] = {
            "v": 1,
            "session_id": f"fwd-{mode}",
            "provider": "claude",
            "lane": "long",
            "mode": mode,
        }
        if mode == "sandbox":
            req["target_home"] = str(home)
        out = prepare(hcfg, req)
        assert "proxy_mode" not in out
        assert out["env"]["HTTPS_PROXY"].endswith("@127.0.0.1:8734")
        assert Path(out["env"]["SSL_CERT_FILE"]).is_file()
        cred_text = (Path(out["host_config_dir"]) / ".credentials.json").read_text(
            encoding="utf-8"
        )
        assert "real-cl-1" not in cred_text
