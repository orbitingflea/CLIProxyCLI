"""Case 1 vanilla baseline runner and Codex refresh bridge for Layer 2."""

from __future__ import annotations

import json
import re
import shutil
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from cliproxycli.hook.link_check import PROVIDER_DOTDIR, PROVIDER_SUBDIR
from cliproxycli.providers.normalize import str_field
from e2e.wire_fuzz_drivers import (
    parse_claude_sid,
    run_driver,
    vanilla_opts,
)
from e2e.wire_fuzz_netns import NetnsLauncher
from e2e.wire_fuzz_proxy import CapturingDaemonBridge
from e2e.wire_fuzz_replies import FaultConfig
from e2e.wire_fuzz_rpc import _codex_access_token, run_codex_native_refresh
from e2e.wire_fuzz_seed import materialize_vanilla_container, update_vanilla_creds
from e2e.wire_fuzz_spec import WireFuzzSpec


def _refresh_tokens(launcher: NetnsLauncher, home: Path) -> dict[str, str]:
    previous = _codex_access_token(home)
    result = run_codex_native_refresh(launcher, home)
    if result.get("returncode") != 0 or result.get("error"):
        raise RuntimeError("Codex native refresh failed")
    doc = json.loads((home / "auth.json").read_text())
    tokens = doc.get("tokens") if isinstance(doc, dict) else None
    access = str_field(tokens, "access_token")
    refresh = str_field(tokens, "refresh_token")
    if not access or access == previous or not refresh:
        raise RuntimeError("Invalid Codex refresh credentials")
    return {
        "id_token": str_field(tokens, "id_token") or "",
        "access_token": access,
        "refresh_token": refresh,
    }


class Case1CodexRefreshServer:
    """Loopback HTTP refresh server backed by clean native `codex app-server`."""

    def __init__(self, launcher: NetnsLauncher, refresh_home: Path) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            def do_POST(self) -> None:
                ln = int(self.headers.get("content-length") or 0)
                if ln:
                    self.rfile.read(ln)
                try:
                    tokens = _refresh_tokens(launcher, refresh_home)
                except (RuntimeError, OSError, ValueError):
                    self.send_error(502, "Codex refresh failed")
                    return
                payload = json.dumps(tokens).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._srv = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(
            target=self._srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    def start(self) -> Case1CodexRefreshServer:
        """Start serving loopback Codex refresh requests."""
        self._thread.start()
        return self

    def stop(self) -> None:
        """Shut down and close the loopback HTTP server."""
        self._srv.shutdown()
        self._srv.server_close()


def _seed_codex_refresh_home(
    launcher: NetnsLauncher, spec: WireFuzzSpec, now_int: int
) -> Path:
    rhome = launcher.scratch / "case1-codex-refresh"
    if rhome.exists():
        shutil.rmtree(rhome)
    rhome.mkdir(parents=True)
    update_vanilla_creds(rhome, spec, now_int, 1)
    return rhome


def _setup_codex_refresh(ctx: Any, cfg_dir: Path) -> tuple[
    dict[str, str],
    bool,
    Case1CodexRefreshServer | None,
    CapturingDaemonBridge | None,
]:
    spec = ctx.spec
    if spec.provider != "codex":
        return {}, False, None, None
    if spec.token_state == "near_expiry":
        rhome = _seed_codex_refresh_home(ctx.launcher, spec, ctx.now_int)
        _refresh_tokens(ctx.launcher, rhome)
        shutil.copy2(rhome / "auth.json", cfg_dir / "auth.json")
        return {}, False, None, None
    if spec.token_state == "revoked_401":
        rhome = _seed_codex_refresh_home(ctx.launcher, spec, ctx.now_int)
        srv = Case1CodexRefreshServer(ctx.launcher, rhome).start()
        rsock = str(ctx.launcher.scratch / "ipc" / "case1-refresh.sock")
        try:
            bridge = CapturingDaemonBridge(rsock, srv.port)
            bridge.start()
        except BaseException:
            srv.stop()
            raise
        ctx.launcher.daemon_sock = rsock
        ctx.launcher.daemon_port = srv.port
        url = f"http://127.0.0.1:{srv.port}/oauth/token"
        return {"CODEX_REFRESH_TOKEN_URL_OVERRIDE": url}, True, srv, bridge
    return {}, False, None, None


def build_case_subs(ctx: Any) -> list[tuple[str, str]]:
    """Build longest-first harness-path substitution pairs for diffing."""
    spec = ctx.spec
    cfg_path_s = str(
        ctx.launcher.home
        / ".agent-containers"
        / ctx.sid
        / PROVIDER_SUBDIR[spec.provider]
    )
    work_s = str(ctx.launcher.work)
    ws_slug = re.sub(r"[^A-Za-z0-9]", "-", work_s)
    pairs = [
        (cfg_path_s, "<CFG>"),
        (str(ctx.target_home / PROVIDER_DOTDIR[spec.provider]), "<CFG>"),
        (str(ctx.launcher.scratch / "tmp"), "<TMP>"),
        (work_s, "<WORK>"),
        (ws_slug, "<WS_SLUG>"),
        (str(ctx.launcher.home), "<HOME>"),
        (ctx.sid, "<SID>"),
    ]
    pairs.sort(key=lambda x: -len(x[0]))
    return pairs


def run_case1(ctx: Any) -> dict[str, Any]:
    """Run vanilla Case 1 baseline (with clean native Codex refresh if needed)."""
    spec = ctx.spec
    croot = ctx.launcher.home / ".agent-containers"
    cfg_dir = croot / ctx.sid / PROVIDER_SUBDIR[spec.provider]
    trust_p = (
        ctx.target_home / ".codex" / "hooks.json"
        if spec.mode == "sandbox"
        else cfg_dir / "hooks.json"
    )
    start_acct = (
        2 if spec.provider == "claude" and spec.driver == "resume_switch" else 1
    )
    materialize_vanilla_container(
        cfg_dir, croot, spec, ctx.now_int, (start_acct, trust_p)
    )
    case1_faults = replace(
        ctx.faults,
        block_connect_hosts=frozenset({"ab.chatgpt.com", "play.googleapis.com"}),
    )
    ctx.proxy.reset(case1_faults)
    saved = (ctx.launcher.daemon_sock, ctx.launcher.daemon_port)
    refresh_srv: Case1CodexRefreshServer | None = None
    refresh_bridge: CapturingDaemonBridge | None = None
    try:
        extra_env, use_bridge, refresh_srv, refresh_bridge = _setup_codex_refresh(
            ctx, cfg_dir
        )
        opts = vanilla_opts(
            spec,
            (cfg_dir, ctx.target_home, ctx.ext_root),
            extra_env=extra_env,
            use_daemon_bridge=use_bridge,
        )
        res = run_driver(ctx.launcher, spec, opts)
        turn2_ran = False
        turn1_wire: dict[str, Any] | None = None
        if spec.driver == "resume_switch" and res["returncode"] == 0:
            sid = (
                parse_claude_sid(res["stdout"])
                if spec.provider == "claude"
                else res.get("session_id")
            )
            if sid:
                if start_acct != 2:
                    update_vanilla_creds(cfg_dir, spec, ctx.now_int, 2)
                turn1_wire = ctx.proxy.snapshot()
                turn2_faults = (
                    FaultConfig(block_connect_hosts=case1_faults.block_connect_hosts)
                    if case1_faults.block_connect_hosts
                    else None
                )
                ctx.proxy.reset(turn2_faults)
                res = run_driver(
                    ctx.launcher, spec, opts, prompt="follow up", resume_id=sid
                )
                turn2_ran = True
        out = {**res, "turn2_ran": turn2_ran, "wire": ctx.proxy.snapshot()}
        if turn1_wire is not None:
            out["turn1_wire"] = turn1_wire
        return out
    finally:
        ctx.launcher.daemon_sock, ctx.launcher.daemon_port = saved
        if refresh_bridge is not None:
            refresh_bridge.stop()
        if refresh_srv is not None:
            refresh_srv.stop()
