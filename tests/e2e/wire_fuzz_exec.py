"""Single-case Case 1 vs Case 2 and A-vs-A executor for Layer 2 wire fuzzer."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.hook.container_links import TEMPLATES_DIR
from cliproxycli.hook.protocol import prepare, release
from cliproxycli.hook.state import HookConfig
from cliproxycli.proxy.server import ProxyServerOptions
from e2e.wire_fuzz_case1 import build_case_subs, run_case1
from e2e.wire_fuzz_diff import diff_wire_captures
from e2e.wire_fuzz_drivers import hook_exec_subcmd, parse_claude_sid, run_driver
from e2e.wire_fuzz_netns import LaunchOpts, NetnsConfig, NetnsLauncher, run_oneshot
from e2e.wire_fuzz_pki import RUNNER_KEY, FuzzCA
from e2e.wire_fuzz_proxy import (
    CapturingDaemonBridge,
    MitmCaptureProxy,
    make_mitm_upstream_dialer,
)
from e2e.wire_fuzz_replies import FaultConfig
from e2e.wire_fuzz_seed import (
    diff_snapshots,
    seed_home_and_templates,
    seed_pool_accounts,
    snapshot_dir,
    write_pool_config,
)
from e2e.wire_fuzz_spec import WireFuzzSpec
from e2e.wire_fuzz_verify import verify_reply_shown


@dataclass
class _CaseCtx:
    """Per-case runtime state shared between Case 1 and Case 2 helpers."""

    spec: WireFuzzSpec
    launcher: NetnsLauncher
    proxy: MitmCaptureProxy
    bridge: CapturingDaemonBridge
    cred_proxy_bridge: CapturingDaemonBridge | None
    hcfg: HookConfig
    eng: PoolEngine
    cfg_path: Path
    state_dir: Path
    sid: str
    target_home: Path
    ext_root: Path
    faults: FaultConfig
    secrets: tuple[str, ...]
    now_int: int


def _faults_for(spec: WireFuzzSpec, toks: dict[str, str]) -> FaultConfig:
    if spec.token_state != "revoked_401":
        return FaultConfig()
    if spec.provider == "codex":
        return FaultConfig(reject_codex_jwt=toks["codex"])
    if spec.provider == "claude":
        return FaultConfig(reject_claude_token=toks["claude"])
    return FaultConfig()


_HOOK_EXEC_SCAN_WRAPPER = """import json, pathlib, subprocess, sys

cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
croot = pathlib.Path(cfg["croot"])
secrets = cfg["secrets"]
out_path = pathlib.Path(cfg["out_path"])
cmd = [cfg["real_cli"], *sys.argv[2:]]


def scan() -> str:
    if not croot.exists():
        return ""
    for path in croot.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        for sec in secrets:
            if sec and sec in text:
                return str(path.relative_to(croot))
    return ""


leak = scan()
proc = subprocess.run(cmd, check=False)
if not leak:
    leak = scan()
if leak:
    out_path.write_text(leak, encoding="utf-8")
sys.exit(128 - proc.returncode if proc.returncode < 0 else proc.returncode)
"""


def _write_hook_exec_scan_wrapper(ctx: _CaseCtx, real_cli: str) -> tuple[Path, Path]:
    wrapper_py = ctx.launcher.ipc_dir / "hook_exec_scan.py"
    scan_cfg = ctx.launcher.ipc_dir / "hook_exec_scan.json"
    leak_file = ctx.launcher.ipc_dir / "hook_exec_leak.txt"
    wrapper_bin = ctx.launcher.ipc_dir / f"{ctx.spec.provider}-scan"
    if leak_file.exists():
        leak_file.unlink()
    wrapper_py.write_text(_HOOK_EXEC_SCAN_WRAPPER, encoding="utf-8")
    scan_cfg.write_text(
        json.dumps(
            {
                "croot": ctx.hcfg.containers_root,
                "secrets": list(ctx.secrets),
                "out_path": str(leak_file),
                "real_cli": real_cli,
            }
        ),
        encoding="utf-8",
    )
    wrapper_bin.write_text(
        "#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} -S "
        f'{shlex.quote(str(wrapper_py))} {shlex.quote(str(scan_cfg))} "$@"\n',
        encoding="utf-8",
    )
    os.chmod(wrapper_bin, 0o755)
    return wrapper_bin, leak_file


def _scan_dir_for_secrets(root: Path, secrets: tuple[str, ...]) -> str:
    if not root.exists():
        return ""
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        for sec in secrets:
            if sec and sec in text:
                return f"{path.relative_to(root)}"
    return ""


def _scan_secrets(ctx: _CaseCtx, croot: Path, prev: str = "") -> str:
    if prev:
        return prev
    return _scan_dir_for_secrets(croot, ctx.secrets)


def _run_case2_hook_exec(ctx: _CaseCtx) -> dict[str, Any]:
    cli_path = (
        Path(__file__).resolve().parents[2] / "src" / "cliproxycli" / "hook" / "cli.py"
    )
    sub, polluted = hook_exec_subcmd(ctx.launcher, ctx.spec)
    wrapper_bin, leak_file = _write_hook_exec_scan_wrapper(ctx, sub[0])
    exec_args: list[str] = ["exec", "--provider", ctx.spec.provider]
    sub = [str(wrapper_bin), *sub[1:]]
    cmd = [
        sys.executable,
        "-S",
        str(cli_path),
        "--url",
        ctx.hcfg.server_url,
        "--home",
        ctx.hcfg.host_home,
        "--containers-dir",
        ctx.hcfg.containers_root,
        *(["--proxy-url", ctx.hcfg.proxy_url] if ctx.hcfg.proxy_url else []),
        *exec_args,
        "--",
        *sub,
    ]
    extra_env = {
        **(polluted if ctx.spec.pollute_caller_env else {}),
        "CLIPROXYCLI_KEY": ctx.hcfg.client_key,
    }
    res = run_oneshot(
        ctx.launcher,
        cmd,
        LaunchOpts(
            mode="host",
            extra_env=extra_env,
            use_cred_proxy_bridge=True,
        ),
    )
    leaked = leak_file.read_text(encoding="utf-8").strip() if leak_file.exists() else ""
    return {**res, "turn2_ran": False, "secret_leaked": leaked}


def _prep_case2(
    ctx: _CaseCtx, sid: str, resume_id: str | None = None
) -> dict[str, Any]:
    spec = ctx.spec
    cmd_kind = (
        "acp"
        if spec.provider == "agy" and spec.driver in ("acp", "resume_switch")
        else "cli"
    )
    return prepare(
        ctx.hcfg,
        {
            "v": 1,
            "session_id": sid,
            "provider": spec.provider,
            "lane": "long",
            "cwd": str(ctx.launcher.work),
            "mode": spec.mode,
            "target_home": str(ctx.target_home) if spec.mode == "sandbox" else None,
            "command_kind": cmd_kind,
            "ephemeral": False,
            "resume_id": resume_id,
        },
    )


def _case2_opts(ctx: _CaseCtx, prep: dict[str, Any]) -> LaunchOpts:
    return LaunchOpts(
        mode=ctx.spec.mode,
        mounts=prep["mounts"],
        extra_args=prep["extra_args"],
        extra_env=prep["env"],
        target_home=ctx.target_home,
        hide_ext_root=ctx.ext_root,
        use_cred_proxy_bridge=True,
    )


def _run_case2_session(ctx: _CaseCtx) -> dict[str, Any]:
    spec = ctx.spec
    croot = ctx.launcher.home / ".agent-containers"
    prep = _prep_case2(ctx, ctx.sid)
    leaked = _scan_secrets(ctx, croot)
    res = run_driver(ctx.launcher, spec, _case2_opts(ctx, prep))
    leaked = _scan_secrets(ctx, croot, leaked)
    native = (
        parse_claude_sid(res["stdout"])
        if spec.provider == "claude"
        else res.get("session_id")
    )
    release(
        ctx.hcfg,
        {
            "v": 1,
            "lease_id": prep["lease_id"],
            "lease_epoch": prep["lease_epoch"],
            "reason": "restart" if spec.driver == "resume_switch" else "exit",
            "native_session_id": native,
        },
    )
    turn2_ran = False
    turn1_wire: dict[str, Any] | None = None
    if spec.driver == "resume_switch" and res["returncode"] == 0 and native:
        write_pool_config(
            ctx.cfg_path,
            ctx.state_dir,
            disabled={"cl-1", "cx-1", "ag-1"},
        )
        ctx.eng.reload()
        prep2 = _prep_case2(ctx, ctx.sid + "-r2", resume_id=native)
        leaked = _scan_secrets(ctx, croot, leaked)
        turn1_wire = ctx.proxy.snapshot()
        ctx.proxy.reset()
        res = run_driver(
            ctx.launcher,
            spec,
            _case2_opts(ctx, prep2),
            prompt="follow up",
            resume_id=native,
        )
        leaked = _scan_secrets(ctx, croot, leaked)
        turn2_ran = True
        release(
            ctx.hcfg,
            {
                "v": 1,
                "lease_id": prep2["lease_id"],
                "lease_epoch": prep2["lease_epoch"],
                "reason": "exit",
            },
        )
    out = {**res, "turn2_ran": turn2_ran, "secret_leaked": leaked}
    if turn1_wire is not None:
        out["turn1_wire"] = turn1_wire
    return out


def _run_case2(ctx: _CaseCtx) -> dict[str, Any]:
    croot = ctx.launcher.home / ".agent-containers"
    tpl_before = snapshot_dir(croot / TEMPLATES_DIR)
    def_before = {
        d: snapshot_dir(ctx.launcher.home / d) for d in (".claude", ".codex", ".gemini")
    }
    cl_json_before = (ctx.launcher.home / ".claude.json").read_bytes()
    ctx.proxy.reset(ctx.faults)
    res = (
        _run_case2_hook_exec(ctx)
        if ctx.spec.driver == "hook_exec"
        else _run_case2_session(ctx)
    )
    tpl_mut = diff_snapshots(tpl_before, snapshot_dir(croot / TEMPLATES_DIR))
    def_mut = (
        any(
            snapshot_dir(ctx.launcher.home / d) != before
            for d, before in def_before.items()
        )
        or (ctx.launcher.home / ".claude.json").read_bytes() != cl_json_before
    )
    secret_leaked = _scan_secrets(ctx, croot, str(res.get("secret_leaked") or ""))
    return {
        **res,
        "wire": ctx.proxy.snapshot(),
        "template_mutated": ", ".join(tpl_mut),
        "defaults_mutated": def_mut,
        "secret_leaked": secret_leaked,
    }


def _build_result(
    ctx: _CaseCtx,
    runs: tuple[dict[str, Any], dict[str, Any]],
    markers: tuple[str, ...],
    t0: float,
    *,
    is_aa: bool = False,
) -> dict[str, Any]:
    case1, case2 = runs
    spec = ctx.spec
    findings = diff_wire_captures(
        spec, runs, build_case_subs(ctx), markers=markers, is_aa=is_aa
    )
    for label, run in (("case1", case1), ("case2", case2)):
        findings.extend(verify_reply_shown(label, spec.provider, run))
    active = [f for f in findings if f.allowlisted is None]
    allowlisted = [f for f in findings if f.allowlisted is not None]
    return {
        "case_id": spec.case_id,
        "kind": "aa_self_check" if is_aa else "wire_diff",
        "spec": spec.to_dict(),
        "passed": len(active) == 0,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "case1_rc": case1["returncode"],
        "case2_rc": case2["returncode"],
        "case1_reqs": len(case1["wire"]["requests"]),
        "case2_reqs": len(case2["wire"]["requests"]),
        "case1_error": str(case1.get("error") or "")[:600],
        "case2_error": str(case2.get("error") or "")[:600],
        "case1_stderr": str(case1.get("stderr", ""))[:600],
        "case2_stderr": str(case2.get("stderr", ""))[:600],
        "findings": [f.to_dict() for f in findings],
        "active_count": len(active),
        "allowlisted_count": len(allowlisted),
    }


def _case_sid(spec: WireFuzzSpec) -> str:
    if spec.driver == "hook_exec":
        digest = hashlib.sha256(spec.case_id.encode("utf-8")).hexdigest()[:15]
        return f"sid-{digest}"
    return f"sid-{spec.case_id[:32]}"


def _start_case_stack(
    spec: WireFuzzSpec,
    scratch: Path,
    ca_dir: Path,
    bin_dir: str | None,
) -> tuple[_CaseCtx, CLIProxyDaemon, tuple[str, ...]]:
    now_int = int(time.time())
    state_dir, cfg_path = scratch / "state", scratch / "config.toml"
    ca = FuzzCA(ca_dir, scratch / "pki-cache")
    (scratch / "ipc").mkdir(parents=True, exist_ok=True)
    daemon_proxy_sock = str(scratch / "ipc" / "daemon-proxy.sock")
    proxy = MitmCaptureProxy(
        str(scratch / "ipc" / "proxy.sock"),
        ca,
        now_int,
        daemon_sock_path=daemon_proxy_sock,
        enable_tcp_upstream=True,
    )
    proxy.start()
    eng: PoolEngine | None = None
    srv: CLIProxyDaemon | None = None
    bridge: CapturingDaemonBridge | None = None
    cred_bridge: CapturingDaemonBridge | None = None
    try:
        toks, secrets = seed_pool_accounts(state_dir, cfg_path, now_int, spec)
        launcher = NetnsLauncher(
            NetnsConfig(
                scratch=scratch,
                ca_crt=str(ca.ca_crt_path),
                proxy_sock=proxy.sock_path,
                daemon_proxy_sock=daemon_proxy_sock,
                daemon_sock=str(scratch / "ipc" / "daemon.sock"),
                bin_dir=bin_dir,
            )
        )
        eng = PoolEngine(
            ConfigStore.load(cfg_path),
            options=PoolOptions(commands=launcher.provider_commands(state_dir)),
        )
        assert proxy.upstream_tcp_port is not None
        proxy_opts = ProxyServerOptions(
            upstream_dialer=make_mitm_upstream_dialer(
                proxy.upstream_tcp_port, str(ca.ca_crt_path)
            )
        )
        srv = CLIProxyDaemon(
            eng,
            options=DaemonOptions(
                port=0,
                proxy_port=0,
                proxy_options=proxy_opts,
                start_pool=False,
            ),
        ).start()
        assert srv.control_address is not None
        launcher.daemon_port = srv.control_address[1]
        bridge = CapturingDaemonBridge(launcher.daemon_sock, srv.control_address[1])
        bridge.start()
        assert srv.proxy_address is not None
        cp_sock = str(scratch / "ipc" / "cred-proxy.sock")
        cred_bridge = CapturingDaemonBridge(cp_sock, srv.proxy_address[1])
        cred_bridge.start()
        launcher.cred_proxy_sock = cp_sock
        ext_root, markers = seed_home_and_templates(
            scratch, launcher.home, launcher.work, spec
        )
    except BaseException:
        if cred_bridge is not None:
            cred_bridge.stop()
        if bridge is not None:
            bridge.stop()
        proxy.stop()
        if srv is not None:
            srv.stop()
        if eng is not None:
            eng.close()
        raise
    ctx = _CaseCtx(
        spec=spec,
        launcher=launcher,
        proxy=proxy,
        bridge=bridge,
        cred_proxy_bridge=cred_bridge,
        hcfg=HookConfig(
            srv.base_url,
            RUNNER_KEY,
            str(launcher.home / ".agent-containers"),
            str(launcher.home),
            proxy_url=f"local:{launcher.forwarder_port}",
        ),
        eng=eng,
        cfg_path=cfg_path,
        state_dir=state_dir,
        sid=_case_sid(spec),
        target_home=(
            scratch / "sandbox-home"
            if spec.mode == "sandbox" and spec.sandbox_alt_home
            else launcher.home
        ),
        ext_root=ext_root,
        faults=_faults_for(spec, toks),
        secrets=secrets,
        now_int=now_int,
    )
    return ctx, srv, markers


def _reset_run_dirs(ctx: _CaseCtx, scratch: Path) -> tuple[str, ...]:
    tmp_dir = scratch / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sb_home = scratch / "sandbox-home"
    if sb_home.exists():
        shutil.rmtree(sb_home)
    ctx.ext_root, markers = seed_home_and_templates(
        scratch, ctx.launcher.home, ctx.launcher.work, ctx.spec
    )
    return markers


def _teardown_case(
    ctx: _CaseCtx | None, srv: CLIProxyDaemon | None, scratch: Path
) -> None:
    if ctx is not None:
        if ctx.cred_proxy_bridge is not None:
            ctx.cred_proxy_bridge.stop()
        ctx.bridge.stop()
        ctx.proxy.stop()
    if srv is not None:
        srv.stop()
    if ctx is not None:
        ctx.eng.close()
    shutil.rmtree(scratch, ignore_errors=True)


def execute_wire_case(
    spec: WireFuzzSpec,
    ca_dir: Path,
    bin_dir: str | None = None,
    *,
    is_aa: bool = False,
) -> dict[str, Any]:
    """Run Case 1 vs Case 2 (or vanilla A vs A) in an isolated temp workspace."""
    t0 = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="cpxfuzz-"))
    ctx: _CaseCtx | None = None
    srv: CLIProxyDaemon | None = None
    try:
        ctx, srv, markers = _start_case_stack(spec, scratch, ca_dir, bin_dir)
        run1 = run_case1(ctx)
        markers = _reset_run_dirs(ctx, scratch)
        run2 = run_case1(ctx) if is_aa else _run_case2(ctx)
        return _build_result(ctx, (run1, run2), markers, t0, is_aa=is_aa)
    finally:
        _teardown_case(ctx, srv, scratch)
