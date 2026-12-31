"""Interactive CLI drivers (Claude stream-json, Agy ACP, dispatch)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from cliproxycli.hook.link_check import PROVIDER_DOTDIR
from e2e.wire_fuzz_netns import LaunchOpts, NetnsLauncher, run_oneshot
from e2e.wire_fuzz_pki import AGY_MODEL
from e2e.wire_fuzz_rpc import (
    interactive_proc,
    jsonrpc_call,
    read_until,
    run_codex_app_server,
)
from e2e.wire_fuzz_spec import WireFuzzSpec

_DRIVER_TIMEOUT_S = 45.0


def run_claude_stream(
    launcher: NetnsLauncher,
    opts: LaunchOpts,
    prompt: str,
) -> dict[str, Any]:
    """Run Claude Code interactive `stream-json` protocol (Category 1)."""
    cmd = launcher.cli_cmd(
        "claude",
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
    )
    argv, env = launcher.build_bwrap(cmd, opts)
    timed_out = False
    with interactive_proc(argv, launcher.work, env) as session:
        assert session.proc.stdin is not None
        init_req = {
            "type": "control_request",
            "request_id": "init-1",
            "request": {"subtype": "initialize"},
        }
        session.proc.stdin.write(json.dumps(init_req) + "\n")
        session.proc.stdin.flush()
        deadline = time.monotonic() + _DRIVER_TIMEOUT_S
        got_init = read_until(
            session.reader,
            session.lines,
            deadline,
            lambda o: o.get("type") == "control_response"
            and o.get("response", {}).get("request_id") == "init-1",
        )
        if got_init:
            user_msg = {
                "type": "user",
                "message": {"role": "user", "content": prompt},
                "parent_tool_use_id": None,
                "session_id": "",
            }
            session.proc.stdin.write(json.dumps(user_msg) + "\n")
            session.proc.stdin.flush()
            if not read_until(
                session.reader,
                session.lines,
                deadline,
                lambda o: o.get("type") == "result",
            ):
                timed_out = time.monotonic() >= deadline
        else:
            timed_out = time.monotonic() >= deadline
    return {
        "returncode": 124 if timed_out else session.proc.returncode,
        "stdout": "\n".join(session.lines),
        "stderr": session.stderr,
    }


def run_agy_acp(
    launcher: NetnsLauncher,
    opts: LaunchOpts,
    prompt: str,
    *,
    resume_id: str | None = None,
) -> dict[str, Any]:
    """Run Agy interactive ACP protocol (Category 1)."""
    argv, env = launcher.build_bwrap(launcher.cli_cmd("agy", "acp"), opts)
    sid = resume_id or ""
    err_str: str | None = None
    with interactive_proc(argv, launcher.work, env) as session:
        try:
            deadline = time.monotonic() + _DRIVER_TIMEOUT_S
            jsonrpc_call(
                session.proc,
                session.reader,
                session.lines,
                (
                    1,
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {},
                        "clientInfo": {"name": "fuzz-acp", "version": "1.0"},
                    },
                ),
                deadline,
            )
            if resume_id is None:
                res = jsonrpc_call(
                    session.proc,
                    session.reader,
                    session.lines,
                    (2, "session/new", {"cwd": str(launcher.work), "mcpServers": []}),
                    deadline,
                )
                sid = str(res["sessionId"])
            else:
                jsonrpc_call(
                    session.proc,
                    session.reader,
                    session.lines,
                    (
                        2,
                        "session/resume",
                        {
                            "sessionId": resume_id,
                            "cwd": str(launcher.work),
                            "mcpServers": [],
                        },
                    ),
                    deadline,
                )
            jsonrpc_call(
                session.proc,
                session.reader,
                session.lines,
                (
                    3,
                    "session/prompt",
                    {"sessionId": sid, "prompt": [{"type": "text", "text": prompt}]},
                ),
                deadline,
            )
        except Exception as err:
            err_str = repr(err)
    return {
        "returncode": session.proc.returncode if err_str is None else 1,
        "session_id": sid,
        "error": err_str,
        "stdout": "\n".join(session.lines),
        "stderr": session.stderr,
    }


def vanilla_opts(
    spec: WireFuzzSpec,
    paths: tuple[Path, Path, Path],
    *,
    extra_env: dict[str, str] | None = None,
    use_daemon_bridge: bool = False,
) -> LaunchOpts:
    """Build Case 1 vanilla `LaunchOpts` matching finalized sandbox/host rules."""
    cfg_dir, target_home, ext_root = paths
    dot_dst = target_home / PROVIDER_DOTDIR[spec.provider]
    env_out = dict(extra_env or {})
    if spec.provider == "claude":
        env_out["DISABLE_TELEMETRY"] = "1"
        env_out["CLAUDE_CODE_GZIP_REQUEST_BODIES"] = "1"
    if spec.mode == "sandbox":
        if spec.provider == "claude":
            env_out["CLAUDE_CONFIG_DIR"] = str(dot_dst)
            sb_extra: list[str] = []
        elif spec.provider == "codex":
            sb_extra = ["-c", "analytics.enabled=false"]
        elif spec.driver in ("acp", "resume_switch"):
            sb_extra = ["--disable-telemetry"]
        else:
            sb_extra = []
        return LaunchOpts(
            mode="sandbox",
            mounts=[{"src": str(cfg_dir), "dst": str(dot_dst), "rw": True}],
            extra_args=sb_extra,
            extra_env=env_out or None,
            target_home=target_home,
            hide_ext_root=ext_root,
            use_daemon_bridge=use_daemon_bridge,
        )
    if spec.provider == "claude":
        env_out["CLAUDE_CONFIG_DIR"] = str(cfg_dir)
        return LaunchOpts(
            mode="host", extra_env=env_out, use_daemon_bridge=use_daemon_bridge
        )
    if spec.provider == "codex":
        env_out["CODEX_HOME"] = str(cfg_dir)
        return LaunchOpts(
            mode="host",
            extra_args=["-c", "analytics.enabled=false"],
            extra_env=env_out,
            use_daemon_bridge=use_daemon_bridge,
        )
    if spec.driver in ("acp", "resume_switch"):
        return LaunchOpts(
            mode="host",
            extra_args=[
                "--gemini-dir",
                str(cfg_dir),
                "--app-data-dir",
                "antigravity-cli",
                "--disable-telemetry",
            ],
            extra_env=env_out or None,
            use_daemon_bridge=use_daemon_bridge,
        )
    return LaunchOpts(
        mode="host",
        mounts=[{"src": str(cfg_dir), "dst": str(dot_dst), "rw": True}],
        extra_env=env_out or None,
        use_daemon_bridge=use_daemon_bridge,
    )


def parse_claude_sid(stdout: str) -> str | None:
    """Extract `session_id` from Claude JSON/NDJSON stdout lines."""
    for ln in reversed(stdout.splitlines()):
        stripped = ln.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(obj, dict):
                sid = obj.get("session_id")
                if isinstance(sid, str):
                    return sid
    return None


_POLLUTED_CALLER_ENV: dict[str, dict[str, str]] = {
    "claude": {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-POLLUTED-CALLER"},
    "codex": {"OPENAI_API_KEY": "sk-POLLUTED-CALLER"},
    "agy": {"GEMINI_API_KEY": "AIzaPOLLUTED"},
}


def _oneshot_cmd(launcher: NetnsLauncher, provider: str, prompt: str) -> list[str]:
    if provider == "claude":
        return launcher.cli_cmd("claude", "-p", prompt, "--output-format", "json")
    if provider == "codex":
        return launcher.cli_cmd(
            "codex", "exec", "--json", "--skip-git-repo-check", prompt
        )
    return launcher.cli_cmd(
        "agy", "-p", prompt, "--model", AGY_MODEL, "--output-format", "json"
    )


def hook_exec_subcmd(
    launcher: NetnsLauncher, spec: WireFuzzSpec
) -> tuple[list[str], dict[str, str]]:
    """Return `(subcommand, polluted_caller_env)` for `cliproxycli-hook exec`."""
    return (
        _oneshot_cmd(launcher, spec.provider, spec.prompt),
        dict(_POLLUTED_CALLER_ENV[spec.provider]),
    )


def run_driver(
    launcher: NetnsLauncher,
    spec: WireFuzzSpec,
    opts: LaunchOpts,
    *,
    prompt: str | None = None,
    resume_id: str | None = None,
) -> dict[str, Any]:
    """Dispatch to Category 1/2/3 driver for `spec`."""
    text = prompt or spec.prompt
    if spec.provider == "claude" and spec.driver == "stream_json":
        return run_claude_stream(launcher, opts, text)
    if spec.provider == "codex" and spec.driver == "app_server":
        return run_codex_app_server(launcher, opts, text)
    if spec.provider == "agy" and spec.driver in ("acp", "resume_switch"):
        return run_agy_acp(launcher, opts, text, resume_id=resume_id)
    cmd = _oneshot_cmd(launcher, spec.provider, text)
    if spec.provider == "claude" and resume_id:
        cmd.extend(["--resume", resume_id])
    return run_oneshot(launcher, cmd, opts)
