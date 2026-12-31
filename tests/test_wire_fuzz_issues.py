"""Regression tests for wire-fuzz issues #125-#158."""

from __future__ import annotations

import json
import os
import signal
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from _wire_fuzz_fakes import fixed_fuzz_tempdirs, make_req, simulated_campaign
from _wire_fuzz_fakes import make_spec as _spec
from e2e import wire_fuzz as fuzz_cli
from e2e import wire_fuzz_campaign as camp
from e2e import wire_fuzz_credits as credits_mod
from e2e import wire_fuzz_daemon as daemon_mod
from e2e import wire_fuzz_diff as diff_mod
from e2e import wire_fuzz_exec as exec_mod
from e2e import wire_fuzz_masks as masks_mod
from e2e import wire_fuzz_netns as netns_mod
from e2e import wire_fuzz_pki as pki_mod
from e2e import wire_fuzz_rpc as rpc_mod
from e2e.wire_fuzz_tracker import LiveTracker, TrackerConfig

from cliproxycli.hook.state import resolve_hook_config

_EP_CL_MSG = "POST api.anthropic.com/v1/messages"
_EP_CX_PLUGINS = "GET chatgpt.com/backend-api/ps/plugins/installed"
_EP_CX_MCP = "POST chatgpt.com/backend-api/ps/mcp"
_EP_AG_UINFO = "GET www.googleapis.com/oauth2/v2/userinfo"
_EP_AG_327 = "POST play.googleapis.com/log[log_source=327]"


def _req(
    endpoint: str,
    *,
    query: str = "",
    auth: str = "Bearer tok-1",
    body_json: Any = None,
) -> dict[str, Any]:
    return make_req(endpoint, query=query, auth=auth, body_json=body_json)


def test_issue_125_signal_broken_pool_not_recorded_as_failure(tmp_path: Path) -> None:
    broken = mock.Mock(side_effect=BrokenProcessPool("worker died on signal"))
    cfg = camp.CampaignConfig(125, 50, 2, ("codex",), None, False, 0)
    track = TrackerConfig("campaign", seed=125, target_duration_s=50)

    def interrupt() -> None:
        if sim.now == 0:
            os.kill(os.getpid(), signal.SIGINT)

    with simulated_campaign(10, outcome=broken, on_wait=interrupt) as sim:
        tr = LiveTracker(tmp_path, track)
        st = camp.run_continuous_campaign(cfg, tmp_path, tr)
    assert st["stop_reason"] == f"signal:{int(signal.SIGINT)}"
    assert st["total"] == 0
    assert st["failed"] == 0
    assert tr.completed_case_ids == set()
    assert not (tmp_path / "failures").exists()

    crash_dir = tmp_path / "real-crash"
    with simulated_campaign(outcome=broken):
        tr_crash = LiveTracker(crash_dir, track)
        st_crash = camp.run_continuous_campaign(cfg, crash_dir, tr_crash)
    assert st_crash["failed"] >= 1
    assert any("worker_exception" in k for k in st_crash["failure_clusters"])


def test_issue_127_surplus_requests_on_volatile_count_endpoints_checked() -> None:
    sp_ag = _spec("agy")
    ui_ok = _req(_EP_AG_UINFO, auth="Bearer ag-1")
    ui_bad_auth = _req(_EP_AG_UINFO, auth="Bearer ag-2")
    ui_bad_q = _req(_EP_AG_UINFO, auth="Bearer ag-1", query="extra=1")
    assert diff_mod.diff_request_streams(sp_ag, [ui_ok], [ui_ok, ui_ok], []) == []
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(sp_ag, [ui_ok], [ui_ok, ui_bad_auth], [])
    )
    assert any(
        f.category == "query_diff"
        for f in diff_mod.diff_request_streams(sp_ag, [ui_ok], [ui_ok, ui_bad_q], [])
    )

    sp_cx = _spec("codex")
    m_init = _req(_EP_CX_MCP, auth="Bearer cx-1", body_json={"method": "initialize"})
    m_list = _req(_EP_CX_MCP, auth="Bearer cx-1", body_json={"method": "tools/list"})
    m_evil = _req(_EP_CX_MCP, auth="Bearer cx-1", body_json={"method": "evil/call"})
    assert (
        diff_mod.diff_request_streams(
            sp_cx, [m_init, m_list], [m_init, m_init, m_list], []
        )
        == []
    )
    assert not diff_mod.diff_request_streams(
        sp_cx, [m_init, m_init, m_list], [m_init, m_list, m_list], []
    )
    assert any(
        f.category == "body_diff"
        for f in diff_mod.diff_request_streams(
            sp_cx, [m_init, m_list], [m_init, m_list, m_evil], []
        )
    )

    p200 = _req(_EP_CX_PLUGINS, query="limit=200", auth="Bearer cx-1")
    p200_bad = _req(_EP_CX_PLUGINS, query="limit=200", auth="Bearer cx-2")
    pdl_ok = _req(
        _EP_CX_PLUGINS, query="limit=200&includeDownloadUrls=true", auth="Bearer cx-1"
    )
    pdl_bad = _req(
        _EP_CX_PLUGINS, query="limit=200&includeDownloadUrls=true", auth="Bearer cx-2"
    )
    assert diff_mod.diff_request_streams(sp_cx, [p200], [p200, p200, pdl_ok], []) == []
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(sp_cx, [p200], [p200, p200_bad], [])
    )
    assert any(
        f.category == "header_diff"
        for f in diff_mod.diff_request_streams(sp_cx, [p200], [p200, pdl_bad], [])
    )

    sp_cl = _spec("claude")
    qa = _req(_EP_CL_MSG, query="k=a", auth="Bearer cl-1")
    qb = _req(_EP_CL_MSG, query="k=b", auth="Bearer cl-1")
    assert any(
        f.category == "query_diff"
        for f in diff_mod.diff_request_streams(sp_cl, [qa, qa, qb], [qa, qb, qb], [])
    )


def test_issue_131_netns_strips_xdg_config_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_xdg = tmp_path / "host-xdg"
    hook_cfg = host_xdg / "cliproxycli" / "hook.json"
    hook_cfg.parent.mkdir(parents=True)
    hook_cfg.write_text(
        json.dumps({"proxy_url": "http://127.0.0.1:9999"}), encoding="utf-8"
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(host_xdg))
    launcher = netns_mod.NetnsLauncher(
        netns_mod.NetnsConfig(
            tmp_path / "scratch", str(tmp_path / "ca.crt"), str(tmp_path / "p.sock")
        )
    )
    env = launcher.clean_env(tmp_path / "isolated-home")
    assert "XDG_CONFIG_HOME" not in env
    iso_home = str(tmp_path / "isolated-home")
    resolved = resolve_hook_config(
        {"url": "http://127.0.0.1:1234", "home": iso_home}, env=env, require_key=False
    )
    assert resolved.proxy_url is None
    _, priv_env = launcher.wrap_private_cmd(
        ["python3", "--version"], dict(os.environ), tmp_path / "state"
    )
    assert "XDG_CONFIG_HOME" not in priv_env


def test_issue_133_resume_requires_out_dir_and_partial_wave_keeps_checkpoint(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        fuzz_cli._parse_args(["--duration-s", "60", "--wave-s", "10", "--resume"])
    assert exc_info.value.code == 2

    out_dir = tmp_path / "wave-out"
    ca_dir = tmp_path / "wave-ca"
    with fixed_fuzz_tempdirs(out_dir, ca_dir), simulated_campaign():
        rc = fuzz_cli.main(
            [
                "--duration-s",
                "1000",
                "--wave-s",
                "80",
                "--workers",
                "1",
                "--providers",
                "codex",
                "--no-daemon",
                "--seed",
                "133",
            ]
        )
    assert rc == 0
    assert out_dir.exists()
    assert (out_dir / "progress.jsonl").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "wave_complete"


def test_issue_135_claude_resume_turn1_checks_full_request() -> None:
    sp = _spec("claude", driver="resume_switch")

    def _msg(
        acct: int, *, auth: str | None = None, model: str = "m1"
    ) -> dict[str, Any]:
        tok = auth or f"Bearer sk-ant-oat-FAKE-fuzz-cl-{acct}"
        uid = json.dumps(
            {
                "account_uuid": f"acct-uuid-fuzz-cl-{acct}",
                "session_id": "s-1",
            }
        )
        return _req(
            _EP_CL_MSG,
            auth=tok,
            body_json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"user_id": uid},
            },
        )

    def _run(t1: dict[str, Any], t2: dict[str, Any]) -> dict[str, Any]:
        return {
            "returncode": 0,
            "turn2_ran": True,
            "turn1_wire": {"requests": [t1], "errors": []},
            "wire": {"requests": [t2], "errors": []},
        }

    t2 = _msg(2)
    same = diff_mod.diff_wire_captures(sp, (_run(_msg(2), t2), _run(_msg(1), t2)), [])
    assert same == []

    bad_model = diff_mod.diff_wire_captures(
        sp, (_run(_msg(2), t2), _run(_msg(1, model="m-wrong"), t2)), []
    )
    assert any(
        f.category == "body_diff" and f.endpoint.startswith("turn1:") for f in bad_model
    )

    forged_auth = diff_mod.diff_wire_captures(
        sp, (_run(_msg(2), t2), _run(_msg(1, auth="Bearer forged-cl-1"), t2)), []
    )
    assert any(
        f.category == "header_diff" and "header:authorization" in f.detail
        for f in forged_auth
    )

    pol_ep = "GET api.anthropic.com/api/claude_code/policy_limits"
    pol_etag = _req(pol_ep, auth="Bearer sk-ant-oat-FAKE-fuzz-cl-2")
    pol_etag["headers_list"].append(["if-none-match", '"e1"'])
    pol_etag["headers"]["if-none-match"] = '"e1"'
    pol_t1 = _req(pol_ep, auth="Bearer sk-ant-oat-FAKE-fuzz-cl-1")
    pol_t2 = _req(pol_ep, auth="Bearer sk-ant-oat-FAKE-fuzz-cl-2")
    t1_res = diff_mod.diff_wire_captures(
        sp,
        (
            {**_run(_msg(2), t2), "turn1_wire": {"requests": [_msg(2), pol_etag]}},
            {**_run(_msg(1), t2), "turn1_wire": {"requests": [_msg(1), pol_t1]}},
        ),
        [],
    )
    assert any(
        f.endpoint.startswith("turn1:")
        and "header:if-none-match" in f.detail
        and f.allowlisted is None
        for f in t1_res
    )
    t2_res = diff_mod.diff_wire_captures(
        sp,
        (
            {**_run(_msg(2), t2), "wire": {"requests": [t2, pol_etag]}},
            {**_run(_msg(1), t2), "wire": {"requests": [t2, pol_t2]}},
        ),
        [],
    )
    assert t2_res and all(f.allowlisted == "claude_rollover_cold_cache" for f in t2_res)


def test_issue_137_relative_bin_dir_resolved_to_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    rel_bins = repo / "bins"
    rel_bins.mkdir(parents=True)
    fake_bin = rel_bins / "codex"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_bin, 0o755)
    monkeypatch.chdir(repo)

    resolved = netns_mod.resolve_cli_bin("codex", "bins")
    assert os.path.isabs(resolved)
    assert resolved == str(fake_bin)

    launcher = netns_mod.NetnsLauncher(
        netns_mod.NetnsConfig(
            tmp_path / "scratch",
            str(tmp_path / "ca.crt"),
            str(tmp_path / "p.sock"),
            bin_dir="bins",
        )
    )
    assert launcher.bin_dir == str(rel_bins)
    assert launcher.clean_env(tmp_path / "h")["PATH"].startswith(f"{rel_bins}:")
    monkeypatch.chdir(tmp_path)
    assert launcher.cli_cmd("codex") == [str(fake_bin)]


def test_issue_146_codex_app_server_checks_turn_completed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _run_with_status(status: str) -> dict[str, Any]:
        replies = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}),
            json.dumps(
                {"jsonrpc": "2.0", "id": 2, "result": {"thread": {"id": "th-1"}}}
            ),
            json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"turn": {"id": "tu-1"}}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "turn/completed",
                    "params": {
                        "threadId": "th-1",
                        "turn": {
                            "id": "tu-1",
                            "status": status,
                            "error": {"msg": "boom"},
                        },
                    },
                }
            ),
        ]
        script = (
            "import sys\n"
            f"replies = {replies!r}\n"
            "for line in replies[:1]:\n"
            "    sys.stdin.readline(); print(line, flush=True)\n"
            "sys.stdin.readline()\n"
            "for line in replies[1:3]:\n"
            "    sys.stdin.readline(); print(line, flush=True)\n"
            "print(replies[3], flush=True)\n"
        )
        launcher = netns_mod.NetnsLauncher(
            netns_mod.NetnsConfig(
                tmp_path / f"s-{status}",
                str(tmp_path / "ca.crt"),
                str(tmp_path / "p.sock"),
            )
        )
        launcher.work.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(
            launcher,
            "build_bwrap",
            lambda _cmd, _opts: (["python3", "-c", script], dict(os.environ)),
        )
        monkeypatch.setattr(launcher, "cli_cmd", lambda *a: list(a))
        monkeypatch.setattr(rpc_mod, "_codex_cli_version", lambda _l: "0.177.4")
        return rpc_mod.run_codex_app_server(
            launcher, netns_mod.LaunchOpts(), "hello", timeout=10.0
        )

    ok_res = _run_with_status("completed")
    assert ok_res["returncode"] == 0
    assert ok_res["error"] is None

    fail_res = _run_with_status("failed")
    assert fail_res["returncode"] == 1
    assert fail_res["error"] is not None
    assert "status='failed'" in fail_res["error"]


def test_issue_158_agy_327_gzip_threshold_toggle_pinned() -> None:
    hdrs_gz = [
        ["Host", "play.googleapis.com"],
        ["User-Agent", "agy"],
        ["Content-Length", "783"],
        ["Authorization", "Bearer ag-1"],
        ["Content-Encoding", "gzip"],
        ["Content-Type", "application/x-protobuf"],
    ]
    hdrs_raw = [h for h in hdrs_gz if h[0] != "Content-Encoding"]
    assert masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_327, "content_encoding", vals=("gzip", "")
    )
    assert masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_327, "header:content-encoding", vals=(["gzip"], "<MISSING>")
    )
    assert masks_mod.is_aa_volatile_field(
        "agy",
        _EP_AG_327,
        "header_keys_seq",
        vals=([k for k, _ in hdrs_gz], [k for k, _ in hdrs_raw]),
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_327, "content_encoding", vals=("zstd", "")
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy", _EP_AG_327, "header:content-encoding", vals=(["br"], "<MISSING>")
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy",
        _EP_AG_327,
        "header_keys_seq",
        vals=(["Host", "Authorization", "Content-Encoding"], ["Host"]),
    )
    assert not masks_mod.is_aa_volatile_field(
        "agy",
        "POST daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent",
        "content_encoding",
        vals=("gzip", ""),
    )


def test_claude_credits_parity_reports_missing_bun_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_dir = pki_mod.init_ca_dir(tmp_path / "ca")
    ca = pki_mod.FuzzCA(ca_dir, tmp_path / "cache")
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    usage = {"requests": [_req("GET api.anthropic.com/api/oauth/usage")]}
    findings, skipped = credits_mod.check_claude_reset_credits_parity(
        usage, ca, token="tok", org="org-1"
    )
    assert findings == []
    assert skipped is not None and "bun" in skipped


def test_claude_daemon_flags_missing_or_wrong_device_id(tmp_path: Path) -> None:
    cids = dict(pki_mod.DAEMON_PRIVATE_IDS)
    usage = {"requests": [_req("GET api.anthropic.com/api/oauth/usage")], "errors": []}
    for body in (
        {"model": "m1"},
        {"metadata": {}},
        {"metadata": {"user_id": 123}},
        {"metadata": {"user_id": "wrong-id"}},
    ):
        probe = {"requests": [_req(_EP_CL_MSG, body_json=body)], "errors": []}
        fs = daemon_mod._check_claude_daemon(
            {"claude_usage": usage, "claude_probe": probe}, tmp_path, cids
        )
        assert any(f.category == "daemon_machine_id_split" for f in fs)
    good = {
        "requests": [
            _req(
                _EP_CL_MSG,
                body_json={"metadata": {"user_id": f"u_{cids['claude_user_id']}"}},
            )
        ],
        "errors": [],
    }
    assert (
        daemon_mod._check_claude_daemon(
            {"claude_usage": usage, "claude_probe": good}, tmp_path, cids
        )
        == []
    )


def test_build_result_preserves_driver_error_text(tmp_path: Path) -> None:
    spec = _spec("codex", driver="app_server")
    ctx = mock.MagicMock(spec=exec_mod._CaseCtx)
    ctx.spec = spec
    ctx.launcher = mock.MagicMock(
        home=tmp_path / "home", work=tmp_path / "work", scratch=tmp_path
    )
    ctx.target_home = tmp_path / "home"
    ctx.sid = "sid-1"
    req = _req("POST chatgpt.com/backend-api/codex/responses", body_json={"input": "x"})
    r1 = {
        "returncode": 1,
        "error": "TimeoutError('turn/completed timed out')",
        "stdout": "",
        "stderr": "",
        "wire": {"requests": [req], "errors": []},
    }
    r2 = {
        "returncode": 0,
        "error": None,
        "stdout": "FUZZ_CODEX_OK",
        "stderr": "",
        "wire": {"requests": [req], "errors": []},
    }
    res = exec_mod._build_result(ctx, (r1, r2), (), 0.0)
    assert "turn/completed timed out" in res["case1_error"]
    assert res["case2_error"] == ""


def test_interactive_proc_drains_large_stderr_without_blocking(tmp_path: Path) -> None:
    script = (
        "import json, sys\n"
        "sys.stderr.write('x' * 200_000)\n"
        "sys.stderr.flush()\n"
        "req = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'ok': 1}}), "
        "flush=True)\n"
    )
    with rpc_mod.interactive_proc(
        [sys.executable, "-c", script], tmp_path, dict(os.environ)
    ) as session:
        res = rpc_mod.jsonrpc_call(
            session.proc,
            session.reader,
            session.lines,
            (1, "ping", {}),
            rpc_mod.time.monotonic() + 5.0,
        )
    assert res == {"ok": 1}
    assert len(session.stderr) == 200_000
