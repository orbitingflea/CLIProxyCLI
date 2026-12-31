"""Regression tests for Layer 2 wire-diff fuzzer review fixes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from _wire_fuzz_fakes import make_req, simulated_campaign
from _wire_fuzz_fakes import make_spec as _spec
from e2e import wire_fuzz as fuzz_cli
from e2e import wire_fuzz_campaign as camp
from e2e import wire_fuzz_daemon as daemon_mod
from e2e import wire_fuzz_diff as diff_mod
from e2e import wire_fuzz_exec as exec_mod
from e2e import wire_fuzz_masks as masks_mod
from e2e import wire_fuzz_netns as netns_mod
from e2e import wire_fuzz_norm as norm_mod
from e2e import wire_fuzz_pki as pki_mod
from e2e import wire_fuzz_proxy as proxy_mod
from e2e import wire_fuzz_seed as seed_mod
from e2e import wire_fuzz_spec as spec_mod
from e2e import wire_fuzz_tracker as tracker_mod
from e2e import wire_fuzz_verify as verify_mod
from e2e.wire_fuzz_recheck_io import RecheckConfig
from e2e.wire_fuzz_spec import WireFuzzSpec

_EP_CL_POLICY = "GET api.anthropic.com/api/claude_code/policy_limits"
_EP_CL_MSG = "POST api.anthropic.com/v1/messages"
_EP_AG_GEN = "POST daily-cloudcode-pa.googleapis.com/v1internal:streamGenerateContent"
_EP_AG_UINFO = "GET www.googleapis.com/oauth2/v2/userinfo"


def _req(
    endpoint: str,
    *,
    body_json: Any = None,
    body_text: str | None = None,
) -> dict[str, Any]:
    return make_req(
        endpoint, auth="Bearer tok-1", body_json=body_json, body_text=body_text
    )


def test_allowlist_proxy_rollover_only() -> None:
    etag_drop = (("field", _EP_CL_POLICY, "header:if-none-match"), ('"e"', "<MISSING>"))
    exit_1 = (("exit_code", "claude", "returncode"), (0, 1))
    exit_137 = (("exit_code", "claude", "returncode"), (0, 137))
    fewer_msgs = (("ep_count", _EP_CL_MSG, "request_count"), (2, 1))
    more_msgs = (("ep_count", _EP_CL_MSG, "request_count"), (1, 2))
    auth_loc = ("field", _EP_CL_MSG, "header:authorization")
    refreshed = (auth_loc, ("Bearer a-refreshed", "Bearer a"))
    other_auth = (auth_loc, ("Bearer a", "Bearer b"))
    rollover = "claude_rollover_cold_cache"
    for mode, driver, expected in (
        ("host", "resume_switch", [rollover, *[None] * 6]),
        ("sandbox", "resume_switch", [None] * 7),
        ("host", "oneshot", [None] * 7),
    ):
        spec = _spec("claude", mode=mode, driver=driver)
        got = [
            masks_mod.classify_ab_allowlist(spec, loc, vals)
            for loc, vals in (
                etag_drop,
                exit_1,
                exit_137,
                fewer_msgs,
                more_msgs,
                refreshed,
                other_auth,
            )
        ]
        assert got == expected


def test_diff_values_distinguishes_bool_int_float() -> None:
    out: list[tuple[str, Any, Any]] = []
    norm_mod.diff_values(
        ("codex", "ep"), ({"a": True, "b": [1]}, {"a": 1, "b": [1.0]}), "$", out
    )
    paths = {loc for loc, _, _ in out}
    assert paths == {"$.a", "$.b[0]"}


def test_malformed_claude_cch_fails_integrity_check() -> None:
    body_obj = {
        "system": [{"type": "text", "text": "x-anthropic-billing-header: cch=ZZZZZ;"}]
    }
    bt = json.dumps(body_obj)
    req = _req(_EP_CL_MSG, body_json=body_obj, body_text=bt)
    findings = verify_mod.verify_capture_integrity("case1", "claude", [req])
    assert any(
        f.category == "checksum_error" and "malformed cch" in f.detail for f in findings
    )


def test_success_without_the_upstream_reply_fails() -> None:
    def categories(returncode: int, stdout: str) -> list[str]:
        run = {"returncode": returncode, "stdout": stdout}
        found = verify_mod.verify_reply_shown("case1", "codex", run)
        return [f.category for f in found]

    assert categories(0, '{"text":"FUZZ_CODEX_OK"}') == []
    assert categories(0, '{"text":""}') == ["reply_not_shown"]
    assert categories(1, "") == []


def test_replay_and_reproducer_reject_unsafe_case_id(tmp_path: Path) -> None:
    for bad in ("../escape", "/tmp/escape", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="unsafe case_id"):
            tracker_mod.dump_reproducer(tmp_path, {"case_id": bad, "passed": False})
        repro = tmp_path / "bad.json"
        repro.write_text(
            json.dumps(
                {
                    "kind": "wire_diff",
                    "spec": {
                        "case_id": bad,
                        "seed": 1,
                        "provider": "codex",
                        "mode": "host",
                        "driver": "oneshot",
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unsafe case_id"):
            fuzz_cli._load_replay(repro)


def test_validate_providers_rejects_unknown_and_empty() -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        spec_mod.build_suite("smoke", 1, 1, ("claud",))
    with pytest.raises(ValueError, match="empty"):
        spec_mod.validate_providers(())


def test_fresh_tracker_resets_wal_and_resume_validates_settings(
    tmp_path: Path,
) -> None:
    case = {
        "case_id": "smoke_cx_host_oneshot",
        "kind": "wire_diff",
        "spec": _spec("codex").to_dict(),
        "passed": True,
        "elapsed_s": 0.2,
        "findings": [],
        "active_count": 0,
        "allowlisted_count": 0,
    }
    t1 = tracker_mod.LiveTracker(
        tmp_path,
        tracker_mod.TrackerConfig("campaign", seed=10, providers=("codex",)),
    )
    t1.record_case(case)
    t1.record_case({**case, "case_id": "smoke_cx_sandbox_oneshot"})

    t_fresh = tracker_mod.LiveTracker(
        tmp_path,
        tracker_mod.TrackerConfig(
            "campaign", seed=20, resume=False, providers=("codex",)
        ),
    )
    t_fresh.record_case(case)
    t_resumed = tracker_mod.LiveTracker(
        tmp_path,
        tracker_mod.TrackerConfig(
            "campaign", seed=20, resume=True, providers=("codex",)
        ),
    )
    assert t_resumed.total == 1


def test_proxy_and_bridge_stop_joins_listener_threads() -> None:
    with tempfile.TemporaryDirectory(prefix="cpxstop-") as raw:
        root = Path(raw)
        ca_dir = pki_mod.init_ca_dir(root / "ca")
        ca = pki_mod.FuzzCA(ca_dir, root / "cache")
        proxy = proxy_mod.MitmCaptureProxy(
            str(root / "p.sock"),
            ca,
            int(time.time()),
            daemon_sock_path=str(root / "d.sock"),
            enable_tcp_upstream=True,
        )
        proxy.start()
        bridge = proxy_mod.CapturingDaemonBridge(str(root / "b.sock"), 9)
        bridge.start()
        proxy.stop()
        bridge.stop()
        assert not any(t.is_alive() for t in proxy._threads)
        assert not bridge._thread.is_alive()


def test_clean_env_and_private_wrapper_strip_host_credential_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTIGRAVITY_CLI_TOKEN_FILE", "/secret/tok")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secret/gcp.json")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    launcher = netns_mod.NetnsLauncher(
        netns_mod.NetnsConfig(
            tmp_path, str(tmp_path / "ca.crt"), str(tmp_path / "p.sock")
        )
    )
    env = launcher.clean_env(tmp_path / "h")
    assert "ANTIGRAVITY_CLI_TOKEN_FILE" not in env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env
    assert "DBUS_SESSION_BUS_ADDRESS" not in env
    _, priv_env = launcher.wrap_private_cmd(
        ["python3", "--version"], dict(os.environ), tmp_path / "state"
    )
    assert "ANTIGRAVITY_CLI_TOKEN_FILE" not in priv_env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in priv_env
    assert "DBUS_SESSION_BUS_ADDRESS" not in priv_env


def test_seed_pool_accounts_tracks_codex_tokens(
    tmp_path: Path,
) -> None:
    now_int = 1_800_000_000
    sp = _spec("codex")
    _, secrets = seed_mod.seed_pool_accounts(
        tmp_path / "state", tmp_path / "cfg.toml", now_int, sp
    )
    ref = pki_mod.make_codex_tokens(1, now_int, exp_offset_s=32400, jti_suffix="-ref")
    assert ref["access_token"] in secrets
    proxy = tmp_path / "proxy"
    proxy.mkdir()
    for account in ("cx-1", "cx-2"):
        path = tmp_path / "state/accounts" / account / "home/auth.json"
        tokens = json.loads(path.read_text())["tokens"]
        (proxy / "auth.json").write_text(tokens["id_token"])
        assert exec_mod._scan_dir_for_secrets(proxy, secrets) == "auth.json"


@pytest.mark.parametrize(("interval", "checks"), [(0.3, 2), (0.01, 3)])
def test_resumed_short_waves_trigger_layer1_by_cumulative_elapsed(
    tmp_path: Path, interval: float, checks: int
) -> None:
    cfg = camp.CampaignConfig(55, 1.2, 1, ("codex",), None, False, interval, wave_s=0.1)
    resume = tracker_mod.TrackerConfig("campaign", cfg.seed, resume=True)
    with (
        simulated_campaign(0.17) as sim,
        mock.patch.object(camp, "_run_layer1_wave", return_value=False),
    ):
        for _ in range(6):
            tracker = tracker_mod.LiveTracker(tmp_path, resume)
            sim.now += 0.02
            camp.run_continuous_campaign(cfg, tmp_path, tracker)
    assert tracker.total == 6 - checks
    assert tracker.layer1_waves["failed"] == checks


def test_missing_core_request_and_turn1_checks() -> None:
    sp = _spec("agy", driver="resume_switch")
    bg_only = _req(_EP_AG_UINFO)
    core = _req(_EP_AG_GEN, body_json={"request": {}})
    c1 = {
        "returncode": 0,
        "turn2_ran": True,
        "wire": {"requests": [bg_only], "errors": []},
        "turn1_wire": {"requests": [core], "errors": [{"kind": "t1_err"}]},
    }
    c2 = {
        "returncode": 0,
        "turn2_ran": True,
        "wire": {"requests": [bg_only], "errors": []},
        "turn1_wire": {"requests": [core], "errors": []},
    }
    cats = {f.category for f in diff_mod.diff_wire_captures(sp, (c1, c2), [])}
    assert {"missing_core_request", "proxy_error"} <= cats


def test_campaign_keeps_scratch_under_long_tmpdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / ("a" * 55) / ("b" * 55)
    root.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(root))
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    cfg = camp.CampaignConfig(1, 50, 1, ("codex",), None, False, 0.0)
    with simulated_campaign() as sim:
        tracker = tracker_mod.LiveTracker(
            tmp_path / "out", tracker_mod.TrackerConfig("campaign", 1)
        )
        camp.run_continuous_campaign(cfg, tmp_path / "ca", tracker)
    assert Path(sim.pools[0]["initializer"].args[0]).parent == root


@pytest.mark.parametrize("stop", [False, True])
def test_stalled_case_worker_records_timeout_failure(
    tmp_path: Path, stop: bool
) -> None:
    cfg = camp.CampaignConfig(143, 600, 1, ("codex",), None, False, 0, wave_s=1)
    stops = iter([signal.SIGTERM] if stop else [])

    def on_wait() -> None:
        if sim.now >= 30:
            for sig in stops:
                signal.raise_signal(sig)

    with simulated_campaign(float("inf"), on_wait=on_wait) as sim:
        tracker = tracker_mod.LiveTracker(
            tmp_path, tracker_mod.TrackerConfig("campaign", cfg.seed)
        )
        status = camp.run_continuous_campaign(cfg, tmp_path, tracker)
    if stop:
        assert sim.now == pytest.approx(30.0 + cfg.signal_grace_s, abs=0.5)
        assert status["total"] == 0
        return
    assert sim.now - cfg.wave_s < RecheckConfig().timeout_grace_s
    assert status["total"] == 1
    assert status["failed"] == 1
    assert tracker.total_failed() == 1
    assert any("worker_exception" in key for key in status["failure_clusters"])
    assert (tmp_path / "failures").exists()


def test_layer1_wave_broken_pool_handles_signal_vs_crash(tmp_path: Path) -> None:
    broken = camp.BrokenProcessPool("terminated")
    fut = mock.Mock()
    fut.result.side_effect = broken

    sig_tracker = tracker_mod.LiveTracker(
        tmp_path / "sig", tracker_mod.TrackerConfig("campaign", seed=1)
    )
    camp._record_wave(sig_tracker, 1010, fut, [(15, 0.0)])
    assert sig_tracker.layer1_waves["total"] == 0
    assert sig_tracker.layer1_waves["failed"] == 0

    crash_tracker = tracker_mod.LiveTracker(
        tmp_path / "crash", tracker_mod.TrackerConfig("campaign", seed=1)
    )
    camp._record_wave(crash_tracker, 1010, fut, [])
    assert crash_tracker.layer1_waves["total"] == 1
    assert crash_tracker.layer1_waves["failed"] == 1


def test_seed_quotes_hook_command_and_toml_paths(tmp_path: Path) -> None:
    pwned = tmp_path / "pwned"
    scratch = tmp_path / f'sp 🧪 "q" \\b $(touch {pwned})'
    home, work, state = scratch / "home", scratch / "work", scratch / "state"
    spec = WireFuzzSpec("t440", 1, "codex", "host", "oneshot", codex_hooks=True)
    seed_mod.seed_home_and_templates(scratch, home, work, spec)
    tpl = home / ".agent-containers" / "_templates" / "codex"
    tpl_cfg = tomllib.loads((tpl / "config.toml").read_text(encoding="utf-8"))
    assert str(work) in tpl_cfg["projects"]
    trust_key = f"{home / '.codex' / 'hooks.json'}:session_start:0:0"
    assert tpl_cfg["hooks"]["state"][trust_key]["enabled"] is True

    hcmd = json.loads((tpl / "hooks.json").read_text(encoding="utf-8"))["hooks"][
        "SessionStart"
    ][0]["hooks"][0]["command"]
    res = subprocess.run(
        ["/bin/sh", "-c", hcmd], capture_output=True, text=True, check=True
    )
    assert seed_mod.HOOK_MARKER in res.stdout
    assert not pwned.exists()

    vanilla = scratch / "vanilla"
    hooks_p = vanilla / "hooks.json"
    seed_mod.materialize_vanilla_container(
        vanilla, home / ".agent-containers", spec, 1700000000, (1, hooks_p)
    )
    van_cfg = tomllib.loads((vanilla / "config.toml").read_text(encoding="utf-8"))
    assert f"{hooks_p}:session_start:0:0" in van_cfg["hooks"]["state"]

    pool_cfg_p = scratch / "pool.toml"
    seed_mod.write_pool_config(pool_cfg_p, state)
    assert tomllib.loads(pool_cfg_p.read_text(encoding="utf-8"))["state_dir"] == str(
        state
    )
    daemon_cfg_p = scratch / "daemon.toml"
    daemon_mod._seed_daemon_state(state, daemon_cfg_p, 1700000000)
    assert tomllib.loads(daemon_cfg_p.read_text(encoding="utf-8"))["state_dir"] == str(
        state
    )
