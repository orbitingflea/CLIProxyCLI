"""Tests for cross-harness routing (`alternate_providers`, `alternate_route_prob`)."""

from __future__ import annotations

import json
import math
import os
import random
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from test_daemon_server import (
    RUNNER_KEY,
    SIGN_KEY,
    _FakeClock,
    _http_json,
    _install_fake_adapters,
)

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.events import EVENT_LOG_FILE
from cliproxycli.daemon.pool_acquire import combine_failures, provider_order
from cliproxycli.hook import HookConfig, HookError, prepare, release
from cliproxycli.hook.state import EXIT_NO_ACCOUNT, EXIT_USAGE
from cliproxycli.model import (
    AcquireRequest,
    PolicyParams,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.providers.base import RefreshError


def _read_select_events(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / EVENT_LOG_FILE
    assert path.is_file()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    return [
        row
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and (row := json.loads(line))["event"] == "select"
    ]


def _req(sid: str, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "v": 1,
        "session_id": sid,
        "provider": "claude",
        "lane": "call",
        "model": "claude-opus-4-6",
        "cwd": "/srv/app",
        "mode": "host",
        "ephemeral": True,
    }
    base.update(extra)
    return base


def _release(hcfg: HookConfig, prep: dict[str, Any]) -> dict[str, Any]:
    return release(
        hcfg,
        {"v": 1, "lease_id": prep["lease_id"], "lease_epoch": prep["lease_epoch"]},
    )


def _claude_usage(now: float, used: float, resets_in: float) -> UsageSnapshot:
    return UsageSnapshot(
        "cl-1",
        "claude",
        "healthy",
        now,
        QuotaWindows(WindowUsage(used, now + resets_in)),
    )


def _setup_mixed_pool(
    tmp_path: Path,
    *,
    alt_prob: float = 1.0,
    agy_3p_used: float = 0.15,
) -> tuple[_FakeClock, PoolEngine, CLIProxyDaemon, HookConfig, Path, dict[str, Any]]:
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "probe_s": 0,
            "policy": {"alternate_route_prob": alt_prob},
            "clients": [{"name": "runner1", "key": RUNNER_KEY, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
                {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
            ],
        }
    )
    eng = PoolEngine(
        cfg,
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock, rng=random.Random(7)),
    )
    adapters = _install_fake_adapters(eng, clock)
    now = clock()
    with eng.lock:
        eng.snapshots["cl-1"] = UsageSnapshot(
            "cl-1",
            "claude",
            "healthy",
            now,
            QuotaWindows(
                WindowUsage(0.15, now + 3600.0),
                WindowUsage(0.25, now + 86400.0),
            ),
            MappingProxyType(
                {"sonnet": QuotaWindows(None, WindowUsage(0.45, now + 72000.0))}
            ),
        )
        eng.snapshots["ag-1"] = UsageSnapshot(
            "ag-1",
            "agy",
            "healthy",
            now,
            families=MappingProxyType(
                {
                    "gemini": QuotaWindows(WindowUsage(0.10, now + 3600.0)),
                    "3p": QuotaWindows(WindowUsage(agy_3p_used, now + 3600.0)),
                }
            ),
        )
    daemon = CLIProxyDaemon(
        eng, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    ).start()
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    croot = home / ".agent-containers"
    hcfg = HookConfig(daemon.base_url, RUNNER_KEY, str(croot), str(home))
    return clock, eng, daemon, hcfg, state_dir, adapters


def test_config_alternate_route_prob_defaults_and_bounds() -> None:
    assert PolicyParams().alternate_route_prob == 1.0
    assert parse_config({}).policy.alternate_route_prob == 1.0
    assert parse_config({"policy": {}}).policy.alternate_route_prob == 1.0

    for raw_val, expected in (
        (0, 0.0),
        (0.0, 0.0),
        (0.1, 0.1),
        (0.5, 0.5),
        (1, 1.0),
        (1.0, 1.0),
    ):
        cfg: Config = parse_config({"policy": {"alternate_route_prob": raw_val}})
        assert cfg.policy.alternate_route_prob == expected
        assert isinstance(cfg.policy.alternate_route_prob, float)

    for bad in (
        -0.01,
        -1,
        1.01,
        2,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.1",
    ):
        with pytest.raises(ValueError, match="alternate_route_prob"):
            parse_config({"policy": {"alternate_route_prob": bad}})


def test_provider_order_and_combine_failures_semantics() -> None:
    req = AcquireRequest("claude", "call", "r1", alternate_providers=("agy",))
    multi = AcquireRequest(
        "claude", "call", "r1", alternate_providers=("agy", "claude", "agy", "codex")
    )
    no_alt = AcquireRequest("claude", "call", "r1")

    rng = random.Random(42)
    snap = rng.getstate()
    assert provider_order(req, None) == ("agy", "claude")
    assert provider_order(req, None, alternate_route_prob=1.0, rng=rng) == (
        "agy",
        "claude",
    )
    assert provider_order(req, None, alternate_route_prob=0.0, rng=rng) == (
        "claude",
        "agy",
    )
    assert provider_order(req, "cl-1", alternate_route_prob=1.0, rng=rng) == (
        "claude",
        "agy",
    )
    assert provider_order(req, "cl-1", alternate_route_prob=0.5, rng=rng) == (
        "claude",
        "agy",
    )
    assert provider_order(no_alt, None, alternate_route_prob=0.5, rng=rng) == (
        "claude",
    )
    assert provider_order(multi, None, alternate_route_prob=1.0, rng=rng) == (
        "agy",
        "codex",
        "claude",
    )
    assert provider_order(multi, None, alternate_route_prob=0.0, rng=rng) == (
        "claude",
        "agy",
        "codex",
    )
    assert provider_order(req, None, alternate_route_prob=math.nan, rng=rng) == (
        "claude",
        "agy",
    )
    assert rng.getstate() == snap

    prob = 0.1
    alt_first = 0
    for _ in range(2000):
        got = provider_order(req, None, alternate_route_prob=prob, rng=rng)
        assert got in (("agy", "claude"), ("claude", "agy"))
        alt_first += int(got[0] == "agy")
    assert 130 <= alt_first <= 270

    assert combine_failures(
        "claude", [("agy", "all_unhealthy", 30.0), ("claude", "all_exhausted", 120.0)]
    ) == ("all_exhausted", 30.0)


def test_short_task_routes_claude_to_agy_and_cleans_up_on_release(
    tmp_path: Path,
) -> None:
    _clock, eng, daemon, hcfg, state_dir, _ = _setup_mixed_pool(tmp_path)
    try:
        prep = prepare(hcfg, _req("oneshot-1", alternate_providers=["agy"]))
        assert prep["provider"] == "agy"
        assert prep["host_config_dir"].endswith("/gemini")
        assert prep["env"]["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] == "1"
        assert len(prep["mounts"]) == 1
        assert prep["mounts"][0]["dst"].endswith("/.gemini")
        tok_path = (
            Path(prep["host_config_dir"])
            / "antigravity-cli"
            / "antigravity-oauth-token"
        )
        assert tok_path.is_file()
        assert [ls.provider for ls in eng.active_leases()] == ["agy"]

        rel = _release(hcfg, prep)
        assert rel == {"v": 1, "status": "released", "cleaned": True}
        assert not tok_path.exists()
        assert eng.active_leases() == []

        evs = _read_select_events(state_dir)
        assert len(evs) == 1
        ev = evs[0]
        assert ev["requested_provider"] == "claude"
        assert ev["alternate_providers"] == ["agy"]
        assert ev["selected_provider"] == "agy"
        assert ev["provider"] == "agy"
        assert ev["routed"] is True
        assert ev["account_id"] == "ag-1"
        assert ev["model"] == "claude-opus-4-6"
        att = ev["attempts"][0]
        assert att["provider"] == "agy" and att["family"] == "3p"
        assert att["policy"]["alternate_route_prob"] == 1.0
        assert att["candidates"][0]["id"] == "ag-1"
        assert att["candidates"][0]["status"] == "eligible"
        assert att["candidates"][0]["h5"] == pytest.approx(1.0 - 0.15 / 0.97, abs=1e-3)
    finally:
        daemon.stop()
        eng.close()


def test_routing_fallback_on_exhausted_and_issue_failure_logs_both(
    tmp_path: Path,
) -> None:
    clock, eng, daemon, hcfg, state_dir, adapters = _setup_mixed_pool(
        tmp_path, agy_3p_used=1.0
    )
    try:
        prep = prepare(
            hcfg,
            _req(
                "oneshot-fb",
                alternate_providers=["agy"],
                model="claude-sonnet-4-6",
            ),
        )
        assert prep["provider"] == "claude"
        assert prep["host_config_dir"].endswith("/claude")
        assert prep["mounts"] == []
        assert prep["env"]["CLAUDE_CONFIG_DIR"] == prep["host_config_dir"]

        ev = _read_select_events(state_dir)[-1]
        assert ev["requested_provider"] == "claude"
        assert ev["alternate_providers"] == ["agy"]
        assert ev["selected_provider"] == "claude"
        assert ev["provider"] == "claude"
        assert ev["routed"] is False
        assert ev["account_id"] == "cl-1"
        assert [a["provider"] for a in ev["attempts"]] == ["agy", "claude"]
        assert ev["attempts"][0]["no_account_reason"] == "all_exhausted"
        assert ev["attempts"][0]["candidates"][0]["status"] == "exhausted"
        _release(hcfg, prep)

        # Healthy agy that fails issuance falls back to claude; then exhaust claude.
        def _fail_issue(*_args: Any, **_kwargs: Any) -> Any:
            raise RefreshError("missing token")

        now = clock()
        with eng.lock:
            eng.snapshots["ag-1"] = UsageSnapshot(
                "ag-1",
                "agy",
                "healthy",
                now,
                families=MappingProxyType(
                    {"3p": QuotaWindows(WindowUsage(0.10, now + 3600.0))}
                ),
            )
            adapters["ag-1"].issue_credential = _fail_issue
        prep2 = prepare(hcfg, _req("issue-fb", alternate_providers=["agy"]))
        assert prep2["provider"] == "claude"
        _release(hcfg, prep2)

        with eng.lock:
            eng.snapshots["cl-1"] = _claude_usage(now, 0.99, 1800.0)
        with pytest.raises(HookError) as exc:
            prepare(hcfg, _req("both-gone", alternate_providers=["agy"]))
        assert exc.value.exit_code == EXIT_NO_ACCOUNT
        assert exc.value.details["reason"] == "all_exhausted"
    finally:
        daemon.stop()
        eng.close()


def test_zero_prob_sticky_hot_reload_and_seeded_probabilistic_routing(
    tmp_path: Path,
) -> None:
    clock, eng, daemon, hcfg, state_dir, _ = _setup_mixed_pool(tmp_path, alt_prob=0.0)
    try:
        # 1. prob=0.0 prefers primary claude and falls back to agy when exhausted.
        p0 = prepare(hcfg, _req("zero-prim", alternate_providers=["agy"]))
        assert p0["provider"] == "claude"
        ev0 = _read_select_events(state_dir)[-1]
        assert ev0["selected_provider"] == "claude" and ev0["routed"] is False
        assert [a["provider"] for a in ev0["attempts"]] == ["claude"]
        assert ev0["attempts"][0]["policy"]["alternate_route_prob"] == 0.0
        _release(hcfg, p0)

        now = clock()
        with eng.lock:
            eng.snapshots["cl-1"] = _claude_usage(now, 0.99, 1800.0)
        p_fb = prepare(hcfg, _req("zero-fb", alternate_providers=["agy"]))
        assert p_fb["provider"] == "agy"
        ev_fb = _read_select_events(state_dir)[-1]
        assert ev_fb["selected_provider"] == "agy" and ev_fb["routed"] is True
        assert [a["provider"] for a in ev_fb["attempts"]] == ["claude", "agy"]
        _release(hcfg, p_fb)

        # 2. Restore cl-1, reload prob=1.0: sticky stays primary, stateless routes.
        with eng.lock:
            eng.snapshots["cl-1"] = _claude_usage(now, 0.10, 3600.0)
        eng.reload(
            replace(
                eng.config,
                policy=replace(eng.config.policy, alternate_route_prob=1.0),
            )
        )
        sticky_out = eng.acquire(
            "runner1",
            "sticky-1",
            AcquireRequest(
                "claude",
                "short",
                "runner1",
                model="claude-opus-4-6",
                current_account_id="cl-1",
                alternate_providers=("agy",),
            ),
            client_key=RUNNER_KEY,
        )
        assert sticky_out.ok and sticky_out.lease is not None
        assert sticky_out.lease.provider == "claude"
        assert sticky_out.selection_reason == "keep_current"

        renew_out = eng.acquire(
            "runner1",
            "sticky-1",
            AcquireRequest(
                "claude",
                "short",
                "runner1",
                model="claude-opus-4-6",
                alternate_providers=("agy",),
            ),
            client_key=RUNNER_KEY,
        )
        assert renew_out.ok and renew_out.lease is not None
        assert renew_out.lease.provider == "claude"
        assert renew_out.selection_reason == "keep_current"
        eng.release("runner1", "sticky-1", renew_out.lease.lease_epoch)

        assert (
            prepare(hcfg, _req("reload-one", alternate_providers=["agy"]))["provider"]
            == "agy"
        )
        eng.reload(
            replace(
                eng.config,
                policy=replace(eng.config.policy, alternate_route_prob=0.1),
            )
        )
        # Seeded probabilistic routing matches an independent Random(7) stream.
        ref = random.Random(7)
        routed = 0
        for idx in range(100):
            out = eng.acquire(
                "runner1",
                f"prob-{idx:d}",
                AcquireRequest(
                    "claude",
                    "call",
                    "runner1",
                    model="claude-opus-4-6",
                    alternate_providers=("agy",),
                ),
                client_key=RUNNER_KEY,
            )
            assert out.ok and out.lease is not None
            assert out.lease.provider == ("agy" if ref.random() < 0.1 else "claude")
            routed += int(out.lease.provider == "agy")
            eng.release("runner1", f"prob-{idx:d}", out.lease.lease_epoch)
        assert 1 <= routed <= 25
    finally:
        daemon.stop()
        eng.close()


def test_cli_subprocess_validation_and_resume_fork_stay_primary(
    tmp_path: Path,
) -> None:
    _clock, eng, daemon, hcfg, state_dir, _ = _setup_mixed_pool(tmp_path)
    cli_path = (
        Path(__file__).resolve().parents[1] / "src" / "cliproxycli" / "hook" / "cli.py"
    )
    try:
        # HTTP 400 on invalid alternate_providers.
        st, _ = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            key=RUNNER_KEY,
            body={
                "lease_id": "bad-http",
                "provider": "claude",
                "lane": "call",
                "alternate_providers": ["bogus"],
            },
        )
        assert st == 400

        with pytest.raises(HookError) as bad_hook:
            prepare(hcfg, _req("bad-alt", alternate_providers=["bogus"]))
        assert bad_hook.value.exit_code == EXIT_USAGE

        with pytest.raises(HookError) as bad_type:
            prepare(hcfg, _req("bad-type", alternate_providers="agy"))
        assert bad_type.value.exit_code == EXIT_USAGE

        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                str(cli_path),
                "--url",
                daemon.base_url,
                "--home",
                hcfg.host_home,
                "--containers-dir",
                hcfg.containers_root,
                "prepare",
            ],
            input=json.dumps(_req("cli-route-1", alternate_providers=["agy"])).encode(
                "utf-8"
            ),
            env={**os.environ, "CLIPROXYCLI_KEY": RUNNER_KEY},
            capture_output=True,
            check=True,
        )
        out_text = proc.stdout.decode("utf-8")
        out = json.loads(out_text)
        assert out["v"] == 1 and out["provider"] == "agy"
        assert "real-ag-1" not in out_text and "real-cl-1" not in out_text

        # resume_id and fork_source_dir suppress alternate_providers.
        resumed = prepare(
            hcfg,
            _req(
                "resume-cl",
                alternate_providers=["agy"],
                lane="long",
                resume_id="native-sid-1",
                ephemeral=False,
            ),
        )
        assert resumed["provider"] == "claude"

        fork_src = tmp_path / "fork-src"
        fork_src.mkdir()
        forked = prepare(
            hcfg,
            _req(
                "fork-cl",
                alternate_providers=["agy"],
                lane="long",
                fork_source_dir=str(fork_src),
                ephemeral=False,
            ),
        )
        assert forked["provider"] == "claude"

        raw_log = (state_dir / EVENT_LOG_FILE).read_text(encoding="utf-8")
        for forbidden in (RUNNER_KEY, "real-cl-1", "real-ag-1", "@example.test"):
            assert forbidden not in raw_log
    finally:
        daemon.stop()
        eng.close()
