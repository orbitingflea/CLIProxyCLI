"""Tests for access controls, proxy mode, conflict checks, and rollback on routing."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_alternate_routing import (
    _claude_usage,
    _read_select_events,
    _release,
    _setup_mixed_pool,
)
from test_daemon_server import (
    PROXY_KEY,
    RUNNER_KEY,
    SIGN_KEY,
    _FakeClock,
    _install_fake_adapters,
    _proxy_https_request,
    _start_fake_upstream,
    _upstream_dialer,
)

from cliproxycli.config import parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.hook import HookConfig, HookError, prepare
from cliproxycli.hook import protocol as proto
from cliproxycli.hook.lease_store import load_lease_record, save_lease_record
from cliproxycli.hook.state import EXIT_DAEMON_ERROR, EXIT_USAGE
from cliproxycli.model import AcquireRequest
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import ProxyServerOptions

KEY_CL_ONLY = "cl-only-key-0123456789abcdef"
KEY_AG_ONLY = "ag-only-key-0123456789abcdef"


def test_allowed_providers_and_concurrency_caps(tmp_path: Path) -> None:
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "probe_s": 0,
            "policy": {"alternate_route_prob": 1.0},
            "clients": [
                {
                    "name": "cl-only",
                    "key": KEY_CL_ONLY,
                    "role": "runner",
                    "allowed_providers": ["claude"],
                },
                {
                    "name": "ag-only",
                    "key": KEY_AG_ONLY,
                    "role": "runner",
                    "allowed_providers": ["agy"],
                },
                {
                    "name": "capped-cli",
                    "key": RUNNER_KEY,
                    "role": "runner",
                    "max_concurrent_leases": 1,
                },
            ],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
                {
                    "id": "ag-1",
                    "provider": "agy",
                    "home": str(tmp_path / "ag-1"),
                    "max_concurrent_leases": 1,
                },
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    eng.tick()
    try:
        # 1. allowed_providers=["claude"] blocks routing to agy; falls back to claude.
        out_cl = eng.acquire(
            "cl-only",
            "l-cl-only",
            AcquireRequest("claude", "call", "cl-only", alternate_providers=("agy",)),
            client_key=KEY_CL_ONLY,
        )
        assert out_cl.ok and out_cl.lease is not None
        assert out_cl.lease.provider == "claude"
        ev_cl = _read_select_events(state_dir)[-1]
        assert ev_cl["routed"] is False and ev_cl["selected_provider"] == "claude"
        assert [a["provider"] for a in ev_cl["attempts"]] == ["agy", "claude"]
        assert ev_cl["attempts"][0]["no_account_reason"] == "no_scoped_account"
        eng.release("cl-only", "l-cl-only", out_cl.lease.lease_epoch)

        # 2. Exhaust cl-1: cl-only must NOT get ag-1 and reports primary all_exhausted.
        now = clock()
        with eng.lock:
            eng.snapshots["cl-1"] = _claude_usage(now, 0.99, 1800.0)
        out_ex = eng.acquire(
            "cl-only",
            "l-cl-ex",
            AcquireRequest("claude", "call", "cl-only", alternate_providers=("agy",)),
            client_key=KEY_CL_ONLY,
        )
        assert not out_ex.ok and out_ex.no_account_reason == "all_exhausted"

        # Restore cl-1 for remaining checks.
        with eng.lock:
            eng.snapshots["cl-1"] = _claude_usage(now, 0.10, 3600.0)

        # 3. Account-level cap on ag-1 falls back to cl-1 for another client.
        out_ag = eng.acquire(
            "ag-only",
            "l-ag-hold",
            AcquireRequest("claude", "call", "ag-only", alternate_providers=("agy",)),
            client_key=KEY_AG_ONLY,
        )
        assert out_ag.ok and out_ag.lease is not None
        assert out_ag.lease.provider == "agy"

        out_fb = eng.acquire(
            "capped-cli",
            "l-cap-1",
            AcquireRequest(
                "claude", "call", "capped-cli", alternate_providers=("agy",)
            ),
            client_key=RUNNER_KEY,
        )
        assert out_fb.ok and out_fb.lease is not None
        assert out_fb.lease.provider == "claude"

        # 4. Client-level max_concurrent_leases=1 blocks across both providers.
        out_cap = eng.acquire(
            "capped-cli",
            "l-cap-2",
            AcquireRequest(
                "claude", "call", "capped-cli", alternate_providers=("agy",)
            ),
            client_key=RUNNER_KEY,
        )
        assert not out_cap.ok and out_cap.no_account_reason == "concurrency_limited"
    finally:
        eng.close()


def test_proxy_mode_routed_prepare_enforces_selected_provider_allowlist(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    ca = CertificateAuthority.ensure(state_dir)
    upstream_seen: list[dict[str, str]] = []
    up_loop, up_thread, up_port = _start_fake_upstream(
        ca, upstream_seen, [200], "cloudcode-pa.googleapis.com"
    )

    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "probe_s": 0,
            "policy": {"alternate_route_prob": 1.0},
            "clients": [{"name": "sandbox1", "key": PROXY_KEY, "role": "runner"}],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
                {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fake_adapters(eng, clock)
    eng.tick()
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0,
            proxy_port=0,
            proxy_ca=ca,
            proxy_options=ProxyServerOptions(
                upstream_dialer=_upstream_dialer(ca, up_port), clock=clock
            ),
            start_pool=False,
        ),
    ).start()
    try:
        home = tmp_path / "machine-b"
        home.mkdir()
        hcfg = HookConfig(
            daemon.base_url, PROXY_KEY, str(home / ".agent-containers"), str(home)
        )
        sb_home = str(tmp_path / "sb-home")
        prep = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "px-route-1",
                "provider": "claude",
                "lane": "call",
                "model": "claude-opus-4-6",
                "mode": "sandbox",
                "target_home": sb_home,
                "ephemeral": True,
                "alternate_providers": ["agy"],
            },
        )
        assert prep["provider"] == "agy"
        assert "proxy_mode" not in prep
        assert prep["host_config_dir"].endswith("/gemini")
        assert "real-ag-1" not in json.dumps(prep)
        ca_path = prep["env"]["SSL_CERT_FILE"]
        assert {"src": ca_path, "dst": ca_path, "rw": False} in prep["mounts"]
        assert any(m["dst"] == f"{sb_home}/.gemini" and m["rw"] for m in prep["mounts"])

        # Selected agy domain succeeds with real ag-1 token.
        code_ok, body_ok = _proxy_https_request(
            prep["env"]["HTTPS_PROXY"],
            ca_path,
            "cloudcode-pa.googleapis.com",
            "/v1internal:generateContent",
        )
        assert code_ok == 200
        assert json.loads(body_ok)["auth"] == "Bearer real-ag-1-v1"

        # Requested (unselected) claude domain is rejected by proxy allowlist.
        code_deny, _ = _proxy_https_request(
            prep["env"]["HTTPS_PROXY"],
            ca_path,
            "api.anthropic.com",
            "/v1/messages",
        )
        assert code_deny == 403

        rel = _release(hcfg, prep)
        assert rel == {"v": 1, "status": "released", "cleaned": True}
        assert (
            _proxy_https_request(
                prep["env"]["HTTPS_PROXY"],
                ca_path,
                "cloudcode-pa.googleapis.com",
                "/v1internal:generateContent",
            )[0]
            == 407
        )

        local = replace(hcfg, proxy_url="local:8734")
        routed = prepare(
            local,
            {
                "v": 1,
                "session_id": "px-route-local",
                "provider": "claude",
                "alternate_providers": ["agy"],
                "lane": "call",
                "ephemeral": True,
            },
        )
        assert routed["provider"] == "agy"
        assert routed["env"]["HTTPS_PROXY"].endswith("@127.0.0.1:8736")
        _release(local, routed)
    finally:
        daemon.stop()
        eng.close()
        up_loop.call_soon_threadsafe(up_loop.stop)
        up_thread.join(timeout=3.0)


def _acquire_with_concurrent_agy_holder(containers_root: str, cdir: Path) -> Any:
    orig_acquire = proto._acquire_from_daemon

    def _wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        acq = orig_acquire(*args, **kwargs)
        save_lease_record(
            containers_root,
            "other-holder",
            {
                "lease_id": "other-holder",
                "lease_epoch": 1,
                "provider": "agy",
                "container_dir": str(cdir),
                "expires_at": time.time() + 1800.0,
                "local_expires_at": time.time() + 1800.0,
            },
        )
        return acq

    return _wrapped


def test_hook_response_validation_conflict_check_and_routed_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clock, eng, daemon, hcfg, _state_dir, _ = _setup_mixed_pool(tmp_path)
    try:
        # 1. _parse_acquire_response rejects unexpected or mismatched provider.
        base_acq = {
            "provider": "codex",
            "lease_epoch": 1,
            "lease_token": "tok-1",
            "credential": {"provider": "codex", "payload": {"k": "v"}},
        }
        with pytest.raises(HookError) as bad_prov:
            proto._parse_acquire_response(base_acq, "claude", ("agy",))
        assert bad_prov.value.exit_code == EXIT_DAEMON_ERROR
        assert bad_prov.value.error == "invalid_daemon_response"

        mismatch_acq = {
            "provider": "agy",
            "lease_epoch": 1,
            "lease_token": "tok-1",
            "credential": {"provider": "claude", "payload": {"k": "v"}},
        }
        with pytest.raises(HookError) as bad_cred:
            proto._parse_acquire_response(mismatch_acq, "claude", ("agy",))
        assert bad_cred.value.error == "invalid_daemon_response"

        # 2. Container conflict on routed provider (agy) is caught and daemon released.
        cdir = Path(hcfg.containers_root) / "conflict-sess"
        ag_tok_existing = (
            cdir / "gemini" / "antigravity-cli" / "antigravity-oauth-token"
        )
        ag_tok_existing.parent.mkdir(parents=True)
        ag_tok_existing.write_text("active-other-token", encoding="utf-8")
        with monkeypatch.context() as m:
            m.setattr(
                proto,
                "_acquire_from_daemon",
                _acquire_with_concurrent_agy_holder(hcfg.containers_root, cdir),
            )
            with pytest.raises(HookError) as conf_err:
                prepare(
                    hcfg,
                    {
                        "v": 1,
                        "session_id": "conflict-sess",
                        "provider": "claude",
                        "lane": "call",
                        "ephemeral": True,
                        "alternate_providers": ["agy"],
                    },
                )
        assert conf_err.value.exit_code == EXIT_USAGE
        assert conf_err.value.error == "container_in_use"
        assert conf_err.value.details["active_lease_id"] == "other-holder"
        assert ag_tok_existing.read_text(encoding="utf-8") == "active-other-token"
        assert load_lease_record(hcfg.containers_root, "other-holder") is not None
        assert eng.active_leases() == []

        # 3. Rollback after routed materialization clears staged agy token and lease.
        def _fail_mounts(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated post-materialize failure")

        monkeypatch.setattr(proto.launch, "build_mounts_and_env", _fail_mounts)
        with pytest.raises(RuntimeError, match="simulated post-materialize failure"):
            prepare(
                hcfg,
                {
                    "v": 1,
                    "session_id": "rb-route",
                    "provider": "claude",
                    "lane": "call",
                    "ephemeral": True,
                    "alternate_providers": ["agy"],
                },
            )
        monkeypatch.undo()
        rb_tok = (
            Path(hcfg.containers_root)
            / "rb-route"
            / "gemini"
            / "antigravity-cli"
            / "antigravity-oauth-token"
        )
        assert not rb_tok.exists()
        assert load_lease_record(hcfg.containers_root, "rb-route") is None
        assert eng.active_leases() == []
    finally:
        daemon.stop()
        eng.close()
