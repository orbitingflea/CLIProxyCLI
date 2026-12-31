"""Failed lease saves over HTTP, and provider refresh issues."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_daemon_pool import KEY_B, SIGN_KEY, FakeClock, _install_fakes
from test_daemon_server import MGMT_KEY, PROXY_KEY, _http_json

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.lease_core import LeaseTable
from cliproxycli.daemon.types import SyncItem
from cliproxycli.model import AccountSpec
from cliproxycli.providers.base import (
    LeaseContext,
    RefreshError,
    rpc_refresh_needs_login,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter


def test_http_release_revoke_and_reload_fail_when_leases_are_not_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#93: release, revoke, and reload fail when the leases are not saved."""
    clock = FakeClock()
    cfg_file = tmp_path / "config.toml"
    state_dir, h1 = tmp_path / "state", tmp_path / "h1"

    def _write_cfg(*, include_px: bool) -> None:
        px_block = (
            f'[[clients]]\nname = "px"\nkey = "{PROXY_KEY}"\nrole = "runner"\n'
            if include_px
            else ""
        )
        cfg_file.write_text(
            f'state_dir = "{state_dir}"\n'
            "lease_ttl_s = 60.0\n"
            "recovery_window_s = 30.0\n"
            f'[management]\nlisten = "127.0.0.1"\nkey = "{MGMT_KEY}"\n'
            f"{px_block}"
            f'[[clients]]\nname = "dr"\nkey = "{KEY_B}"\nrole = "runner"\n'
            f'[[accounts]]\nid = "cl-1"\nprovider = "claude"\nhome = "{h1}"\n',
            encoding="utf-8",
        )
        cfg_file.chmod(0o600)

    _write_cfg(include_px=True)
    store = ConfigStore.load(cfg_file)
    eng = PoolEngine(store, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    daemon.start()
    try:
        assert daemon.management_url is not None
        leases = [
            _http_json(
                daemon.base_url,
                "POST",
                "/v1/leases/acquire",
                key=PROXY_KEY,
                body={"lease_id": lid, "provider": "claude", "lane": "long"},
            )
            for lid in ("l-rel", "l-rev", "l-rld")
        ]
        assert [code for code, _ in leases] == [200, 200, 200]
        b1, b2, b3 = (body for _, body in leases)

        save = LeaseTable.save
        fail_io = True

        def _flaky(*args: Any, **kwargs: Any) -> None:
            if fail_io:
                raise sqlite3.OperationalError("disk full")
            save(*args, **kwargs)

        monkeypatch.setattr(LeaseTable, "save", _flaky)

        rc_rel1, _ = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/l-rel/release",
            key=PROXY_KEY,
            body={"lease_epoch": b1["lease_epoch"]},
        )
        assert rc_rel1 == 500
        rc_rel2, _ = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/l-rel/release",
            key=PROXY_KEY,
            body={"lease_epoch": b1["lease_epoch"]},
        )
        assert rc_rel2 == 500

        rc_rev, _ = _http_json(
            daemon.management_url,
            "POST",
            "/v1/management/revoke/lease/px/l-rev",
            key=MGMT_KEY,
        )
        assert rc_rev == 500

        _write_cfg(include_px=False)
        rc_rld, _ = _http_json(
            daemon.management_url, "POST", "/v1/management/reload", key=MGMT_KEY
        )
        assert rc_rld == 500

        fail_io = False
        _write_cfg(include_px=True)
        rc_rld_ok, _ = _http_json(
            daemon.management_url, "POST", "/v1/management/reload", key=MGMT_KEY
        )
        assert rc_rld_ok == 200
        rc_rel_ok, rel_body = _http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/l-rel/release",
            key=PROXY_KEY,
            body={"lease_epoch": b1["lease_epoch"]},
        )
        assert rc_rel_ok == 200 and rel_body["status"] == "stale_ignored"
    finally:
        daemon.stop()
        eng.close()

    eng2 = PoolEngine(store.current, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fakes(eng2, clock)
    res = eng2.sync(
        "px",
        [
            SyncItem(b1["lease_token"]),
            SyncItem(b2["lease_token"]),
            SyncItem(b3["lease_token"]),
        ],
    )
    assert [r.status for r in res] == ["stale", "stale", "stale"]
    eng2.close()


def test_rpc_refresh_needs_login_and_codex_classification(tmp_path: Path) -> None:
    """#94 & #103: error-free replies and transient RPC text stay false."""
    assert rpc_refresh_needs_login(None) is False
    assert rpc_refresh_needs_login({"id": 1, "result": {}}) is False
    assert rpc_refresh_needs_login({"id": 1, "result": {"account": None}}) is False
    assert (
        rpc_refresh_needs_login(
            {"id": 1, "result": {"account": None, "requiresOpenaiAuth": False}}
        )
        is False
    )
    assert (
        rpc_refresh_needs_login(
            {
                "id": 1,
                "result": {
                    "account": {"email": "u@example.test"},
                    "requiresOpenaiAuth": True,
                },
            }
        )
        is False
    )
    assert (
        rpc_refresh_needs_login(
            {"id": 1, "result": {"account": None, "requiresOpenaiAuth": True}}
        )
        is True
    )
    assert (
        rpc_refresh_needs_login({"id": 1, "result": {"requiresOpenaiAuth": True}})
        is True
    )

    transient_errors: list[dict[str, Any]] = [
        {"id": 1, "error": {"code": -32000, "message": "refresh_token rpc timed out"}},
        {
            "id": 1,
            "error": {"code": -32401, "message": "upstream 503 during refresh_token"},
        },
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "request req-40123 failed talking to login service",
            },
        },
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "timeout connecting to login endpoint",
            },
        },
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "gateway error",
                "data": {"request_id": "trace-14019", "unauthorized": False},
            },
        },
    ]
    for reply in transient_errors:
        assert rpc_refresh_needs_login(reply) is False, reply

    auth_errors: list[dict[str, Any]] = [
        {"id": 1, "error": {"code": 401, "message": "denied"}},
        {"id": 1, "error": {"code": -32000, "message": "invalid_grant"}},
        {"id": 1, "error": {"code": -32000, "message": "HTTP 401 from auth server"}},
        {"id": 1, "error": {"code": -32000, "message": "status_code=401"}},
        {"id": 1, "error": {"code": -32000, "message": "refresh_token_reused"}},
        {"id": 1, "error": {"code": -32000, "message": "please re-authenticate"}},
        {"id": 1, "error": {"code": -32000, "message": "Login required"}},
        {"id": 1, "error": {"code": -32000, "message": "Please log in again"}},
        {"id": 1, "error": {"code": -32000, "message": "Authentication required"}},
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "failed",
                "codexErrorInfo": {"other": {"httpStatusCode": 401}},
            },
        },
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "failed",
                "data": {"httpStatusCode": 401},
            },
        },
        {
            "id": 1,
            "error": {
                "code": -32000,
                "message": "failed",
                "data": {"codexErrorInfo": {"unauthorized": {"httpStatusCode": 401}}},
            },
        },
    ]
    for reply in auth_errors:
        assert rpc_refresh_needs_login(reply) is True, reply

    clock = FakeClock()
    home = tmp_path / "cx-home"
    home.mkdir(mode=0o700)
    auth_path = home / "auth.json"
    auth_path.write_text(
        json.dumps({"tokens": {"access_token": "cx-at", "refresh_token": "cx-rt"}}),
        encoding="utf-8",
    )
    mode_file = tmp_path / "mode.txt"
    script = tmp_path / "fake_cx.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"mode = open({str(mode_file)!r}).read().strip()\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if 'id' not in m: continue\n"
        "    if m['method'] == 'initialize':\n"
        "        out = {'id': m['id'], 'result': {}}\n"
        "    elif mode == 'unrotated':\n"
        "        out = {'id': m['id'], 'result': {'account': {'email': 'a@b.test'},\n"
        "               'requiresOpenaiAuth': True}}\n"
        "    elif mode == 'logged_out_result':\n"
        "        out = {'id': m['id'], 'result': {'account': None,\n"
        "               'requiresOpenaiAuth': True}}\n"
        "    elif mode == 'transient_marker':\n"
        "        out = {'id': m['id'], 'error': {'code': -32401,\n"
        "               'message': 'refresh_token rpc failed (req-40123)'}}\n"
        "    elif mode == 'cleared':\n"
        "        os.unlink(os.path.join(os.environ['CODEX_HOME'], 'auth.json'))\n"
        "        out = {'id': m['id'], 'result': {'account': None}}\n"
        "    elif mode == 'login_required':\n"
        "        out = {'id': m['id'], 'error': {'code': -32000,\n"
        "               'message': 'Login required: please run codex login'}}\n"
        "    else:\n"
        "        out = {'id': m['id'], 'error': {'code': -32000,\n"
        "               'message': 'refresh_token_reused'}}\n"
        "    print(json.dumps(out), flush=True)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    adapter = CodexAdapter(
        AccountConfig(AccountSpec("cx-1", "codex"), str(home)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(script)], {"CODEX_HOME": h}),
        clock=clock,
    )
    ctx = LeaseContext(force_refresh=True)
    for mode, expected in (
        ("unrotated", False),
        ("transient_marker", False),
        ("logged_out_result", True),
        ("revoked", True),
        ("login_required", True),
        ("cleared", True),
    ):
        auth_path.write_text(
            json.dumps({"tokens": {"access_token": "cx-at", "refresh_token": "cx-rt"}}),
            encoding="utf-8",
        )
        mode_file.write_text(mode, encoding="utf-8")
        with pytest.raises(RefreshError) as err:
            adapter.issue_credential(ctx)
        assert err.value.needs_login is expected


def test_claude_refresh_distinguishes_timeout_crash_and_cleared_auth(
    tmp_path: Path,
) -> None:
    """#95: Claude timeout/crash keeps needs_login=False; cleared creds set True."""
    clock = FakeClock()
    home = tmp_path / "cl-home"
    home.mkdir(mode=0o700)
    cred_path = home / ".credentials.json"
    orig_exp_ms = int((clock() + 10) * 1000)

    def _reset_creds() -> None:
        cred_path.write_text(
            json.dumps(
                {
                    "claudeAiOauth": {
                        "accessToken": "at-1",
                        "refreshToken": "rt-1",
                        "expiresAt": orig_exp_ms,
                    }
                }
            ),
            encoding="utf-8",
        )

    mode_file = tmp_path / "cl_mode.txt"
    script = tmp_path / "fake_cl.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"mode = open({str(mode_file)!r}).read().strip()\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if m.get('type') == 'control_request':\n"
        "        resp = {'request_id': m['request_id'], 'subtype': 'success',\n"
        "                'response': {}}\n"
        "        print(json.dumps({'type': 'control_response', 'response': resp}),\n"
        "              flush=True)\n"
        "        if mode == 'crash':\n"
        "            sys.exit(1)\n"
        "        if mode == 'cleared':\n"
        "            p = os.path.join(os.environ['CLAUDE_CONFIG_DIR'],\n"
        "                             '.credentials.json')\n"
        "            open(p, 'w').write(json.dumps({}))\n"
        "            sys.exit(0)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(home)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=clock,
        run_timeout_s=5.0,
    )

    _reset_creds()
    mode_file.write_text("crash", encoding="utf-8")
    t0 = time.monotonic()
    with pytest.raises(RefreshError) as crash_err:
        adapter.issue_credential()
    assert crash_err.value.needs_login is False
    assert time.monotonic() - t0 < 2.0
    assert (
        json.loads(cred_path.read_text())["claudeAiOauth"]["expiresAt"] == orig_exp_ms
    )

    _reset_creds()
    mode_file.write_text("cleared", encoding="utf-8")
    with pytest.raises(RefreshError) as clear_err:
        adapter.issue_credential()
    assert clear_err.value.needs_login is True

    _reset_creds()
    mode_file.write_text("timeout", encoding="utf-8")
    timeout_adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(home)),
        parse_config({"refresh_margin_s": 600.0}),
        command=lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h}),
        clock=clock,
        run_timeout_s=0.3,
    )
    with pytest.raises(RefreshError) as to_err:
        timeout_adapter.issue_credential()
    assert to_err.value.needs_login is False
    assert (
        json.loads(cred_path.read_text())["claudeAiOauth"]["expiresAt"] == orig_exp_ms
    )
