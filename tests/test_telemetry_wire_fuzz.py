"""Wire-fuzz harness tests for mandatory telemetry-off enforcement."""

from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from _wire_fuzz_fakes import make_req
from e2e import wire_fuzz_case1
from e2e.wire_fuzz_diff import diff_wire_captures
from e2e.wire_fuzz_pki import FuzzCA, init_ca_dir
from e2e.wire_fuzz_proxy import MitmCaptureProxy, make_mitm_upstream_dialer
from e2e.wire_fuzz_replies import FaultConfig
from e2e.wire_fuzz_seed import materialize_vanilla_container
from e2e.wire_fuzz_spec import WireFuzzSpec
from e2e.wire_fuzz_telemetry import diff_body_aligned

from cliproxycli.hook.container_links import TEMPLATES_DIR
from cliproxycli.proxy.dialer import UpstreamConnectError


def _wire_req(
    host: str, path: str, *, method: str = "POST", source: str = "session"
) -> dict[str, Any]:
    return make_req(f"{method} {host}{path}", body_json={}, source=source)


def _wire_run(reqs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "returncode": 0,
        "wire": {"requests": reqs, "errors": []},
    }


@pytest.mark.parametrize(
    ("spec", "leak_req", "expect_leak"),
    [
        (
            WireFuzzSpec("t_cl", 1, "claude", "host", "oneshot"),
            _wire_req("api.anthropic.com", "/api/event_logging/v2/batch"),
            True,
        ),
        (
            WireFuzzSpec("t_cl_eval", 1, "claude", "host", "oneshot"),
            _wire_req("api.anthropic.com", "/api/eval/sdk-abc"),
            True,
        ),
        (
            WireFuzzSpec("t_cx_otlp", 1, "codex", "host", "oneshot"),
            _wire_req("ab.chatgpt.com", "/otlp/v1/metrics"),
            True,
        ),
        (
            WireFuzzSpec("t_cx_an", 1, "codex", "host", "oneshot"),
            _wire_req("chatgpt.com", "/backend-api/codex/analytics-events/events"),
            True,
        ),
        (
            WireFuzzSpec("t_ag_acp", 1, "agy", "host", "acp"),
            _wire_req("play.googleapis.com", "/log"),
            True,
        ),
        (
            WireFuzzSpec("t_ag_acl", 1, "agy", "host", "acp"),
            _wire_req(
                "daily-cloudcode-pa.googleapis.com", "/v1internal:writeTrajectoryAcls"
            ),
            True,
        ),
        (
            WireFuzzSpec("t_ag_px_cli", 1, "agy", "host", "oneshot"),
            _wire_req("play.googleapis.com", "/log"),
            True,
        ),
        (
            WireFuzzSpec("t_cl_d", 1, "claude", "host", "oneshot"),
            _wire_req("api.anthropic.com", "/api/eval/sdk-abc", source="daemon"),
            True,
        ),
        (
            WireFuzzSpec("t_cx_d", 1, "codex", "host", "oneshot"),
            _wire_req(
                "chatgpt.com",
                "/backend-api/codex/analytics-events/events",
                source="daemon",
            ),
            True,
        ),
        (
            WireFuzzSpec("t_ag_d", 1, "agy", "host", "acp"),
            _wire_req("play.googleapis.com", "/log", source="daemon"),
            False,
        ),
    ],
)
def test_wire_fuzz_telemetry_leak_invariant(
    spec: WireFuzzSpec, leak_req: dict[str, Any], expect_leak: bool
) -> None:
    core = {
        "claude": _wire_req("api.anthropic.com", "/v1/messages"),
        "codex": _wire_req("chatgpt.com", "/backend-api/codex/responses"),
        "agy": _wire_req(
            "daily-cloudcode-pa.googleapis.com", "/v1internal:streamGenerateContent"
        ),
    }[spec.provider]
    other = {**leak_req, "body_json": {"event_id": "other"}}
    runs = (_wire_run([core, leak_req]), _wire_run([core, other]))
    findings = diff_wire_captures(spec, runs, [])
    leaks = [f for f in findings if f.category == "telemetry_leak"]
    assert bool(leaks) is expect_leak
    assert all(f.allowlisted is None for f in leaks)
    if expect_leak:
        assert findings == leaks


def test_claude_resume_turn1_auth_check_runs_on_ab_only() -> None:
    spec = WireFuzzSpec("t_cl_rs", 1, "claude", "host", "resume_switch")
    t1_cl2 = _wire_req("api.anthropic.com", "/v1/messages")
    t1_cl2["headers"] = {"host": "api.anthropic.com", "authorization": "Bearer cl-2"}
    t1_cl2["headers_list"] = [
        ["host", "api.anthropic.com"],
        ["authorization", "Bearer cl-2"],
    ]
    run = {
        "returncode": 0,
        "turn2_ran": True,
        "turn1_wire": {"requests": [t1_cl2], "errors": []},
        "wire": {"requests": [t1_cl2], "errors": []},
    }
    ab = diff_wire_captures(spec, (run, run), [], is_aa=False)
    assert any(
        f.category == "header_diff" and "expected cl-1 auth" in f.detail for f in ab
    )
    aa = diff_wire_captures(spec, (run, run), [], is_aa=True)
    assert not any("expected cl-1 auth" in f.detail for f in aa)


def test_mitm_proxy_blocks_connect_hosts_for_session_only() -> None:
    with tempfile.TemporaryDirectory(prefix="cpx-blk-", dir="/tmp") as td:
        root = Path(td)
        ca_dir = root / "ca"
        init_ca_dir(ca_dir)
        ca = FuzzCA(ca_dir, root / "pki")
        sock_path = str(root / "p.sock")
        daemon_sock = str(root / "d.sock")
        proxy = MitmCaptureProxy(
            sock_path, ca, int(time.time()), daemon_sock_path=daemon_sock
        )
        proxy.start()
        try:
            proxy.reset(
                FaultConfig(block_connect_hosts=frozenset({"play.googleapis.com"}))
            )
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                cli.connect(sock_path)
                cli.sendall(
                    b"CONNECT play.googleapis.com:443 HTTP/1.1\r\n"
                    b"Host: play.googleapis.com:443\r\n\r\n"
                )
                resp = cli.recv(1024)
            assert resp.startswith(b"HTTP/1.1 403 Forbidden")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as dcli:
                dcli.connect(daemon_sock)
                dcli.sendall(
                    b"CONNECT play.googleapis.com:443 HTTP/1.1\r\n"
                    b"Host: play.googleapis.com:443\r\n\r\n"
                )
                dresp = dcli.recv(1024)
            assert dresp.startswith(b"HTTP/1.1 200 Connection Established")
            snap = proxy.snapshot()
            assert snap["requests"] == []
            by_src = {c["source"]: c["blocked"] for c in snap["connects"]}
            assert by_src == {"session": True, "daemon": False}
        finally:
            proxy.stop()


def test_case1_turn2_reset_preserves_block_connect_hosts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    resets: list[FaultConfig | None] = []

    class _FakeProxy:
        def reset(self, faults: FaultConfig | None = None) -> None:
            resets.append(faults)

        def snapshot(self) -> dict[str, Any]:
            return {"connects": [], "requests": [], "errors": []}

    def _fake_driver(
        _launcher: Any,
        _spec: Any,
        _opts: Any,
        *,
        prompt: str = "",
        resume_id: str | None = None,
    ) -> dict[str, Any]:
        del prompt
        return {
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "session_id": resume_id or "ag-sess-1",
        }

    monkeypatch.setattr(wire_fuzz_case1, "run_driver", _fake_driver)
    home = tmp_path / "home"
    home.mkdir()
    ctx = SimpleNamespace(
        spec=WireFuzzSpec("t_ag_rs", 1, "agy", "host", "resume_switch"),
        launcher=SimpleNamespace(
            home=home,
            work=tmp_path / "work",
            scratch=tmp_path / "scratch",
            daemon_sock=None,
            daemon_port=None,
        ),
        sid="s1",
        target_home=home,
        ext_root=tmp_path / "ext",
        now_int=int(time.time()),
        faults=FaultConfig(reject_claude_token="tok-1"),
        proxy=_FakeProxy(),
    )
    out = wire_fuzz_case1.run_case1(ctx)
    assert out["turn2_ran"] is True
    assert len(resets) == 2
    assert resets[0] is not None and resets[0].reject_claude_token == "tok-1"
    assert resets[0].block_connect_hosts == frozenset(
        {"ab.chatgpt.com", "play.googleapis.com"}
    )
    assert resets[1] is not None and resets[1].reject_claude_token is None
    assert resets[1].block_connect_hosts == frozenset(
        {"ab.chatgpt.com", "play.googleapis.com"}
    )


def test_vanilla_claude_container_sets_telemetry_off_independently(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    tpl = croot / TEMPLATES_DIR / "claude"
    tpl.mkdir(parents=True)
    (tpl / "settings.json").write_text(
        json.dumps({"permissions": {"defaultMode": "default"}}), encoding="utf-8"
    )
    dst = tmp_path / "vanilla" / "claude"
    spec = WireFuzzSpec("t_cl_v", 1, "claude", "host", "oneshot")
    materialize_vanilla_container(dst, croot, spec, int(time.time()))
    assert json.loads((dst / "settings.json").read_text(encoding="utf-8")) == {
        "permissions": {"defaultMode": "default"},
        "env": {"DISABLE_TELEMETRY": "1"},
    }


def test_clearcut_retries_do_not_hide_invalid_final_markers() -> None:
    def batch(*flags: int | None) -> dict[str, Any]:
        attempts = [
            {"f12": 200, **({"f24": f} if f is not None else {})} for f in flags
        ]
        return {"log_event": [{"source_extension": {"f10": {"f16": attempts}}}]}

    ep = "POST play.googleapis.com/log[log_source=2992]"
    for short, long in ((batch(1, 1), batch(1, 1, 1)), (batch(2), batch(None, 2))):
        for a, b in ((short, long), (long, short)):
            diffs = diff_body_aligned("agy", ep, a, b)
            assert any(".f16[" in path for path, _, _ in diffs)


@pytest.mark.parametrize(
    ("rc", "error", "tokens", "status"),
    [
        (1, None, {"access_token": "new", "refresh_token": "r"}, 502),
        (0, "rpc", {"access_token": "new", "refresh_token": "r"}, 502),
        (0, None, "unchanged", 502),
        (0, None, None, 502),
        (0, None, [], 502),
        (0, None, {"access_token": "new"}, 502),
        (0, None, {"access_token": "new", "refresh_token": ""}, 502),
        (0, None, {"access_token": "new", "refresh_token": 42}, 502),
        (0, None, {"access_token": "new", "refresh_token": "r"}, 200),
    ],
)
def test_case1_requires_success_and_rotated_token(
    tmp_path: Path, rc: int, error: str | None, tokens: Any, status: int
) -> None:
    launcher = mock.Mock(scratch=tmp_path)

    def refresh(_launcher: Any, home: Path) -> dict[str, Any]:
        if tokens != "unchanged":
            (home / "auth.json").write_text(json.dumps({"tokens": tokens}))
        return {"returncode": rc, "error": error}

    (tmp_path / "auth.json").write_text(
        '{"tokens":{"access_token":"old","refresh_token":"r"}}'
    )
    ctx = SimpleNamespace(
        launcher=launcher,
        now_int=int(time.time()),
        spec=WireFuzzSpec(
            "cx", 1, "codex", "host", "oneshot", token_state="near_expiry"
        ),
    )
    with mock.patch.object(wire_fuzz_case1, "run_codex_native_refresh", refresh):
        srv = wire_fuzz_case1.Case1CodexRefreshServer(launcher, tmp_path).start()
        conn = HTTPConnection("127.0.0.1", srv.port, timeout=3)
        try:
            conn.request("POST", "/oauth/token")
            response = conn.getresponse()
            assert response.status == status
            assert b"old" not in response.read()
        finally:
            conn.close()
            srv.stop()
        dest = tmp_path / "dest"
        dest.mkdir()
        if status == 200:
            wire_fuzz_case1._setup_codex_refresh(ctx, dest)
            assert "new" in (dest / "auth.json").read_text()
        else:
            with pytest.raises(RuntimeError, match="refresh"):
                wire_fuzz_case1._setup_codex_refresh(ctx, dest)
            assert not (dest / "auth.json").exists()


@pytest.mark.parametrize("reply", [b"HTTP/1.1 200", b"x" * 128])
def test_mitm_bad_connect_reply_closes_stream(tmp_path: Path, reply: bytes) -> None:
    init_ca_dir(tmp_path)
    dial = make_mitm_upstream_dialer(1, str(tmp_path / "ca.crt"))

    async def run() -> None:
        reader = asyncio.StreamReader(limit=64)
        reader.feed_data(reply)
        reader.feed_eof()
        writer = mock.Mock(drain=mock.AsyncMock())
        with (
            mock.patch.object(
                asyncio, "open_connection", return_value=(reader, writer)
            ),
            pytest.raises(UpstreamConnectError) as err,
        ):
            await dial("example.test", 443)
        assert err.value.status_code == 502
        writer.close.assert_called_once()

    asyncio.run(run())
