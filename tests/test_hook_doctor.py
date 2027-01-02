"""End-to-end tests for `cliproxycli-hook doctor`."""

from __future__ import annotations

import http.server
import io
import json
import os
import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from _hook_helpers import HookDaemonSpec, live_hook_daemon, write_shim
from test_daemon_server import RUNNER_KEY

import cliproxycli.hook.container_gc as container_gc_mod
import cliproxycli.hook.doctor as doctor_mod
from cliproxycli._forwarder_shared import forwarder_port
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.state import EXIT_USAGE


def _run_doctor_cli(argv: list[str], *, env: dict[str, str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(argv, out_stream=out, err_stream=err, env=env)
    return rc, out.getvalue(), err.getvalue()


def _by_name(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in report["checks"]}


@contextmanager
def _stub_http(
    routes: dict[str, tuple[int, bytes]],
) -> Generator[str]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def do_GET(self) -> None:
            status, body = routes.get(self.path, (404, b"not found"))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_doctor_healthy_end_to_end_json_and_human(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    for name in ("claude", "codex", "agy", "bwrap"):
        write_shim(bin_dir / name, "import sys; sys.exit(0)\n")
    accounts = [
        {"id": "c1", "provider": "claude", "home": str(tmp_path / "a1")},
        {"id": "x1", "provider": "codex", "home": str(tmp_path / "a2")},
    ]
    spec = HookDaemonSpec(refresh=("c1", "x1"))
    with live_hook_daemon(tmp_path, accounts, spec) as (_, _, daemon):
        env = {
            "HOME": str(home),
            "PATH": str(bin_dir),
            "CLIPROXYCLI_KEY": RUNNER_KEY,
        }
        rc, out, err = _run_doctor_cli(
            [
                "--url",
                daemon.base_url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
                "--provider",
                "codex",
            ],
            env=env,
        )
        assert rc == 0, err
        assert err == ""
        assert RUNNER_KEY not in out
        report = json.loads(out)
        assert report["v"] == 1
        assert report["ok"] is True
        checks = _by_name(report)
        assert checks["config"]["status"] == "ok"
        assert checks["daemon"]["status"] == "ok"
        assert checks["daemon"]["details"]["providers"]["claude"]["healthy"] == 1
        assert checks["proxy_ca"]["status"] == "ok"
        assert checks["proxy"]["status"] == "skip"
        assert checks["binaries"]["status"] == "ok"
        assert checks["containers"]["status"] == "ok"

        rc_txt, out_txt, _ = _run_doctor_cli(
            [
                "--url",
                daemon.base_url,
                "--home",
                str(home),
                "doctor",
                "--provider",
                "claude",
            ],
            env=env,
        )
        assert rc_txt == 0
        assert "cliproxycli-hook doctor: OK" in out_txt
        assert RUNNER_KEY not in out_txt


def test_doctor_config_failure_skips_network_and_hides_secrets(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    cfg_dir = home / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    secret = "secret-token-must-never-appear-123456"
    (cfg_dir / "hook.json").write_text(f'{{"key": "{secret}",\n', encoding="utf-8")

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--provider", "claude"],
        env={"HOME": str(home), "PATH": ""},
    )
    assert rc == 1
    assert secret not in out
    checks = _by_name(json.loads(out))
    assert checks["config"]["status"] == "fail"
    assert checks["config"]["details"]["error"] == "invalid_hook_config"
    assert checks["daemon"]["status"] == "skip"
    assert checks["proxy_ca"]["status"] == "skip"
    assert checks["containers"]["status"] == "skip"

    (cfg_dir / "hook.json").unlink()
    rc2, out2, _ = _run_doctor_cli(
        [
            "--url",
            f"http://u:{secret}",
            "--proxy-url",
            f"http://p:{secret}",
            "--home",
            str(home),
            "doctor",
            "--json",
            "--offline",
            "--provider",
            "claude",
        ],
        env={"HOME": str(home), "CLIPROXYCLI_KEY": "short", "PATH": ""},
    )
    assert rc2 == 1
    assert secret not in out2
    checks2 = _by_name(json.loads(out2))
    assert checks2["config"]["status"] == "fail"
    assert "invalid server URL" in checks2["config"]["summary"]
    assert "invalid proxy URL" in checks2["config"]["summary"]
    assert "client key format invalid" in checks2["config"]["summary"]

    rc3, out3, _ = _run_doctor_cli(
        [
            "--url",
            f"http://127.0.0.1:8731/gw/{secret}",
            "--home",
            str(home),
            "doctor",
            "--json",
            "--offline",
            "--provider",
            "claude",
        ],
        env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
    )
    assert rc3 == 0
    assert secret not in out3
    assert _by_name(json.loads(out3))["config"]["details"]["server_origin"] == (
        "http://127.0.0.1:8731"
    )

    rc4, out4, _ = _run_doctor_cli(
        ["--key-file", secret, "--home", str(home), "doctor", "--json", "--offline"],
        env={"HOME": str(home), "PATH": ""},
    )
    assert rc4 == 1
    assert secret not in out4
    assert (
        _by_name(json.loads(out4))["config"]["details"]["error"]
        == "key_file_unreadable"
    )


def test_doctor_daemon_auth_non_json_and_ca_validation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    accounts = [{"id": "c1", "provider": "claude", "home": str(tmp_path / "a1")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(refresh=("c1",))) as (
        _,
        _,
        daemon,
    ):
        rc, out, _ = _run_doctor_cli(
            [
                "--url",
                daemon.base_url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
            ],
            env={
                "HOME": str(home),
                "CLIPROXYCLI_KEY": "wrong-key-with-valid-length-1234",
                "PATH": "",
            },
        )
        assert rc == 1
        checks = _by_name(json.loads(out))
        assert checks["daemon"]["status"] == "fail"
        assert checks["daemon"]["details"]["http_status"] == 401
        assert checks["proxy_ca"]["details"]["http_status"] == 401

    bad_pem = b"-----BEGIN CERTIFICATE-----\nZm9v\n-----END CERTIFICATE-----\n"
    with _stub_http(
        {"/v1/usage": (500, b"<html>error</html>"), "/v1/ca.pem": (200, bad_pem)}
    ) as url:
        rc2, out2, _ = _run_doctor_cli(
            [
                "--url",
                url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
            ],
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        )
        assert rc2 == 1
        checks2 = _by_name(json.loads(out2))
        assert checks2["daemon"]["details"]["http_status"] == 500
        assert "HTTP 500" in checks2["daemon"]["summary"]
        assert checks2["proxy_ca"]["status"] == "fail"
        assert "invalid PEM/X.509" in checks2["proxy_ca"]["summary"]

    usage_mixed = json.dumps(
        {
            "accounts": [
                {"provider": "claude", "health": "rate_limited", "read_at": 100.0},
            ]
        }
    ).encode("utf-8")
    with _stub_http({"/v1/usage": (200, usage_mixed), "/v1/ca.pem": (404, b"")}) as url:
        rc3, out3, _ = _run_doctor_cli(
            [
                "--url",
                url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
            ],
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        )
        assert rc3 == 0
        checks3 = _by_name(json.loads(out3))
        assert checks3["daemon"]["status"] == "warn"
        assert checks3["daemon"]["details"]["providers"]["claude"]["rate_limited"] == 1

        rc4, out4, _ = _run_doctor_cli(
            [
                "--url",
                url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
                "--provider",
                "codex",
            ],
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        )
        assert rc4 == 1
        checks4 = _by_name(json.loads(out4))
        assert checks4["daemon"]["status"] == "fail"
        assert "codex" in checks4["daemon"]["summary"]

    non_ascii_pem = (
        b"\xef\xbb\xbf-----BEGIN CERTIFICATE-----\nZm9v\n-----END CERTIFICATE-----\n"
    )
    with _stub_http(
        {"/v1/usage": (200, usage_mixed), "/v1/ca.pem": (200, non_ascii_pem)}
    ) as url:
        rc5, out5, _ = _run_doctor_cli(
            [
                "--url",
                url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
            ],
            env={"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""},
        )
        assert rc5 == 1
        assert _by_name(json.loads(out5))["proxy_ca"]["status"] == "fail"


def test_doctor_offline_binaries_proxy_and_containers(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "CLAUDE.md").write_text("# test\n", encoding="utf-8")
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}

    rc_fresh, out_fresh, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc_fresh == 0
    fresh_c = _by_name(json.loads(out_fresh))["containers"]
    assert fresh_c["status"] == "warn"
    assert fresh_c["details"]["exists"] is False
    assert fresh_c["details"]["template_drifts"] >= 1

    croot = home / ".agent-containers"
    leases = croot / "_leases"
    leases.mkdir(parents=True)
    (leases / "old.json").write_text(
        json.dumps({"lease_id": "old", "expires_at": 1.0}), encoding="utf-8"
    )

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "agy"],
        env=env,
    )
    assert rc == 1
    checks = _by_name(json.loads(out))
    assert checks["daemon"]["status"] == "skip"
    assert checks["binaries"]["status"] == "fail"
    assert "bwrap" in checks["binaries"]["summary"]

    rc2, out2, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc2 == 0
    checks2 = _by_name(json.loads(out2))
    assert checks2["binaries"]["status"] == "warn"
    assert checks2["containers"]["status"] == "warn"
    assert checks2["containers"]["details"]["stale_leases"] == 1
    assert checks2["containers"]["details"]["template_drifts"] >= 1
    assert f"--home {home} gc" in checks2["containers"]["hint"]
    assert (
        f"--home {home} templates sync --provider claude"
        in checks2["containers"]["hint"]
    )

    if os.geteuid() != 0:
        leases.chmod(0o500)
        try:
            rc_ro, out_ro, _ = _run_doctor_cli(
                [
                    "--home",
                    str(home),
                    "doctor",
                    "--json",
                    "--offline",
                    "--provider",
                    "claude",
                ],
                env=env,
            )
            assert rc_ro == 1
            assert _by_name(json.loads(out_ro))["containers"]["status"] == "fail"
        finally:
            leases.chmod(0o700)


def test_doctor_proxy_tcp_probe(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    try:
        with _stub_http(
            {"/v1/usage": (200, b'{"accounts":[]}'), "/v1/ca.pem": (404, b"")}
        ) as url:
            _, out_ok, _ = _run_doctor_cli(
                [
                    "--url",
                    url,
                    "--proxy-url",
                    f"http://127.0.0.1:{port}",
                    "--home",
                    str(home),
                    "doctor",
                    "--json",
                    "--provider",
                    "claude",
                ],
                env=env,
            )
            checks_ok = _by_name(json.loads(out_ok))
            assert checks_ok["proxy"]["status"] == "ok"
            assert checks_ok["proxy_ca"]["status"] == "warn"
    finally:
        srv.close()


def test_doctor_cli_usage_errors(tmp_path: Path) -> None:
    env = {"HOME": str(tmp_path), "CLIPROXYCLI_KEY": RUNNER_KEY}
    secret = "pasted-secret-key-do-not-echo"
    rc, _, err = _run_doctor_cli(["doctor", secret], env=env)
    assert rc == EXIT_USAGE
    assert json.loads(err)["error"] == "unknown_flag"
    assert secret not in err

    rc2, _, err2 = _run_doctor_cli(["doctor", "--provider", "nope"], env=env)
    assert rc2 == EXIT_USAGE
    assert json.loads(err2)["error"] == "invalid_provider"

    rc3, _, err3 = _run_doctor_cli(["--timeout-s", "0", "doctor"], env=env)
    assert rc3 == EXIT_USAGE
    assert json.loads(err3)["error"] == "invalid_timeout_s"

    rc4, _, err4 = _run_doctor_cli(
        ["--timeout-s", "0", "doctor"], env={"HOME": str(tmp_path)}
    )
    assert rc4 == EXIT_USAGE
    assert json.loads(err4)["error"] == "invalid_timeout_s"


def test_doctor_unreconciled_template_drift_hints_check_not_sync(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    croot = home / ".agent-containers"
    croot.mkdir()
    (croot / "_templates").write_text("not a directory\n", encoding="utf-8")
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc == 0
    containers = _by_name(json.loads(out))["containers"]
    assert containers["status"] == "warn"
    assert containers["details"]["template_drifts"] >= 1
    assert "templates check --provider claude" in containers["hint"]
    assert "templates sync" not in containers["hint"]


def test_doctor_recent_stale_lease_retained_by_gc_does_not_hint_gc(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    croot = home / ".agent-containers"
    cdir = croot / "term-claude-1"
    leases = croot / "_leases"
    cdir.mkdir(parents=True)
    leases.mkdir(parents=True)
    (leases / "recent.json").write_text(
        json.dumps(
            {"lease_id": "recent", "expires_at": 1.0, "container_dir": str(cdir)}
        ),
        encoding="utf-8",
    )
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc == 0
    containers = _by_name(json.loads(out))["containers"]
    assert containers["status"] == "ok"
    assert containers["details"]["stale_leases"] == 1
    assert "hint" not in containers


def test_doctor_mixed_syncable_and_unreconciled_drifts_hints_check(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    claude_dir = home / ".claude"
    claude_dir.mkdir(parents=True)
    (claude_dir / "CLAUDE.md").write_text("# syncable\n", encoding="utf-8")
    (claude_dir / "agents").mkdir()
    os.symlink(claude_dir / "CLAUDE.md", claude_dir / "agents" / "bad")
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc == 0
    containers = _by_name(json.loads(out))["containers"]
    assert containers["status"] == "warn"
    assert containers["details"]["template_drifts"] >= 2
    assert "templates check --provider claude" in containers["hint"]
    assert "templates sync" not in containers["hint"]


def test_doctor_summary_includes_disabled_account_count(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    usage = {
        "accounts": [
            {"id": "c1", "provider": "claude", "health": "healthy", "read_at": 1.0},
            {
                "id": "c2",
                "provider": "claude",
                "health": "healthy",
                "read_at": 1.0,
                "disabled": True,
            },
        ]
    }
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    with _stub_http({"/v1/usage": (200, json.dumps(usage).encode())}) as url:
        rc, out, _ = _run_doctor_cli(
            ["--url", url, "--home", str(home), "doctor", "--provider", "claude"],
            env=env,
        )
    assert rc == 0
    assert (
        "1 healthy, 0 rate-limited, 0 unknown, 0 unhealthy, 1 disabled across 2" in out
    )


def test_doctor_default_providers_without_agy_warns_instead_of_failing_bwrap(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    bin_dir = tmp_path / "bin"
    write_shim(bin_dir / "claude", "import sys; sys.exit(0)\n")
    env = {"HOME": str(home), "PATH": str(bin_dir), "CLIPROXYCLI_KEY": RUNNER_KEY}

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline"],
        env=env,
    )
    assert rc == 0
    binaries = _by_name(json.loads(out))["binaries"]
    assert binaries["status"] == "warn"
    assert "codex" in binaries["summary"]
    assert "agy" in binaries["summary"]

    write_shim(bin_dir / "agy", "import sys; sys.exit(0)\n")
    rc2, out2, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline"],
        env=env,
    )
    assert rc2 == 1
    binaries2 = _by_name(json.loads(out2))["binaries"]
    assert binaries2["status"] == "fail"
    assert "bwrap" in binaries2["summary"]


def test_doctor_reclaimable_ephemeral_container_reported_in_summary(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    croot = home / ".agent-containers"
    ephemeral = croot / "ephemeral-old-1"
    ephemeral.mkdir(parents=True)
    marker = ephemeral / ".ephemeral"
    marker.write_text("", encoding="utf-8")
    os.utime(marker, (1.0, 1.0))
    os.utime(ephemeral, (1.0, 1.0))
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}

    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc == 0
    containers = _by_name(json.loads(out))["containers"]
    assert containers["status"] == "warn"
    assert containers["details"]["stale_leases"] == 0
    assert containers["details"]["reclaimable"] == 1
    assert "1 reclaimable" in containers["summary"]
    assert "gc" in containers["hint"]


def test_doctor_scans_leases_once_and_counts_all_active_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    croot = home / ".agent-containers"
    cdir = croot / "term-claude-1"
    leases = croot / "_leases"
    cdir.mkdir(parents=True)
    leases.mkdir(parents=True)
    future = time.time() + 3600.0
    (leases / "a1.json").write_text(
        json.dumps(
            {
                "lease_id": "a1",
                "provider": "claude",
                "expires_at": future,
                "container_dir": str(cdir),
            }
        ),
        encoding="utf-8",
    )
    (leases / "a2.json").write_text(
        json.dumps(
            {
                "lease_id": "a2",
                "provider": "claude",
                "expires_at": future,
                "container_dir": str(cdir),
            }
        ),
        encoding="utf-8",
    )
    (leases / "a3.json").write_text(
        json.dumps({"lease_id": "a3", "provider": "claude", "expires_at": future}),
        encoding="utf-8",
    )
    (leases / "old.json").write_text(
        json.dumps({"lease_id": "old", "expires_at": 1.0}),
        encoding="utf-8",
    )

    real_scan = container_gc_mod.scan_leases
    calls = 0

    def counting_scan(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(container_gc_mod, "scan_leases", counting_scan)
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    rc, out, _ = _run_doctor_cli(
        ["--home", str(home), "doctor", "--json", "--offline", "--provider", "claude"],
        env=env,
    )
    assert rc == 0
    assert calls == 1
    containers = _by_name(json.loads(out))["containers"]
    assert containers["details"]["active_leases"] == 3
    assert containers["details"]["stale_leases"] == 1
    assert containers["details"]["reclaimable"] == 1


@pytest.mark.parametrize(
    "bad_fields",
    [
        {"pool_id": "not-a-uuid"},
        {"pool_id": None},
        {"pool_id": 12345},
        {"visibility_scope": "partial"},
        {"visibility_scope": None},
        {"visibility_scope": 1},
    ],
)
def test_doctor_rejects_malformed_pool_id_or_visibility_scope(
    tmp_path: Path, bad_fields: dict[str, Any]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    usage: dict[str, Any] = {
        "accounts": [
            {"id": "c1", "provider": "claude", "health": "healthy", "read_at": 1.0}
        ],
        **bad_fields,
    }
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    with _stub_http(
        {"/v1/usage": (200, json.dumps(usage).encode()), "/v1/ca.pem": (404, b"")}
    ) as url:
        rc, out, _ = _run_doctor_cli(
            [
                "--url",
                url,
                "--home",
                str(home),
                "doctor",
                "--json",
                "--provider",
                "claude",
            ],
            env=env,
        )
    assert rc == 1
    daemon = _by_name(json.loads(out))["daemon"]
    assert daemon["status"] == "fail"
    assert "malformed" in daemon["summary"]


def test_doctor_missing_containers_allows_wx_only_parent(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    parent = tmp_path / "wx-parent"
    parent.mkdir()
    target = parent / "containers"
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    if os.geteuid() != 0:
        parent.chmod(0o300)
        try:
            rc, out, _ = _run_doctor_cli(
                [
                    "--home",
                    str(home),
                    "--containers-dir",
                    str(target),
                    "doctor",
                    "--json",
                    "--offline",
                    "--provider",
                    "claude",
                ],
                env=env,
            )
            assert rc == 0
            containers = _by_name(json.loads(out))["containers"]
            assert containers["status"] == "ok"
            assert containers["details"]["exists"] is False
        finally:
            parent.chmod(0o700)


def test_doctor_proxy_resolution_delegates_without_reparsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "CLIPROXYCLI_KEY": RUNNER_KEY, "PATH": ""}
    real_resolve = doctor_mod.resolve_proxy_host_port
    calls: list[str] = []

    def tracking_resolve(cfg: Any, info: Any, provider: str = "") -> tuple[str, int]:
        calls.append(provider)
        return real_resolve(cfg, info, provider)

    monkeypatch.setattr(doctor_mod, "resolve_proxy_host_port", tracking_resolve)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    try:
        with _stub_http(
            {"/v1/usage": (200, b'{"accounts":[]}'), "/v1/ca.pem": (404, b"")}
        ) as url:
            _, out_http, _ = _run_doctor_cli(
                [
                    "--url",
                    url,
                    "--proxy-url",
                    f"http://127.0.0.1:{port}",
                    "--home",
                    str(home),
                    "doctor",
                    "--json",
                    "--provider",
                    "claude",
                    "--provider",
                    "codex",
                ],
                env=env,
            )
        assert _by_name(json.loads(out_http))["proxy"]["status"] == "ok"
        assert len(calls) == 1
    finally:
        srv.close()

    calls.clear()
    rc_bad_path, out_bad_path, _ = _run_doctor_cli(
        [
            "--proxy-url",
            "http://127.0.0.1:8080/prefix",
            "--home",
            str(home),
            "doctor",
            "--json",
            "--offline",
            "--provider",
            "claude",
        ],
        env=env,
    )
    assert rc_bad_path == 1
    assert (
        "invalid proxy URL" in _by_name(json.loads(out_bad_path))["config"]["summary"]
    )

    rc_bad_local, out_bad_local, _ = _run_doctor_cli(
        [
            "--proxy-url",
            "local:65535",
            "--home",
            str(home),
            "doctor",
            "--json",
            "--offline",
            "--provider",
            "claude",
        ],
        env=env,
    )
    assert rc_bad_local == 1
    assert (
        "invalid proxy URL" in _by_name(json.loads(out_bad_local))["config"]["summary"]
    )

    calls.clear()
    srv2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv2.bind(("127.0.0.1", 0))
    srv2.listen(4)
    base_port = srv2.getsockname()[1]
    assert forwarder_port(base_port, "claude") == base_port
    try:
        with _stub_http(
            {"/v1/usage": (200, b'{"accounts":[]}'), "/v1/ca.pem": (404, b"")}
        ) as url:
            _, out_local, _ = _run_doctor_cli(
                [
                    "--url",
                    url,
                    "--proxy-url",
                    f"local:{base_port}",
                    "--home",
                    str(home),
                    "doctor",
                    "--json",
                    "--provider",
                    "claude",
                ],
                env=env,
            )
        assert _by_name(json.loads(out_local))["proxy"]["status"] == "ok"
        assert calls == ["claude"]
    finally:
        srv2.close()
