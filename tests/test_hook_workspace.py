"""Exercise the hook through launch specs and provider-visible files."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from _hook_helpers import HookDaemonSpec, hook_cfg, live_hook_daemon
from test_daemon_server import _FakeClock

from cliproxycli.hook import (
    HookConfig,
    WatchRunner,
    check_templates,
    prepare,
    release,
    run_exec,
    run_gc,
    sync_templates,
)

LEASE_SECONDS = 120


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[tuple[HookConfig, _FakeClock]]:
    accounts = [
        {"id": provider, "provider": provider, "home": str(tmp_path / provider)}
        for provider in ("claude", "codex", "agy")
    ]
    with live_hook_daemon(
        tmp_path, accounts, HookDaemonSpec(lease_ttl_s=LEASE_SECONDS)
    ) as (
        clock,
        _,
        daemon,
    ):
        yield hook_cfg(tmp_path, daemon.base_url), clock


@pytest.mark.parametrize(
    ("provider", "dotdir", "rules", "auth"),
    [
        ("claude", ".claude", "CLAUDE.md", ".credentials.json"),
        ("codex", ".codex", "AGENTS.md", "auth.json"),
        ("agy", ".gemini", "GEMINI.md", "antigravity-cli/antigravity-oauth-token"),
    ],
)
def test_sandbox_uses_synced_rules_and_live_external_skills(
    workspace: tuple[HookConfig, _FakeClock],
    provider: str,
    dotdir: str,
    rules: str,
    auth: str,
) -> None:
    cfg, _ = workspace
    home = Path(cfg.host_home)
    source = home / dotdir
    skills = Path("config/skills" if provider == "agy" else "skills")
    shared = home / "shared" / "demo"
    shared.mkdir(parents=True)
    (shared / "SKILL.md").write_text("original")
    (source / skills).mkdir(parents=True)
    (source / skills / "demo").symlink_to(shared)
    (source / rules).write_text("published")
    (source / auth).parent.mkdir(exist_ok=True)
    (source / auth).write_text("host only")
    history = Path(auth).with_name("history.jsonl")
    (source / history).write_text("host history")
    (source / "state.db").write_bytes(b"private")

    roots = cfg.host_home, cfg.containers_root
    synced = sync_templates(*roots)
    assert synced["ok"]
    assert synced["copied"] == [f"{dotdir[1:]}/{rules}"]
    (source / rules).write_text("unpublished")
    assert not check_templates(*roots)["ok"]
    assert sync_templates(*roots, dry_run=True)["copied"] == synced["copied"]
    (source / rules).unlink()
    (source / rules).symlink_to(source / auth)
    refused = sync_templates(*roots)
    assert not refused["ok"]
    assert [item["path"] for item in refused["unreconciled"]] == synced["copied"]
    (source / skills / "demo").unlink()

    launch = prepare(
        cfg,
        {
            "v": 1,
            "session_id": "sandbox",
            "provider": provider,
            "mode": "sandbox",
            "target_home": "/home/runner",
        },
    )
    path = Path(launch["host_config_dir"])
    mounts = launch["mounts"]
    assert [m for m in mounts if m["rw"]] == [
        {"src": str(path), "dst": f"/home/runner/{dotdir}", "rw": True}
    ]
    skill = path / skills
    if not skill.is_symlink():
        skill = skill / "demo"
    for target in ((path / rules).readlink(), skill.readlink(), shared):
        assert {"src": str(target), "dst": str(target), "rw": False} in mounts
    assert all(not Path(m["src"]).resolve().is_relative_to(source) for m in mounts)
    assert (path / rules).read_text() == "published"
    (shared / "SKILL.md").write_text("updated")
    assert (path / skills / "demo/SKILL.md").read_text() == "updated"
    assert not (path / history).exists()
    assert not (path / "state.db").exists()
    assert (path / auth).read_text() != "host only"
    release(cfg, launch)
    assert (source / auth).read_text() == "host only"
    if provider == "agy":
        assert not (path / auth).exists()


def test_resume_keeps_local_changes_and_fork_copies_only_one_session(
    workspace: tuple[HookConfig, _FakeClock],
) -> None:
    cfg, _ = workspace
    source = Path(cfg.host_home) / ".codex"
    session = Path("sessions/2026/rollout-chosen.jsonl")
    (source / session).parent.mkdir(parents=True)
    (source / session).write_text("host")
    (source / "sessions/other.jsonl").write_text("unrelated")
    (source / "session_index.jsonl").write_text('{"id":"other"}\n{"id":"chosen"}\n')
    request = {"v": 1, "provider": "codex", "resume_id": "chosen"}
    first = prepare(cfg, {**request, "session_id": "first"})
    path = Path(first["host_config_dir"])
    assert (path / session).read_text() == "host"
    assert not (path / "sessions/other.jsonl").exists()
    assert json.loads((path / "session_index.jsonl").read_text()) == {"id": "chosen"}
    (path / session).write_text("local")
    (path / "sessions/another.jsonl").write_text("private")
    release(cfg, {**first, "native_session_id": "chosen"})

    resumed = prepare(cfg, {**request, "session_id": "resume", "ephemeral": True})
    assert Path(resumed["host_config_dir"]) == path
    assert (path / session).read_text() == "local"
    release(cfg, resumed)

    fork = prepare(
        cfg,
        {
            **request,
            "session_id": "fork",
            "fork_source_dir": str(path),
            "ephemeral": True,
        },
    )
    copy = Path(fork["host_config_dir"])
    assert copy != path
    assert (copy / session).read_text() == "local"
    assert not (copy / "sessions/another.jsonl").exists()
    (copy / session).write_text("fork only")
    assert release(cfg, fork)["cleaned"]
    assert not copy.exists()
    assert (path / session).read_text() == "local"
    assert (source / session).read_text() == "host"


def test_renewal_protects_temporary_workspace_until_new_expiry(
    workspace: tuple[HookConfig, _FakeClock],
) -> None:
    cfg, clock = workspace
    request = {"v": 1, "provider": "codex", "session_id": "job", "ephemeral": True}
    previous = prepare(cfg, request)
    launch = prepare(cfg, request)
    path = Path(launch["host_config_dir"])
    original_expiry = time.time() + LEASE_SECONDS
    assert not release(cfg, previous)["cleaned"]
    clock.t += LEASE_SECONDS / 2
    WatchRunner(cfg).handle_command({"cmd": "track", **launch})

    during = original_expiry + LEASE_SECONDS / 4
    after = original_expiry + 3 * LEASE_SECONDS / 4
    assert run_gc(cfg, now=during, max_age_s=0)["removed_containers"] == []
    assert path.is_dir()
    plan = run_gc(cfg, now=after, max_age_s=0, dry_run=True)
    assert plan["removed_containers"] == ["job"]
    assert path.is_dir()
    assert run_gc(cfg, now=after, max_age_s=0)["removed_containers"] == ["job"]
    assert not path.exists()


def test_watch_ndjson_public_lifecycle_and_run_exec_cleanup(
    workspace: tuple[HookConfig, _FakeClock], tmp_path: Path
) -> None:
    cfg, _ = workspace
    launch = prepare(cfg, {"v": 1, "session_id": "ndjson-watch", "provider": "claude"})
    commands = "\n".join(
        json.dumps(item)
        for item in (
            {"cmd": "track", **launch},
            {
                "cmd": "report",
                "lease_id": launch["lease_id"],
                "lease_epoch": launch["lease_epoch"],
                "error_kind": "needs_login",
            },
            {
                "cmd": "untrack",
                "lease_id": launch["lease_id"],
                "lease_epoch": launch["lease_epoch"],
            },
        )
    )
    out = io.StringIO()
    assert (
        WatchRunner(cfg, out_stream=out, renew_interval_s=0).run(
            io.StringIO(commands + "\n")
        )
        == 0
    )
    events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(events) == 1
    assert events[0]["event"] == "restart_required"
    assert events[0]["lease_id"] == launch["lease_id"]
    assert events[0]["reason"] == "needs_login"
    assert release(cfg, launch)["status"] == "stale_ignored"

    bin_dir = tmp_path / "exec-bin"
    bin_dir.mkdir()
    marker = tmp_path / "exec-ran.txt"
    shim = bin_dir / "codex"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib\n"
        f"pathlib.Path({str(marker)!r}).write_text(os.environ['CODEX_HOME'])\n",
        encoding="utf-8",
    )
    os.chmod(shim, 0o755)
    rc = run_exec(
        cfg,
        ["--cwd", str(tmp_path), "--", "codex"],
        {"HOME": cfg.host_home, "PATH": str(bin_dir)},
    )
    assert rc == 0
    codex_home = Path(marker.read_text())
    assert not codex_home.exists()
