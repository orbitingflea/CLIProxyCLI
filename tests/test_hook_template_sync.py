"""Tests for `_templates` reconciliation, drift checks, and hook CLI."""

from __future__ import annotations

import errno
import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cliproxycli.hook.cli import main as cli_main
from cliproxycli.hook.container_links import (
    TEMPLATES_DIR,
    LinkOptions,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.template_sync import check_templates, sync_templates


def _seed_agents(home: Path) -> tuple[Path, Path]:
    agents_dir = home / ".agents"
    skill_real = home / "repo-skills" / "demo-skill"
    skill_real.mkdir(parents=True)
    (skill_real / "SKILL.md").write_text("v2 skill\n", encoding="utf-8")
    (agents_dir / "skills").mkdir(parents=True)
    os.symlink(skill_real, agents_dir / "skills" / "demo-skill")
    (agents_dir / "AGENTS.md").write_text("# canonical rules\n", encoding="utf-8")
    return agents_dir, skill_real


def _seed_dotdirs(home: Path) -> None:
    (home / ".claude" / "skills").mkdir(parents=True)
    os.symlink(
        "../../.agents/skills/demo-skill",
        home / ".claude" / "skills" / "demo-skill",
    )
    (home / ".claude" / "CLAUDE.md").write_text("v2 claude\n", encoding="utf-8")
    (home / ".claude" / "settings.json").write_text('{"v":2}\n', encoding="utf-8")
    (home / ".claude" / "hooks").mkdir()
    hook_sh = home / ".claude" / "hooks" / "check.sh"
    hook_sh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(hook_sh, 0o755)
    (home / ".claude" / ".credentials.json.bak").write_text(
        "secret-never-copy", encoding="utf-8"
    )

    sys_skill = home / ".codex" / "skills" / ".system" / "builtin-one"
    sys_skill.mkdir(parents=True)
    (sys_skill / "SKILL.md").write_text("sys", encoding="utf-8")
    os.symlink(sys_skill, home / ".codex" / "skills" / "builtin-one")
    os.symlink(
        home / ".codex" / "skills" / ".system" / "removed-sys-skill",
        home / ".codex" / "skills" / "removed-sys-skill",
    )
    os.symlink("../.agents/AGENTS.md", home / ".codex" / "AGENTS.md")
    (home / ".codex" / "config.toml").write_text('model = "m"\n', encoding="utf-8")
    (home / ".codex" / "auth.json.bak").write_text("secret", encoding="utf-8")

    (home / ".gemini" / "config" / "skills").mkdir(parents=True)
    os.symlink("../.agents/AGENTS.md", home / ".gemini" / "AGENTS.md")
    (home / ".gemini" / "GEMINI.md").write_text("v2 gemini\n", encoding="utf-8")
    os.symlink(
        "../../../.agents/skills/demo-skill",
        home / ".gemini" / "config" / "skills" / "demo-skill",
    )


def _seed_stale_templates(tpl: Path) -> None:
    (tpl / "claude" / "skills" / "demo-skill").mkdir(parents=True)
    (tpl / "claude" / "skills" / "demo-skill" / "SKILL.md").write_text(
        "v1 frozen\n", encoding="utf-8"
    )
    (tpl / "claude" / "skills" / "stale-old").mkdir()
    (tpl / "claude" / "plugins").mkdir(parents=True)
    (tpl / "claude" / "plugins" / "cache.json").write_text("{}", encoding="utf-8")
    (tpl / "claude" / "CLAUDE.md").write_text("v1 stale\n", encoding="utf-8")
    (tpl / "codex" / "skills" / "builtin-one").mkdir(parents=True)
    (tpl / "gemini" / "config" / "skills" / "demo-skill").mkdir(parents=True)
    (tpl / "gemini" / "config" / "skills" / "demo-skill" / "SKILL.md").write_text(
        "v1 frozen\n", encoding="utf-8"
    )


def _assert_container_links_live(
    home: Path, croot: Path, agents_dir: Path, skill_real: Path
) -> None:
    for prov, sub, dot in (
        ("claude", "claude", ".claude"),
        ("agy", "gemini", ".gemini"),
    ):
        hdir = croot / f"sess-{prov}" / sub
        mdst = home / dot
        ro = link_templates_and_collect_mounts(
            str(croot),
            prov,
            str(hdir),
            str(mdst),
            LinkOptions(mode="sandbox", host_home=str(home)),
        )
        ro_srcs = {m["src"] for m in ro}
        assert str(agents_dir / "skills" / "demo-skill") in ro_srcs
        assert str(skill_real) in ro_srcs
        assert all(not s.startswith(str(mdst)) for s in ro_srcs)
    (skill_real / "SKILL.md").write_text("v3 live\n", encoding="utf-8")
    cl_skill = croot / "sess-claude" / "claude" / "skills" / "demo-skill" / "SKILL.md"
    ag_skill = (
        croot / "sess-agy" / "gemini" / "config" / "skills" / "demo-skill" / "SKILL.md"
    )
    assert cl_skill.read_text(encoding="utf-8") == "v3 live\n"
    assert ag_skill.read_text(encoding="utf-8") == "v3 live\n"


def _assert_synced_templates(
    home: Path, croot: Path, agents_dir: Path, res: dict[str, Any]
) -> None:
    tpl = croot / TEMPLATES_DIR
    assert res["ok"] and not res["unreconciled"]
    assert "claude/skills/demo-skill" in res["linked"]
    assert "gemini/config/skills/demo-skill" in res["linked"]
    assert "claude/CLAUDE.md" in res["copied"]
    assert "gemini/GEMINI.md" in res["copied"]
    assert "claude/skills/stale-old" in res["removed"]
    assert "codex/skills/builtin-one" in res["removed"]

    want_hop = str(agents_dir / "skills" / "demo-skill")
    cl_link = tpl / "claude" / "skills" / "demo-skill"
    ag_link = tpl / "gemini" / "config" / "skills" / "demo-skill"
    assert cl_link.is_symlink() and os.readlink(cl_link) == want_hop
    assert ag_link.is_symlink() and os.readlink(ag_link) == want_hop
    hook_dst = tpl / "claude" / "hooks" / "check.sh"
    assert stat.S_IMODE(os.stat(hook_dst).st_mode) == 0o700
    assert (tpl / "claude" / "plugins" / "cache.json").is_file()
    assert not (tpl / "claude" / ".credentials.json.bak").exists()
    assert not (tpl / "codex" / "auth.json.bak").exists()
    assert check_templates(str(home), str(croot))["drifts"] == []


def test_sync_replaces_frozen_dirs_and_propagates_to_containers(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    tpl = croot / TEMPLATES_DIR
    agents_dir, skill_real = _seed_agents(home)
    _seed_dotdirs(home)
    _seed_stale_templates(tpl)

    before = check_templates(str(home), str(croot))
    assert not before["ok"]
    kinds = {d["path"]: d["kind"] for d in before["drifts"]}
    assert kinds["claude/skills/demo-skill"] == "real_dir_in_templates"
    assert kinds["gemini/config/skills/demo-skill"] == "real_dir_in_templates"
    assert kinds["claude/CLAUDE.md"] == "content_mismatch"
    assert kinds["gemini/GEMINI.md"] == "missing"
    assert kinds["claude/skills/stale-old"] == "real_dir_in_templates"
    assert kinds["codex/skills/builtin-one"] == "real_dir_in_templates"

    dry = sync_templates(str(home), str(croot), dry_run=True)
    assert dry["ok"] and dry["dry_run"]
    assert "claude/skills/demo-skill" in dry["linked"]
    assert not (tpl / "claude" / "skills" / "demo-skill").is_symlink()
    assert not (croot / "_templates.lock").exists()

    res = sync_templates(str(home), str(croot))
    _assert_synced_templates(home, croot, agents_dir, res)

    st_before = os.stat(tpl / "claude" / "CLAUDE.md")
    res2 = sync_templates(str(home), str(croot))
    assert res2["ok"] and not (res2["linked"] or res2["copied"] or res2["removed"])
    st_after = os.stat(tpl / "claude" / "CLAUDE.md")
    assert (st_after.st_ino, st_after.st_mtime_ns) == (
        st_before.st_ino,
        st_before.st_mtime_ns,
    )
    _assert_container_links_live(home, croot, agents_dir, skill_real)


def _seed_safety_hazards(
    tmp_path: Path, home: Path, croot: Path, agents_dir: Path
) -> Path:
    real_skill = home / ".gemini" / "config" / "skills" / "demo-skill"
    real_skill.mkdir(parents=True)
    (real_skill / "SKILL.md").write_text("local copy\n", encoding="utf-8")
    (home / ".gemini" / "GEMINI.md").write_text("fresh\n", encoding="utf-8")
    tpl_frozen = croot / TEMPLATES_DIR / "gemini" / "config" / "skills" / "demo-skill"
    tpl_frozen.mkdir(parents=True)
    (tpl_frozen / "SKILL.md").write_text("old frozen\n", encoding="utf-8")

    skills = home / ".claude" / "skills"
    skills.mkdir(parents=True)
    priv = home / ".claude" / "other" / "priv"
    priv.mkdir(parents=True)
    os.symlink(priv, skills / "internal")
    ext_bounce = tmp_path / "ext-bounce"
    os.symlink(priv, ext_bounce)
    os.symlink(ext_bounce, skills / "bounce")
    self_tgt = croot / TEMPLATES_DIR / "claude" / "self-target"
    self_tgt.mkdir(parents=True)
    os.symlink(self_tgt, skills / "self-tpl")
    os.symlink(tmp_path / "does-not-exist", skills / "dangling")
    os.symlink(skills / "loop-b", skills / "loop-a")
    os.symlink(skills / "loop-a", skills / "loop-b")
    os.symlink(agents_dir / "skills" / "demo-skill", skills / "demo-skill")
    return tpl_frozen


def test_real_dir_in_source_and_symlink_safety_guards(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    agents_dir, _ = _seed_agents(home)
    tpl_frozen = _seed_safety_hazards(tmp_path, home, croot, agents_dir)

    chk = check_templates(str(home), str(croot))
    assert not chk["ok"]
    by_path = {d["path"]: d for d in chk["drifts"]}
    ag_path = "gemini/config/skills/demo-skill"
    assert by_path[ag_path]["kind"] == "real_dir_in_source"
    assert "frozen copy" in by_path[ag_path]["detail"]
    assert by_path["claude/skills/internal"]["kind"] == "forbidden_source_symlink"
    assert by_path["claude/skills/bounce"]["kind"] == "forbidden_source_symlink"
    assert by_path["claude/skills/self-tpl"]["kind"] == "forbidden_source_symlink"
    assert by_path["claude/skills/dangling"]["kind"] == "broken_source_symlink"
    assert by_path["claude/skills/loop-a"]["kind"] == "broken_source_symlink"

    res = sync_templates(str(home), str(croot))
    assert not res["ok"]
    assert "gemini/GEMINI.md" in res["copied"]
    assert "claude/skills/demo-skill" in res["linked"]
    assert (tpl_frozen / "SKILL.md").read_text(encoding="utf-8") == "old frozen\n"
    unrec_paths = {d["path"] for d in res["unreconciled"]}
    assert ag_path in unrec_paths
    assert "claude/skills/internal" in unrec_paths
    assert "claude/skills/bounce" in unrec_paths
    assert "claude/skills/dangling" in unrec_paths


def test_dir_symlink_transitions_and_exec_bit(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    agents_dir, _ = _seed_agents(home)
    assert check_templates(str(home), str(croot))["ok"]

    (home / ".claude" / "hooks").mkdir(parents=True)
    os.symlink("../.agents/skills", home / ".claude" / "skills")
    script = home / ".claude" / "hooks" / "run.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(script, 0o644)

    res = sync_templates(str(home), str(croot))
    assert res["ok"]
    tpl_skills = croot / TEMPLATES_DIR / "claude" / "skills"
    assert tpl_skills.is_symlink()
    assert os.readlink(tpl_skills) == str(agents_dir / "skills")
    tpl_hook = croot / TEMPLATES_DIR / "claude" / "hooks" / "run.sh"
    assert stat.S_IMODE(os.stat(tpl_hook).st_mode) == 0o600

    os.chmod(script, 0o755)
    chk_exec = check_templates(str(home), str(croot), providers=["claude"])
    assert not chk_exec["ok"]
    assert chk_exec["drifts"][0]["kind"] == "content_mismatch"
    assert sync_templates(str(home), str(croot), providers=["claude"])["ok"]
    assert stat.S_IMODE(os.stat(tpl_hook).st_mode) == 0o700

    os.unlink(home / ".claude" / "skills")
    (home / ".claude" / "skills").mkdir()
    os.symlink(
        "../../.agents/skills/demo-skill",
        home / ".claude" / "skills" / "demo-skill",
    )
    res_back = sync_templates(str(home), str(croot), providers=["claude"])
    assert res_back["ok"]
    assert tpl_skills.is_dir() and not tpl_skills.is_symlink()
    assert (tpl_skills / "demo-skill").is_symlink()
    assert check_templates(str(home), str(croot), providers=["claude"])["ok"]


def test_cli_templates_subcommands_and_exit_codes(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "CLAUDE.md").write_text("hello\n", encoding="utf-8")
    (home / ".gemini").mkdir(parents=True)
    (home / ".gemini" / "GEMINI.md").write_text("hi\n", encoding="utf-8")

    def _run(argv: list[str]) -> tuple[int, dict[str, Any], str]:
        out, err = io.StringIO(), io.StringIO()
        rc = cli_main(
            ["--home", str(home), "--containers-dir", str(croot), *argv],
            in_stream=io.StringIO(""),
            out_stream=out,
            err_stream=err,
            env={},
        )
        payload = json.loads(out.getvalue()) if out.getvalue().strip() else {}
        return rc, payload, err.getvalue()

    help_out = io.StringIO()
    assert cli_main(["--help"], out_stream=help_out, err_stream=io.StringIO()) == 0
    assert "templates" in help_out.getvalue()

    rc, doc, _ = _run(["templates", "check"])
    assert rc == 1 and doc["ok"] is False

    rc, doc, _ = _run(["templates", "sync", "--dry-run", "--provider", "claude"])
    assert rc == 0 and doc["ok"] is True and doc["dry_run"] is True
    assert not (croot / TEMPLATES_DIR / "claude" / "CLAUDE.md").exists()

    rc, doc, _ = _run(["templates", "sync", "--provider", "claude"])
    assert rc == 0 and doc["ok"] is True
    assert doc["copied"] == ["claude/CLAUDE.md"]
    assert not (croot / TEMPLATES_DIR / "gemini" / "GEMINI.md").exists()

    cli_path = (
        Path(__file__).resolve().parents[1] / "src" / "cliproxycli" / "hook" / "cli.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            str(cli_path),
            "--home",
            str(home),
            "--containers-dir",
            str(croot),
            "templates",
            "sync",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True

    rc, doc, _ = _run(["templates", "check"])
    assert rc == 0 and doc["ok"] is True and doc["drifts"] == []

    for bad_argv, want_err in (
        (["templates"], "invalid_templates_action"),
        (["templates", "--key=secret"], "invalid_templates_action"),
        (["templates", "bogus"], "invalid_templates_action"),
        (["templates", "check", "--dry-run"], "unknown_flag"),
        (["templates", "sync", "--provider"], "missing_flag_value"),
        (["templates", "sync", "--provider", "secret-val"], "invalid_provider"),
        (["templates", "sync", "--nope=secret"], "unknown_flag"),
    ):
        rc, _, err = _run(bad_argv)
        payload = json.loads(err)
        assert rc == 2 and payload["v"] == 1 and payload["error"] == want_err
        assert "secret" not in err


def test_sync_templates_refuses_symlinked_lock_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude/CLAUDE.md").write_text("rules\n", encoding="utf-8")
    croot = tmp_path / "containers"
    croot.mkdir()
    lock = croot / "_templates.lock"

    missing_target = tmp_path / "should-not-exist"
    lock.symlink_to(missing_target)
    with pytest.raises(OSError) as missing_exc:
        sync_templates(str(home), str(croot))
    assert missing_exc.value.errno == errno.ELOOP
    assert not missing_target.exists()

    existing_target = tmp_path / "keep-me"
    existing_target.write_text("untouched", encoding="utf-8")
    lock.unlink()
    lock.symlink_to(existing_target)
    with pytest.raises(OSError) as existing_exc:
        sync_templates(str(home), str(croot))
    assert existing_exc.value.errno == errno.ELOOP
    assert existing_target.read_text(encoding="utf-8") == "untouched"
