"""Edge-case regression tests for `_templates` reconciliation safety."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cliproxycli.hook.container_links import TEMPLATES_DIR
from cliproxycli.hook.template_sync import check_templates, sync_templates


def test_ancestor_root_and_alias_parent_symlinks_rejected(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    croot.mkdir(parents=True)
    (home / ".claude" / "skills").mkdir(parents=True)
    (home / ".claude" / "sub").mkdir(parents=True)
    (home / ".claude" / ".credentials.json").write_text("sec", encoding="utf-8")
    os.symlink("/", home / ".claude" / "skills" / "fs-root")
    os.symlink(home, home / ".claude" / "skills" / "home-ancestor")
    os.symlink(croot, home / ".claude" / "skills" / "croot-ancestor")

    # Alias into .claude/sub with relative hop to credentials.
    (home / ".agents").mkdir(parents=True)
    (home / ".agents" / ".credentials.json").write_text("decoy", encoding="utf-8")
    os.symlink(home / ".claude" / "sub", home / ".agents" / "alias")
    os.symlink("../.credentials.json", home / ".claude" / "sub" / "link")
    os.symlink(
        home / ".agents" / "alias" / "link",
        home / ".claude" / "skills" / "decoy-attack",
    )

    # External hop that re-enters .claude/sub via alias parent to reach safe dir.
    safe_dir = tmp_path / "safe-skill"
    safe_dir.mkdir()
    os.symlink(safe_dir, home / ".claude" / "sub" / "escape")
    os.symlink(home / ".agents" / "alias" / "escape", home / ".agents" / "hop")
    os.symlink(home / ".agents" / "hop", home / ".claude" / "skills" / "alias-bounce")

    # Direct symlink through alias skips the forbidden alias to safe_dir.
    os.symlink(
        home / ".agents" / "alias" / "escape",
        home / ".claude" / "skills" / "alias-skip",
    )

    chk = check_templates(str(home), str(croot), providers=["claude"])
    assert not chk["ok"]
    kinds = {d["path"]: d["kind"] for d in chk["drifts"]}
    assert kinds["claude/skills/fs-root"] == "forbidden_source_symlink"
    assert kinds["claude/skills/home-ancestor"] == "forbidden_source_symlink"
    assert kinds["claude/skills/croot-ancestor"] == "forbidden_source_symlink"
    assert kinds["claude/skills/decoy-attack"] == "forbidden_source_symlink"
    assert kinds["claude/skills/alias-bounce"] == "forbidden_source_symlink"
    assert kinds["claude/skills/alias-skip"] == "missing"

    res = sync_templates(str(home), str(croot), providers=["claude"])
    assert not res["ok"]
    assert res["linked"] == ["claude/skills/alias-skip"]
    assert os.readlink(
        croot / TEMPLATES_DIR / "claude" / "skills" / "alias-skip"
    ) == str(safe_dir)


def test_cross_provider_chain_and_claude_synced_not_ignored(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    (home / ".agents").mkdir(parents=True)
    agents_md = home / ".agents" / "AGENTS.md"
    agents_md.write_text("# rules\n", encoding="utf-8")

    (home / ".claude").mkdir(parents=True)
    os.symlink("../.agents/AGENTS.md", home / ".claude" / "CLAUDE.md")
    (home / ".claude" / "settings.json").write_text("{}", encoding="utf-8")

    (home / ".gemini").mkdir(parents=True)
    os.symlink("../.claude/CLAUDE.md", home / ".gemini" / "AGENTS.md")
    os.symlink("../.claude/settings.json", home / ".gemini" / "GEMINI.md")

    # Stale frozen `_templates/claude/skills/synced` must be planned and removed.
    (croot / TEMPLATES_DIR / "claude" / "skills" / "synced" / "old").mkdir(parents=True)

    res = sync_templates(str(home), str(croot), providers=["claude", "agy"])
    assert not res["ok"]
    assert "gemini/AGENTS.md" in res["linked"]
    assert os.readlink(croot / TEMPLATES_DIR / "gemini" / "AGENTS.md") == str(agents_md)
    assert any(
        d["path"] == "gemini/GEMINI.md" and d["kind"] == "forbidden_source_symlink"
        for d in res["unreconciled"]
    )
    assert "claude/skills/synced" in res["removed"]
    assert not (croot / TEMPLATES_DIR / "claude" / "skills" / "synced").exists()


def test_symlinked_home_relative_and_codex_system_links(tmp_path: Path) -> None:
    real_home = tmp_path / "real-home"
    sym_home = tmp_path / "sym-home"
    real_home.mkdir()
    os.symlink(real_home, sym_home)
    croot = sym_home / ".agent-containers"

    store = tmp_path / "store"
    (store / "real-skills" / "demo").mkdir(parents=True)
    (store / "real-skills" / "demo" / "SKILL.md").write_text("ok", encoding="utf-8")
    (store / "links").mkdir(parents=True)
    os.symlink("../real-skills/demo", store / "links" / "demo")
    (real_home / ".agents").mkdir()
    os.symlink(store / "links", real_home / ".agents" / "skills")
    (real_home / ".claude" / "skills").mkdir(parents=True)
    os.symlink("../../.agents/skills/demo", real_home / ".claude" / "skills" / "demo")

    sys_dir = real_home / ".codex" / "skills" / ".system" / "builtin-one"
    sys_dir.mkdir(parents=True)
    os.symlink(sys_dir, real_home / ".codex" / "skills" / "builtin-one")

    res = sync_templates(str(sym_home), str(croot), providers=["claude", "codex"])
    assert res["ok"]
    assert "claude/skills/demo" in res["linked"]
    assert check_templates(str(sym_home), str(croot), providers=["claude", "codex"])[
        "ok"
    ]


def test_non_dir_templates_root_is_refused(tmp_path: Path) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    croot.mkdir(parents=True)
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "CLAUDE.md").write_text("hi\n", encoding="utf-8")
    external = tmp_path / "external"
    external.mkdir()
    os.symlink(external, croot / TEMPLATES_DIR)

    result = sync_templates(str(home), str(croot), providers=["claude"])
    assert not result["ok"]
    assert list(external.iterdir()) == []


def test_failed_directory_replacement_keeps_old_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    (home / ".claude").mkdir(parents=True)
    store = tmp_path / "store"
    store.mkdir()
    os.symlink(store, home / ".claude" / "skills")
    old = croot / TEMPLATES_DIR / "claude" / "skills"
    old.mkdir(parents=True)
    (old / "note.md").write_text("old", encoding="utf-8")

    def fail(_src: str, _dst: str) -> None:
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="replace failed"):
            sync_templates(str(home), str(croot), providers=["claude"])
    assert (old / "note.md").read_text(encoding="utf-8") == "old"
    assert [p.name for p in (croot / TEMPLATES_DIR).iterdir()] == ["claude"]

    assert sync_templates(str(home), str(croot), providers=["claude"])["ok"]
    assert old.samefile(store)
    assert [p.name for p in (croot / TEMPLATES_DIR).iterdir()] == ["claude"]


def test_non_dir_parents_and_unreadable_or_unsearchable_sources(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    tpl = croot / TEMPLATES_DIR

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".gemini" / "config" / "hooks.json").write_text("{}", encoding="utf-8")
    (home / ".gemini" / "GEMINI.md").write_text("gem\n", encoding="utf-8")
    (tpl / "gemini").mkdir(parents=True)
    os.symlink(outside, tpl / "gemini" / "config")

    res = sync_templates(str(home), str(croot), providers=["agy"])
    assert not res["ok"]
    assert "gemini/GEMINI.md" in res["copied"]
    assert not (outside / "hooks.json").exists()
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert any(
        d["path"] == "gemini/config" and d["kind"] == "type_mismatch"
        for d in res["unreconciled"]
    )

    # Unreadable (`0o000`) and non-searchable (`0o400`) source dirs must not delete.
    (home / ".claude" / "hooks").mkdir(parents=True)
    (home / ".claude" / "hooks" / "h.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (home / ".claude" / "CLAUDE.md").write_text("cl\n", encoding="utf-8")
    assert sync_templates(str(home), str(croot), providers=["claude"])["ok"]

    if os.geteuid() != 0:
        for mode, target, want_path in (
            (0o000, home / ".claude" / "hooks", "claude/hooks"),
            (0o400, home / ".claude" / "hooks", "claude/hooks/h.sh"),
            (0o000, home / ".claude", "claude/CLAUDE.md"),
        ):
            os.chmod(target, mode)
            try:
                res_unr = sync_templates(str(home), str(croot), providers=["claude"])
                assert not res_unr["ok"]
                assert (tpl / "claude" / "hooks" / "h.sh").is_file()
                assert (tpl / "claude" / "CLAUDE.md").is_file()
                assert any(
                    d["path"] == want_path and d["kind"] == "unreadable_source"
                    for d in res_unr["unreconciled"]
                )
            finally:
                os.chmod(target, 0o700)

    # Copy leaves zero stray dotfiles inside `_templates/<provider>/`.
    assert not any(
        name.startswith(".") for name in os.listdir(tpl / "claude" / "hooks")
    )


def test_missing_broken_or_nondir_dotdir_and_parents_preserve_templates(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    tpl = croot / TEMPLATES_DIR
    (tpl / "gemini" / "config" / "skills" / "keep-skill").mkdir(parents=True)
    (tpl / "gemini" / "GEMINI.md").write_text("keep\n", encoding="utf-8")

    # Missing `~/.gemini` must preserve existing `_templates/gemini` as unreconciled.
    res_miss = sync_templates(str(home), str(croot), providers=["agy"])
    assert not res_miss["ok"]
    assert not res_miss["removed"]
    assert (tpl / "gemini" / "GEMINI.md").is_file()
    assert (tpl / "gemini" / "config" / "skills" / "keep-skill").is_dir()
    assert res_miss["unreconciled"][0]["kind"] == "missing_source_dotdir"

    # Non-dir file or broken symlink at `~/.gemini` must preserve templates.
    home.mkdir(parents=True, exist_ok=True)
    (home / ".gemini").write_text("not a dir", encoding="utf-8")
    res_file = sync_templates(str(home), str(croot), providers=["agy"])
    assert not res_file["ok"] and not res_file["removed"]
    assert res_file["unreconciled"][0]["kind"] == "type_mismatch"
    (home / ".gemini").unlink()

    os.symlink(tmp_path / "missing-target", home / ".gemini")
    res_brk = sync_templates(str(home), str(croot), providers=["agy"])
    assert not res_brk["ok"] and not res_brk["removed"]
    assert res_brk["unreconciled"][0]["kind"] == "broken_source_symlink"
    (home / ".gemini").unlink()

    # Broken symlink or file at `~/.gemini/config` preserves template children.
    (home / ".gemini").mkdir()
    (home / ".gemini" / "GEMINI.md").write_text("keep\n", encoding="utf-8")
    os.symlink(tmp_path / "missing-cfg", home / ".gemini" / "config")
    res_cfg = sync_templates(str(home), str(croot), providers=["agy"])
    assert not res_cfg["ok"] and not res_cfg["removed"]
    assert (tpl / "gemini" / "config" / "skills" / "keep-skill").is_dir()
    assert any(
        d["path"] == "gemini/config" and d["kind"] == "broken_source_symlink"
        for d in res_cfg["unreconciled"]
    )


def test_symlinked_managed_dir_allows_dotfiles_and_rejects_nested_leaks(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / ".credentials.json").write_text("sec", encoding="utf-8")

    ext_git = tmp_path / "ext-git"
    (ext_git / ".git").mkdir(parents=True)
    (ext_git / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (ext_git / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    (ext_git / ".DS_Store").write_text("", encoding="utf-8")
    (ext_git / "demo").mkdir()
    (ext_git / "demo" / "SKILL.md").write_text("ok\n", encoding="utf-8")
    os.symlink(ext_git, home / ".claude" / "skills")

    chk = check_templates(str(home), str(croot), providers=["claude"])
    assert not chk["ok"]
    assert chk["drifts"][0]["kind"] == "missing"

    res = sync_templates(str(home), str(croot), providers=["claude"])
    assert res["ok"] and res["linked"] == ["claude/skills"]
    assert os.readlink(croot / TEMPLATES_DIR / "claude" / "skills") == str(ext_git)
    assert check_templates(str(home), str(croot), providers=["claude"])["ok"]

    ext_hid_leak = tmp_path / "ext-hid-leak"
    (ext_hid_leak / ".git").mkdir(parents=True)
    os.symlink(home / ".claude" / ".credentials.json", ext_hid_leak / ".git" / "leak")
    (home / ".claude" / "skills").unlink()
    os.symlink(ext_hid_leak, home / ".claude" / "skills")
    res_leak = sync_templates(str(home), str(croot), providers=["claude"])
    assert not res_leak["ok"]
    assert any(
        d["path"] == "claude/skills" and d["kind"] == "forbidden_source_symlink"
        for d in res_leak["unreconciled"]
    )
    assert os.readlink(croot / TEMPLATES_DIR / "claude" / "skills") == str(ext_git)


def test_symlinked_dir_nested_hazards_and_posix_dotdot_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    croot = home / ".agent-containers"
    (home / ".claude" / "sub").mkdir(parents=True)
    (home / ".claude" / ".credentials.json").write_text("sec", encoding="utf-8")

    # POSIX left-to-right `<symlink>/..` catches alias bounce and handles valid sibling.
    (home / ".claude" / "skills").mkdir()
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / ".credentials.json").write_text("decoy", encoding="utf-8")
    os.symlink(home / ".claude" / "sub", ext / "alias")
    os.symlink("alias/../.credentials.json", ext / "dotdot-attack")
    os.symlink(ext / "dotdot-attack", home / ".claude" / "skills" / "dotdot-attack")

    real_parent = tmp_path / "real-parent"
    (real_parent / "child").mkdir(parents=True)
    (real_parent / "sibling").mkdir()
    (real_parent / "sibling" / "SKILL.md").write_text("ok", encoding="utf-8")
    os.symlink(real_parent / "child", ext / "dir-link")
    os.symlink(ext / "dir-link" / ".." / "sibling", home / ".claude" / "skills" / "sib")

    res_pos = sync_templates(str(home), str(croot), providers=["claude"])
    assert not res_pos["ok"]
    assert "claude/skills/sib" in res_pos["linked"]
    assert any(
        d["path"] == "claude/skills/dotdot-attack"
        and d["kind"] == "forbidden_source_symlink"
        for d in res_pos["unreconciled"]
    )

    # Unreadable `_templates` dir reports `unreadable_template` instead of silent ok.
    tpl_skills = croot / TEMPLATES_DIR / "claude" / "skills"
    real_listdir = os.listdir

    def _fail_tpl(path: str) -> list[str]:
        if os.path.normpath(path) == os.path.normpath(str(tpl_skills)):
            raise PermissionError("blocked")
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", _fail_tpl)
    chk_unr = check_templates(str(home), str(croot), providers=["claude"])
    assert not chk_unr["ok"]
    assert any(
        d["path"] == "claude/skills" and d["kind"] == "unreadable_template"
        for d in chk_unr["drifts"]
    )
