"""Path resolution through the public template commands."""

import os
from pathlib import Path

import pytest

from cliproxycli.hook.container_links import (
    LinkOptions,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.template_sync import check_templates, sync_templates


def test_hidden_skill_links_are_classified_by_destination(tmp_path: Path) -> None:
    root = tmp_path / "containers"
    skills = tmp_path / ".codex/skills"
    hidden = skills / ".system"
    hidden.mkdir(parents=True)
    (skills.parent / "auth.json").touch()
    (tmp_path / "shared").mkdir()
    (hidden / "alias").symlink_to(tmp_path / "shared")
    (skills / "valid").symlink_to(".system/alias")
    (skills / "unsafe").symlink_to(".system/../../auth.json")
    (skills / "internal").symlink_to(".system/missing")
    keep = root / "_templates/codex/skills/unsafe"
    keep.parent.mkdir(parents=True)
    keep.touch()

    result = sync_templates(str(tmp_path), str(root))
    assert result["linked"] == ["codex/skills/valid"]
    assert (keep.parent / "valid").samefile(tmp_path / "shared")
    assert keep.is_file() and not result["removed"]
    assert [(d["path"], d["kind"]) for d in result["unreconciled"]] == [
        ("codex/skills/unsafe", "forbidden_source_symlink")
    ]


def test_shared_parent_cannot_redirect_an_installed_template(tmp_path: Path) -> None:
    root = tmp_path / "containers"
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    for name in ("first", "second", ".codex"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "demo").write_text(name)
    shared = tmp_path / "shared"
    shared.symlink_to("first")
    (skills / "demo").symlink_to("../../shared/demo")
    installed = root / "_templates/claude/skills/demo"
    assert sync_templates(str(tmp_path), str(root))["ok"]
    shared.unlink()
    shared.symlink_to(".codex")
    assert installed.read_text() == "first"
    assert not sync_templates(str(tmp_path), str(root))["ok"]
    assert installed.read_text() == "first"
    shared.unlink()
    shared.symlink_to("second")
    assert not check_templates(str(tmp_path), str(root))["ok"]
    assert sync_templates(str(tmp_path), str(root))["ok"]
    assert installed.read_text() == "second"


def test_nested_link_requires_a_directory_after_slash(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "item").touch()
    (shared / "bad").symlink_to("item/")
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/skills").symlink_to(shared)
    result = sync_templates(str(tmp_path), str(tmp_path / "containers"))
    assert not result["ok"] and not result["linked"]


def test_absent_builtin_directory_removes_stale_skill(tmp_path: Path) -> None:
    skills = tmp_path / ".codex/skills"
    skills.mkdir(parents=True)
    (skills / "old").symlink_to(".system/removed")
    root = tmp_path / "containers"
    installed = root / "_templates/codex/skills/old"
    installed.parent.mkdir(parents=True)
    installed.touch()
    assert sync_templates(str(tmp_path), str(root))["ok"]
    assert not installed.exists()


def test_template_requires_directory_search_permission(tmp_path: Path) -> None:
    (tmp_path / ".claude/skills").mkdir(parents=True)
    root = tmp_path / "containers"
    installed = root / "_templates/claude/skills"
    installed.mkdir(parents=True)
    (installed / "stale").touch()
    installed.chmod(0o400)
    try:
        if os.access(installed, os.X_OK):
            pytest.skip("process can bypass permissions")
        result = check_templates(str(tmp_path), str(root))
        assert result["drifts"][0]["kind"] == "unreadable_template"
    finally:
        installed.chmod(0o700)


@pytest.mark.parametrize(("depth", "hops"), [(6, 1), (0, 17)])
def test_nested_links_cannot_expose_provider_files(
    tmp_path: Path, depth: int, hops: int
) -> None:
    root = tmp_path / "containers"
    source = tmp_path / ".claude"
    source.mkdir()
    target = source / ".credentials.json"
    target.touch()
    shared = tmp_path / "shared"
    nested = shared.joinpath(*(["sub"] * depth))
    nested.mkdir(parents=True)
    (source / "skills").symlink_to(shared)
    for index in range(hops - 1):
        link = tmp_path / f"link-{index}"
        link.symlink_to(target)
        target = link
    (nested / "leak").symlink_to(target)
    assert (nested / "leak").samefile(source / ".credentials.json")

    result = sync_templates(str(tmp_path), str(root))
    assert not result["linked"]
    assert result["unreconciled"][0]["kind"] == "forbidden_source_symlink"
    assert not (root / "_templates/claude/skills").is_symlink()


@pytest.mark.parametrize("source", [".gemini", ".gemini/config"])
@pytest.mark.parametrize("denied", [False, True])
def test_source_parent_link_errors(tmp_path: Path, source: str, denied: bool) -> None:
    root = tmp_path / "containers"
    link = tmp_path / source
    link.parent.mkdir(exist_ok=True)
    folder = tmp_path / "folder"
    folder.mkdir()
    target = folder / "file"
    target.touch()
    link.symlink_to(target)
    if denied:
        folder.chmod(0)
        if os.access(folder, os.X_OK):
            folder.chmod(0o700)
            pytest.skip("process can bypass permissions")
    try:
        result = check_templates(str(tmp_path), str(root), providers=["agy"])
        expected = "unreadable_source" if denied else "type_mismatch"
        assert result["drifts"][0]["kind"] == expected
    finally:
        folder.chmod(0o700)


@pytest.mark.parametrize("kind", ["file", "symlink", "unreadable"])
def test_template_root_checked_before_missing_source(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "containers"
    root.mkdir()
    templates = root / "_templates"
    if kind == "file":
        templates.touch()
    elif kind == "symlink":
        templates.symlink_to(tmp_path)
    else:
        templates.mkdir(mode=0)
        if os.access(templates, os.X_OK):
            templates.chmod(0o700)
            pytest.skip("process can bypass permissions")
    try:
        result = check_templates(str(tmp_path), str(root), providers=["claude"])
        expected = "unreadable_template" if kind == "unreadable" else "type_mismatch"
        assert result["drifts"][0]["kind"] == expected
    finally:
        if kind == "unreadable":
            templates.chmod(0o700)


@pytest.mark.parametrize("symlink", [False, True])
def test_managed_directory_reports_wrong_template_type(
    tmp_path: Path, symlink: bool
) -> None:
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    root = tmp_path / "containers"
    installed = root / "_templates/claude/skills"
    installed.parent.mkdir(parents=True)
    if symlink:
        installed.symlink_to(skills)
    else:
        installed.touch()

    (drift,) = check_templates(str(tmp_path), str(root))["drifts"]
    assert (drift["kind"], drift["src"]) == ("type_mismatch", str(skills))
    skills.rmdir()
    (drift,) = check_templates(str(tmp_path), str(root))["drifts"]
    assert (drift["kind"], drift["src"]) == ("extra", None)


@pytest.mark.parametrize("parent", ["missing", "file", ".system"])
def test_invalid_parent_does_not_remove_installed_skill(
    tmp_path: Path, parent: str
) -> None:
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    (skills / "file").touch()
    (skills / "demo").symlink_to(f"{parent}/../.system/builtin")
    root = tmp_path / "containers"
    installed = root / "_templates/claude/skills/demo"
    installed.parent.mkdir(parents=True)
    installed.touch()

    result = sync_templates(str(tmp_path), str(root))
    assert installed.exists() and not result["removed"]
    assert result["unreconciled"][0]["kind"] == "broken_source_symlink"


def test_source_link_and_parents_share_hop_limit(tmp_path: Path) -> None:
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    target = tmp_path / "shared"
    (target / "item").mkdir(parents=True)
    for index in range(16):
        alias = tmp_path / f"alias{index}"
        alias.symlink_to(target)
        target = alias
    (skills / "allowed").symlink_to(tmp_path / "alias14/item")
    (skills / "deep").symlink_to(tmp_path / "alias15/item")
    result = sync_templates(str(tmp_path), str(tmp_path / "containers"))
    assert result["linked"] == ["claude/skills/allowed"]
    assert result["unreconciled"][0]["kind"] == "broken_source_symlink"


def test_shared_parent_change_cannot_skip_directory_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    root = tmp_path / "containers"
    (tmp_path / "first/demo").mkdir(parents=True)
    (tmp_path / "first/demo/private").symlink_to(skills)
    (tmp_path / "second").mkdir()
    (tmp_path / "second/demo").touch()
    alias = tmp_path / "shared"
    alias.symlink_to("first")
    (skills / "demo").symlink_to(alias / "demo")
    readlink = os.readlink

    def switch_parent(path: str) -> str:
        target = readlink(path)
        if path == str(alias) and target == "first":
            alias.unlink()
            alias.symlink_to("second")
        return target

    monkeypatch.setattr(os, "readlink", switch_parent)
    result = sync_templates(str(tmp_path), str(root))
    assert readlink(alias) == "second"
    assert not result["linked"]
    assert result["unreconciled"][0]["kind"] == "forbidden_source_symlink"
    assert not (root / "_templates/claude/skills/demo").is_symlink()


def test_relative_template_link_preserves_verified_path(tmp_path: Path) -> None:
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    root = tmp_path / "containers"
    installed = root / "_templates/claude/skills/demo"
    installed.parent.mkdir(parents=True)
    target = tmp_path / "shared/demo"
    target.mkdir(parents=True)
    (skills / "demo").symlink_to(target)
    relative = "./" + os.path.relpath(target, installed.parent)
    installed.symlink_to(relative)

    assert check_templates(str(tmp_path), str(root))["ok"]
    assert not sync_templates(str(tmp_path), str(root))["linked"]
    assert os.readlink(installed) == relative

    (tmp_path / "alias").symlink_to(target.parent)
    installed.unlink()
    installed.symlink_to(os.path.relpath(tmp_path / "alias/demo", installed.parent))
    assert sync_templates(str(tmp_path), str(root))["linked"] == ["claude/skills/demo"]
    assert installed.readlink() == target


def test_link_in_external_config_installs_its_target(tmp_path: Path) -> None:
    config = tmp_path / "config"
    config.mkdir()
    (tmp_path / ".gemini").mkdir()
    (tmp_path / ".gemini/config").symlink_to(config)
    shared = tmp_path / "shared"
    shared.mkdir()
    (config / "skills").symlink_to(shared)

    root = tmp_path / "containers"
    assert sync_templates(str(tmp_path), str(root))["ok"]
    assert (root / "_templates/gemini/config/skills").readlink() == shared


def test_external_hidden_path_is_not_a_private_builtin(tmp_path: Path) -> None:
    config = tmp_path / "shared"
    (config / "skills").mkdir(parents=True)
    (tmp_path / ".gemini").mkdir()
    (tmp_path / ".gemini/config").symlink_to(config)
    (config / "skills/demo").symlink_to(".shared/demo")
    root = tmp_path / "containers"
    installed = root / "_templates/gemini/config/skills/demo"
    installed.parent.mkdir(parents=True)
    installed.write_text("keep")

    result = sync_templates(str(tmp_path), str(root))
    assert not result["removed"] and installed.read_text() == "keep"
    assert result["unreconciled"][0]["kind"] == "broken_source_symlink"


@pytest.mark.parametrize("installed", [False, True])
def test_directory_slash_preserves_external_link(
    tmp_path: Path, installed: bool
) -> None:
    root = tmp_path / "containers"
    dst = root / "_templates/claude/skills/demo"
    skills = tmp_path / ".claude/skills"
    skills.mkdir(parents=True)
    shared = tmp_path / "shared"
    (shared / "first").mkdir(parents=True)
    (shared / "second").mkdir()
    current = shared / "current"
    current.symlink_to("first")
    (skills / "demo").symlink_to(str(current) + "/")
    expected = str(current)
    if installed:
        dst.parent.mkdir(parents=True)
        expected = os.path.relpath(current, dst.parent) + "/"
        dst.symlink_to(expected)

    result = sync_templates(str(tmp_path), str(root))
    assert result["ok"] and bool(result["linked"]) != installed
    assert os.readlink(dst) == expected
    current.unlink()
    current.symlink_to("second")
    assert dst.samefile(shared / "second")


def test_mount_dedup_handles_sibling_prefixes(tmp_path: Path) -> None:
    root = tmp_path / "containers"
    tpl = root / "_templates/claude/skills"
    tpl.mkdir(parents=True)
    ext = tmp_path / "ext"
    (ext / "sub").mkdir(parents=True)
    sibling = tmp_path / "ext-sibling"
    (sibling / "sub").mkdir(parents=True)
    (tpl / "a").symlink_to(ext)
    (tpl / "b").symlink_to(ext / "sub")
    (tpl / "c").symlink_to(sibling)
    (tpl / "d").symlink_to(sibling / "sub")

    mounts = link_templates_and_collect_mounts(
        str(root),
        "claude",
        str(root / "s1/claude"),
        str(tmp_path / "sb/.claude"),
        LinkOptions(mode="sandbox"),
    )
    assert [m["src"] for m in mounts] == [str(tpl), str(ext), str(sibling)]
