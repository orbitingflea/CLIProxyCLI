import errno
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cliproxycli.hook import claude_locks, container_links
from cliproxycli.hook.claude_locks import claude_lock_dirs
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import (
    LinkOptions,
    clear_staged_creds,
    link_templates_and_collect_mounts,
    sync_codex_config,
)
from cliproxycli.hook.lease_store import save_lease_record
from cliproxycli.hook.link_check import PrivatePaths, trace_safe_target
from cliproxycli.hook.template_sync import check_templates, sync_templates


@pytest.mark.parametrize("part", ["session", "session/claude"])
def test_session_directories_cannot_redirect_setup(tmp_path: Path, part: str) -> None:
    root = tmp_path / "containers"
    slot = root / part
    slot.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    slot.symlink_to(outside)
    with pytest.raises(OSError):
        link_templates_and_collect_mounts(
            str(root), "claude", str(root / "session/claude"), str(tmp_path / ".claude")
        )
    assert not list(outside.iterdir())


@pytest.mark.parametrize("suffix", ["/", "/.", "/../other"])
def test_file_cannot_be_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "containers"
    tpl = root / "_templates/claude"
    tpl.mkdir(parents=True)
    cfg = root / "session/claude"
    for name in ("file", "other"):
        (tmp_path / name).write_text('{"model":"invalid"}')
    (tmp_path / "alias").symlink_to("file")
    raw = "alias" + suffix
    for name in ("settings.local.json", "CLAUDE.md"):
        (tpl / name).symlink_to(os.path.join(tmp_path, raw))
    mounts = link_templates_and_collect_mounts(
        str(root), "claude", str(cfg), str(tmp_path / ".claude")
    )
    assert not mounts
    assert not os.path.lexists(cfg / "settings.local.json")
    assert not os.path.lexists(cfg / "CLAUDE.md")
    assert trace_safe_target(raw, PrivatePaths()) is None


def test_kernel_denial_preserves_installed_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / ".claude/CLAUDE.md"
    src.parent.mkdir()
    shared = tmp_path / "shared"
    shared.touch()
    src.symlink_to(shared)
    root = tmp_path / "containers"
    dst = root / "_templates/claude/CLAUDE.md"
    dst.parent.mkdir(parents=True)
    dst.write_text("prior")
    follow = os.stat

    def deny(path: str, **kwargs: bool) -> os.stat_result:
        if path == str(src):
            raise PermissionError(path)
        return follow(path, **kwargs)

    monkeypatch.setattr(os, "stat", deny)
    check = check_templates(str(tmp_path), str(root))
    result = sync_templates(str(tmp_path), str(root))
    assert not check["ok"] and not result["ok"]
    assert result["unreconciled"][0]["kind"] == "unreadable_source"
    assert not dst.is_symlink() and dst.read_text() == "prior"
    assert trace_safe_target(str(src), PrivatePaths()) is None


@pytest.mark.parametrize(
    ("provider", "subdir", "slot"),
    [
        ("claude", "claude", "CLAUDE.md"),
        ("codex", "codex", "skills/demo"),
        ("agy", "gemini", "config/skills/demo"),
        ("agy", "gemini", "antigravity-cli/skills"),
    ],
)
def test_reuse_withdraws_missing_and_rejected_links(
    tmp_path: Path, provider: str, subdir: str, slot: str
) -> None:
    root = tmp_path / "containers"
    cfg = root / "session" / subdir
    dest = cfg / slot
    parent = root / "_templates" / subdir
    parent.parent.mkdir(parents=True)
    source = tmp_path / "public"
    (source / slot).mkdir(parents=True)
    parent.symlink_to(source)
    private = root / "_leases"
    private.mkdir()
    rejected = tmp_path / "changed" / slot
    rejected.parent.mkdir(parents=True)
    rejected.symlink_to(private)

    def prepare() -> None:
        link_templates_and_collect_mounts(
            str(root), provider, str(cfg), str(tmp_path / "mount"), LinkOptions("host")
        )

    prepare()
    assert dest.samefile(source / slot)
    parent.unlink()
    assert not dest.exists()
    prepare()
    assert not dest.is_symlink()
    parent.symlink_to(source)
    prepare()
    parent.unlink()
    parent.symlink_to(tmp_path / "changed")
    prepare()
    assert not dest.is_symlink()


def test_root_parent_after_symlink_matches_mounts(tmp_path: Path) -> None:
    physical = tmp_path / "physical"
    (physical / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(physical / "child")
    root = tmp_path / "alias/.."
    for base in (physical, tmp_path):
        rules = base / "_templates/codex/AGENTS.md"
        rules.parent.mkdir(parents=True)
        rules.write_text(base.name)
    cfg = root / "session/codex"
    mounts = link_templates_and_collect_mounts(
        str(root), "codex", str(cfg), str(tmp_path / ".codex")
    )
    assert (cfg / "AGENTS.md").read_text() == "physical"
    assert [m["src"] for m in mounts] == [str(physical / "_templates/codex/AGENTS.md")]


def test_sync_uses_physical_root_and_host_home(tmp_path: Path) -> None:
    physical = tmp_path / "physical"
    (physical / "child").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(physical / "child")
    for base in (tmp_path, physical):
        dotdir = base / ".claude"
        dotdir.mkdir()
        (dotdir / "CLAUDE.md").write_text(base.name)
    home = tmp_path / "alias/.."
    root = home / "containers"
    assert sync_templates(str(home), str(root))["ok"]
    assert check_templates(str(home), str(root))["ok"]
    assert (root / "_templates/claude/CLAUDE.md").read_text() == "physical"
    assert not (tmp_path / "containers").exists()


def test_reuse_revokes_direct_skill_links_to_other_sessions(tmp_path: Path) -> None:
    root = tmp_path / "containers"
    tpl = root / "_templates/codex/skills"
    tpl.mkdir(parents=True)
    private = root / "other/gemini"
    private.mkdir(parents=True)
    (tpl / "unsafe").symlink_to(private)
    cfg = root / "session/codex"
    skills = cfg / "skills"
    skills.mkdir(parents=True)
    for name in ("unsafe", "withdrawn"):
        (skills / name).symlink_to(private)
    (skills / ".system").symlink_to(tmp_path / "reserved")
    (cfg / "local").symlink_to(tmp_path / "local-data")
    assert not link_templates_and_collect_mounts(
        str(root), "codex", str(cfg), str(tmp_path / ".codex")
    )
    assert {p.name for p in skills.iterdir()} == {".system"}
    assert (cfg / "local").is_symlink()


@pytest.mark.parametrize(
    ("provider", "subdir", "directory"),
    [
        ("codex", "codex", "skills"),
        ("agy", "gemini", "config"),
        ("agy", "gemini", "config/skills"),
    ],
)
def test_reuse_keeps_a_local_directory_link_until_a_template_replaces_it(
    tmp_path: Path, provider: str, subdir: str, directory: str
) -> None:
    root = tmp_path / "containers"
    slot = root / "session" / subdir / directory
    slot.parent.mkdir(parents=True)
    local = tmp_path / "local"
    (local / "mine").mkdir(parents=True)
    (local / "theirs").symlink_to(root / "_leases")
    slot.symlink_to(local)
    template = root / "_templates" / subdir / directory

    def prepare() -> list[dict[str, object]]:
        cfg = root / "session" / subdir
        return link_templates_and_collect_mounts(
            str(root), provider, str(cfg), str(tmp_path / f".{subdir}")
        )

    assert not prepare()
    assert slot.readlink() == local
    template.mkdir(parents=True)
    (template / "shared").mkdir()
    prepare()
    assert not slot.is_symlink()
    assert (slot / "shared").samefile(template / "shared")
    assert {p.name for p in local.iterdir()} == {"mine", "theirs"}


@pytest.mark.parametrize("target", ["other/codex", "_templates/codex/skills"])
def test_reuse_removes_a_private_or_withdrawn_directory_link(
    tmp_path: Path, target: str
) -> None:
    root = tmp_path / "containers"
    (root / "other/codex").mkdir(parents=True)
    slot = root / "session/codex/skills"
    slot.parent.mkdir(parents=True)
    slot.symlink_to(root / target)
    link_templates_and_collect_mounts(
        str(root), "codex", str(slot.parent), str(tmp_path / ".codex")
    )
    assert not slot.is_symlink()


def test_clearing_credentials_never_follows_a_swapped_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "containers"
    cfg = root / "session/gemini"
    folder = cfg / "antigravity-cli"
    outside = tmp_path / "outside"
    for directory in (folder, outside):
        directory.mkdir(parents=True)
        (directory / "antigravity-oauth-token").touch()
    unlink = os.unlink

    def swap(path: str, *, dir_fd: int | None = None) -> None:
        folder.rename(cfg / "moved")
        folder.symlink_to(outside)
        unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", swap)
    assert clear_staged_creds(str(root), "agy", str(cfg))
    monkeypatch.undo()
    assert not (cfg / "moved/antigravity-oauth-token").exists()
    assert (outside / "antigravity-oauth-token").exists()
    assert not clear_staged_creds(str(root), "agy", str(cfg))
    assert (outside / "antigravity-oauth-token").exists()


def _claude_logins(tmp_path: Path) -> tuple[str, Path]:
    cfg = tmp_path / "containers/session/claude"
    cfg.mkdir(parents=True)
    cred = cfg / ".credentials.json"
    cred.write_text(json.dumps({"claudeAiOauth": {}, "mcpOAuth": {"server": {}}}))
    return str(tmp_path / "containers"), cred


def test_clearing_claude_login_keeps_the_file_after_a_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cred = _claude_logins(tmp_path)
    before = cred.read_bytes()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EIO, "read failed")

    monkeypatch.setattr(container_links, "read_json_object", fail)
    with pytest.raises(OSError, match="read failed"):
        clear_staged_creds(root, "claude", str(cred.parent))
    assert cred.read_bytes() == before


def test_clearing_claude_login_holds_the_claude_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cred = _claude_logins(tmp_path)
    locks = [Path(path) for path, _ in claude_lock_dirs(str(cred.parent))]
    held: list[bool] = []

    def spy(function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            held.append(all(lock.is_dir() for lock in locks))
            return function(*args, **kwargs)

        return call

    for name in ("read_json_object", "atomic_write_bytes"):
        monkeypatch.setattr(container_links, name, spy(getattr(container_links, name)))
    assert clear_staged_creds(root, "claude", str(cred.parent))
    assert held == [True, True]
    assert not any(lock.exists() for lock in locks)
    assert json.loads(cred.read_text()) == {"mcpOAuth": {"server": {}}}


def test_clearing_claude_login_does_not_wait_for_a_busy_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cred = _claude_logins(tmp_path)
    before = cred.read_bytes()
    Path(claude_lock_dirs(str(cred.parent))[0][0]).mkdir()
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    with pytest.raises(TimeoutError):
        clear_staged_creds(root, "claude", str(cred.parent))
    assert len(slept) <= 1
    assert cred.read_bytes() == before


@pytest.mark.parametrize("operation", ["clear", "gc"])
def test_clearing_claude_login_leaves_a_directory_that_moved_before_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    root, cred = _claude_logins(tmp_path)
    before = cred.read_bytes()
    config = cred.parent
    moved = config.with_name("moved")
    save_lease_record(
        root,
        "old",
        {"container_dir": str(config.parent), "provider": "claude", "expires_at": 1},
    )
    mkdir = os.mkdir

    def swap(path: str, *args: Any, **kwargs: Any) -> None:
        if path.endswith(".oauth_refresh.lock") and not moved.exists():
            config.rename(moved)
            mkdir(config)
            cred.write_bytes(before)
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", swap)
    if operation == "clear":
        with pytest.raises(OSError, match="moved"):
            clear_staged_creds(root, "claude", str(config))
    else:
        assert gc_containers(root, max_age_s=0)["failed_leases"] == ["old"]
    assert (moved / cred.name).read_bytes() == before
    assert cred.read_bytes() == before
    assert not any(Path(path).exists() for path, _ in claude_lock_dirs(str(config)))


@pytest.mark.parametrize("part", ["session", "session/claude"])
def test_gc_keeps_the_lease_of_a_moved_claude_directory_without_a_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    root, cred = _claude_logins(tmp_path)
    before = cred.read_bytes()
    config = cred.parent
    source = Path(root) / part
    moved = tmp_path / "moved"
    save_lease_record(
        root,
        "old",
        {"container_dir": str(config.parent), "provider": "claude", "expires_at": 1},
    )
    mkdir = os.mkdir

    def move(path: str, *args: Any, **kwargs: Any) -> None:
        if path.endswith(".oauth_refresh.lock"):
            source.rename(moved)
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", move)
    result = gc_containers(root, max_age_s=0)
    assert (result["failed_leases"], result["removed_leases"]) == (["old"], [])
    assert (moved / cred.relative_to(source)).read_bytes() == before


def test_clearing_claude_login_never_uses_the_locks_of_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, cred = _claude_logins(tmp_path)
    before = cred.read_bytes()
    config = cred.parent
    moved = config.with_name("moved")
    other = tmp_path / "other"
    other.mkdir()
    busy = Path(claude_lock_dirs(str(config))[0][0])
    busy.mkdir()
    find_locks = claude_locks.claude_lock_dirs

    def redirected(path: str) -> tuple[tuple[str, float], ...]:
        config.rename(moved)
        config.symlink_to(other)
        try:
            return find_locks(path)
        finally:
            config.unlink()
            moved.rename(config)

    monkeypatch.setattr(claude_locks, "claude_lock_dirs", redirected)
    with pytest.raises(TimeoutError):
        clear_staged_creds(root, "claude", str(config))
    assert cred.read_bytes() == before
    assert busy.is_dir()
    assert not list(other.iterdir())


def test_clearing_claude_login_removes_a_link_and_not_its_target(
    tmp_path: Path,
) -> None:
    root, cred = _claude_logins(tmp_path)
    target = tmp_path / "home.json"
    cred.rename(target)
    cred.symlink_to(target)
    assert clear_staged_creds(root, "claude", str(cred.parent))
    assert not cred.is_symlink()
    assert "claudeAiOauth" in json.loads(target.read_text())


@pytest.mark.parametrize(
    ("provider", "subdir", "directory"),
    [("codex", "codex", "skills"), ("agy", "gemini", "config/skills")],
)
def test_rejected_parent_withdraws_all_descendants(
    tmp_path: Path, provider: str, subdir: str, directory: str
) -> None:
    root = tmp_path / "containers"
    tpl = root / "_templates" / subdir
    cfg = root / "session" / subdir
    home = tmp_path / "home"
    for base in (home, tmp_path / "shared"):
        (base / directory).mkdir(parents=True)
        (base / directory / "old").touch()
    (home / directory / "new").touch()
    (home / "config.toml").write_text(
        f'[hooks.state."{home}/hooks.json:abc"]\ntrusted = true\n'
    )
    tpl.parent.mkdir(parents=True)
    tpl.symlink_to(tmp_path / "shared")

    def prepare() -> list[str]:
        mounts = link_templates_and_collect_mounts(
            str(root), provider, str(cfg), str(home / f".{subdir}")
        )
        return [m["src"] for m in mounts]

    assert prepare() and (cfg / directory / "old").is_symlink()
    tpl.unlink()
    tpl.symlink_to(home)
    assert not prepare()
    assert not list((cfg / directory).iterdir())
    assert not (cfg / "config.toml").exists()


@pytest.mark.parametrize("name", ["settings.json", "settings.local.json"])
def test_settings_copy_uses_verified_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    root = tmp_path / "containers"
    entry = root / "_templates/claude" / name
    entry.parent.mkdir(parents=True)
    shared = tmp_path / "public"
    shared.write_text('{"model":"public"}')
    entry.symlink_to(shared)
    private = root / "_leases/private"
    private.parent.mkdir()
    private.write_text('{"model":"private"}')
    copy = container_links.copy_template_file

    def retarget(src: str, dst: str, transform: Callable[[bytes], bytes]) -> None:
        entry.unlink()
        entry.symlink_to(private)
        copy(src, dst, transform)

    monkeypatch.setattr(container_links, "copy_template_file", retarget)
    cfg = root / "session/claude"
    link_templates_and_collect_mounts(
        str(root), "claude", str(cfg), str(tmp_path / ".claude")
    )
    assert entry.samefile(private)
    assert json.loads((cfg / name).read_text())["model"] == "public"


def test_codex_config_copy_uses_verified_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "containers"
    entry = root / "_templates/codex/config.toml"
    entry.parent.mkdir(parents=True)
    trust = f'[hooks.state."{tmp_path}/.codex/hooks.json:abc"]\n'
    for name in ("public", "changed"):
        (tmp_path / name).write_text(f'model = "{name}"\n{trust}')
    entry.symlink_to(tmp_path / "public")
    sync = container_links.sync_codex_config

    def retarget(src: str, cfg: str, mount: str, options: LinkOptions) -> None:
        entry.unlink()
        entry.symlink_to(tmp_path / "changed")
        sync(src, cfg, mount, options)

    monkeypatch.setattr(container_links, "sync_codex_config", retarget)
    cfg = root / "session/codex"
    link_templates_and_collect_mounts(
        str(root), "codex", str(cfg), "/sb/.codex", LinkOptions(host_home=str(tmp_path))
    )
    text = (cfg / "config.toml").read_text()
    assert 'model = "public"' in text and "/sb/.codex/hooks.json:abc" in text


@pytest.mark.parametrize("mode", ["host", "sandbox"])
def test_launch_checks_link_targets_without_listing_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    root = tmp_path / "containers"
    cfg = root / "current/claude"
    tpl = root / "_templates/claude"
    (tpl / "plugins/demo").mkdir(parents=True)
    shared = tmp_path / "shared"
    shared.mkdir()
    (tpl / "plugins/demo/skill").symlink_to(shared)
    private = root / "other/codex/auth.json"
    private.parent.mkdir(parents=True)
    private.touch()
    (tpl / "skills").mkdir()
    (tpl / "skills/blocked").symlink_to(private)
    listdir = os.listdir

    def list_entries(path: str) -> list[str]:
        assert path != str(root)
        return listdir(path)

    monkeypatch.setattr(os, "listdir", list_entries)
    mounts = link_templates_and_collect_mounts(
        str(root), "claude", str(cfg), str(tmp_path / ".claude"), LinkOptions(mode)
    )
    assert (cfg / "plugins/demo/skill").samefile(shared)
    assert not (cfg / "skills").is_symlink()
    assert mounts == [
        {"src": path, "dst": path, "rw": False}
        for path in sorted((str(tpl / "plugins"), str(shared)))
    ]


def test_private_paths_blocks_internal_underscore_entries(tmp_path: Path) -> None:
    root = tmp_path / "containers"
    (root / "_by_native/codex").mkdir(parents=True)
    (root / "_templates/claude").mkdir(parents=True)
    internal = [
        root / "_machine_ids.json",
        root / "_machine_ids.json.lock",
        root / "_by_native/codex/sess-1",
        root / "_proxy_ca.pem",
        root / "_templates.lock",
    ]
    for path in internal:
        path.touch()
    forbidden = PrivatePaths.covering(set(), str(root))
    for path in internal:
        assert forbidden.contains(str(path)), path
    assert not forbidden.contains(str(root / "_templates"))
    assert not forbidden.contains(str(root / "_templates/claude/CLAUDE.md"))

    tpl = root / "_templates/claude"
    cfg = root / "session/claude"
    for target in internal:
        (tpl / "CLAUDE.md").unlink(missing_ok=True)
        (tpl / "CLAUDE.md").symlink_to(target)
        mounts = link_templates_and_collect_mounts(
            str(root), "claude", str(cfg), str(tmp_path / ".claude")
        )
        assert not mounts
        assert not os.path.lexists(cfg / "CLAUDE.md")


def test_withdraws_stale_managed_codex_config_when_absent_or_rejected(
    tmp_path: Path,
) -> None:
    host_home = tmp_path / "home"
    (host_home / ".codex").mkdir(parents=True)
    root = tmp_path / "containers"
    tpl = root / "_templates/codex"
    tpl.mkdir(parents=True)
    secret = root / "_leases/secret"
    secret.parent.mkdir(parents=True)
    secret.write_text('model = "secret"\n', encoding="utf-8")
    src_hook = str(host_home / ".codex/hooks.json")
    toml_text = f'model = "v1"\n[hooks.state."{src_hook}:abc"]\ntrusted = true\n'
    tpl_cfg = tpl / "config.toml"
    cfg = root / "session/codex"
    opts = LinkOptions(mode="sandbox", host_home=str(host_home))
    dst = cfg / "config.toml"
    hash_file = cfg / ".config.toml.template-sha256"

    tpl_cfg.write_text(toml_text, encoding="utf-8")
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    assert dst.is_file() and not dst.is_symlink() and hash_file.is_file()

    tpl_cfg.unlink()
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    assert not os.path.lexists(dst) and not os.path.lexists(hash_file)

    tpl_cfg.write_text(toml_text, encoding="utf-8")
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    assert dst.is_file()

    tpl_cfg.unlink()
    tpl_cfg.symlink_to(secret)
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    assert not os.path.lexists(dst) and not os.path.lexists(hash_file)

    tpl_cfg.unlink()
    tpl_cfg.write_text(toml_text, encoding="utf-8")
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    symlink_src = tmp_path / "linked-config.toml"
    symlink_src.symlink_to(tpl_cfg)
    sync_codex_config(str(symlink_src), str(cfg), "/sb/.codex", opts)
    assert not os.path.lexists(dst) and not os.path.lexists(hash_file)

    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    dst.write_text('model = "local-edit"\n', encoding="utf-8")
    tpl_cfg.unlink()
    link_templates_and_collect_mounts(str(root), "codex", str(cfg), "/sb/.codex", opts)
    assert dst.read_text(encoding="utf-8") == 'model = "local-edit"\n'


def test_withdraws_stale_managed_claude_settings_when_absent_or_rejected(
    tmp_path: Path,
) -> None:
    root = tmp_path / "containers"
    tpl = root / "_templates/claude"
    tpl.mkdir(parents=True)
    secret = root / "_leases/secret"
    secret.parent.mkdir(parents=True)
    secret.write_text('{"model":"secret"}', encoding="utf-8")
    cfg = root / "session/claude"
    mount = str(tmp_path / ".claude")

    def seed() -> None:
        (tpl / "settings.json").unlink(missing_ok=True)
        (tpl / "settings.local.json").unlink(missing_ok=True)
        (tpl / "settings.json").write_text('{"model":"opus"}', encoding="utf-8")
        (tpl / "settings.local.json").write_text('{"localTag":1}', encoding="utf-8")
        link_templates_and_collect_mounts(str(root), "claude", str(cfg), mount)

    seed()
    assert json.loads((cfg / "settings.json").read_text())["model"] == "opus"
    assert json.loads((cfg / "settings.local.json").read_text()) == {"localTag": 1}

    (tpl / "settings.json").unlink()
    (tpl / "settings.local.json").unlink()
    link_templates_and_collect_mounts(str(root), "claude", str(cfg), mount)
    assert json.loads((cfg / "settings.json").read_text()) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }
    assert not os.path.lexists(cfg / "settings.local.json")
    assert not os.path.lexists(cfg / ".settings.local.json.template-sha256")

    seed()
    (tpl / "settings.json").unlink()
    (tpl / "settings.local.json").unlink()
    (tpl / "settings.json").symlink_to(secret)
    (tpl / "settings.local.json").symlink_to(secret)
    link_templates_and_collect_mounts(str(root), "claude", str(cfg), mount)
    assert json.loads((cfg / "settings.json").read_text()) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }
    assert not os.path.lexists(cfg / "settings.local.json")

    seed()
    (cfg / "settings.json").write_text('{"local":true}', encoding="utf-8")
    (cfg / "settings.local.json").write_text('{"keep":true}', encoding="utf-8")
    (tpl / "settings.json").unlink()
    (tpl / "settings.local.json").unlink()
    link_templates_and_collect_mounts(str(root), "claude", str(cfg), mount)
    assert json.loads((cfg / "settings.json").read_text()) == {
        "local": True,
        "env": {"DISABLE_TELEMETRY": "1"},
    }
    assert json.loads((cfg / "settings.local.json").read_text()) == {"keep": True}
