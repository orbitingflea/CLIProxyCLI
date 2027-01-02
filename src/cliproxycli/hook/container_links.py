"""Link or copy safe templates into a session and collect read-only mounts."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
import stat
import types
from collections.abc import Callable, Generator, Mapping
from os.path import join
from typing import Any, NamedTuple

from cliproxycli.files import (
    atomic_write_bytes,
    encode_json_bytes,
    read_json_object,
    read_regular_bytes,
    remove_managed_file,
    sync_managed_file,
)
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.link_check import (
    PROVIDER_SUBDIR,
    TEMPLATES_DIR,
    PrivatePaths,
    container_dir_name,
    is_real_dir,
    is_under,
    provider_homes,
    trace_safe_target,
)
from cliproxycli.telemetry import (
    enforce_claude_telemetry_settings,
    lock_claude_settings_bytes,
)

BY_NATIVE_DIR = "_by_native"
LEASES_DIR = "_leases"
EPHEMERAL_MARKER = ".ephemeral"
TEMPLATES_LOCK_FILE = "_templates.lock"
DEFAULT_GC_MAX_AGE_S = 86400.0
_STAGED_CRED_REL: dict[str, tuple[str, ...]] = {
    "claude": (".credentials.json",),
    "codex": ("auth.json",),
    "agy": ("antigravity-cli", "antigravity-oauth-token"),
}
_CODEX_HOOK_STATE_RE = re.compile(
    r"^(\s*\[\s*hooks\s*\.\s*state\s*\.\s*)"
    r"""("(?:[^"\\]|\\.)*"|'[^']*')"""
    r"(\s*\].*)$"
)


class LinkOptions(NamedTuple):
    """Mode and configured host home for template/Codex-config syncing."""

    mode: str = "sandbox"
    host_home: str | None = None


DEFAULT_LINK_OPTIONS = LinkOptions()


def _decode_toml_key(quoted: str) -> str | None:
    if quoted.startswith("'"):
        return quoted[1:-1]
    try:
        val = json.loads(quoted)
    except ValueError:
        return None
    return val if isinstance(val, str) else None


def rewrite_codex_hook_trust(text: str, sources: frozenset[str], target: str) -> str:
    """Rewrite matching `[hooks.state."<src>:..."]` headers to `target`."""
    lines = text.splitlines(keepends=True)
    existing: set[str] = set()
    matches: dict[int, tuple[str, str, str, str]] = {}
    in_ml: str | None = None
    for idx, line in enumerate(lines):
        if in_ml is None:
            stripped = line.rstrip("\r\n")
            hit = _CODEX_HOOK_STATE_RE.match(stripped)
            if hit is not None:
                key = _decode_toml_key(hit.group(2))
                if key is not None:
                    existing.add(key)
                    matches[idx] = (
                        hit.group(1),
                        key,
                        hit.group(3),
                        line[len(stripped) :],
                    )
        for delim in ('"""', "'''"):
            if delim in line and line.count(delim) % 2 == 1:
                if in_ml == delim:
                    in_ml = None
                elif in_ml is None:
                    in_ml = delim
    for idx, (prefix, key, suffix, ending) in matches.items():
        for src in sources:
            if key.startswith(src + ":"):
                new_key = target + key[len(src) :]
                if new_key not in existing:
                    lines[idx] = (
                        f"{prefix}{json.dumps(new_key, ensure_ascii=False)}"
                        f"{suffix}{ending}"
                    )
                    existing.add(new_key)
                break
    return "".join(lines)


def _codex_hook_sources(host_home: str | None) -> frozenset[str]:
    if not host_home:
        return frozenset()
    codex_dir = join(host_home, ".codex")
    return frozenset(
        os.path.normpath(join(directory, "hooks.json"))
        for directory in (codex_dir, os.path.realpath(codex_dir))
    )


def copy_template_file(
    src: str,
    dst: str,
    transform: Callable[[bytes], bytes],
) -> None:
    """Copy a mutable template file and sync updates while untouched locally."""
    data = read_regular_bytes(src)
    if data is None:
        remove_managed_file(dst)
        return
    sync_managed_file(dst, transform(data))


def sync_codex_config(
    src: str,
    host_config_dir: str,
    mount_dst: str,
    options: LinkOptions = DEFAULT_LINK_OPTIONS,
) -> None:
    """Materialize `config.toml` with container-local Codex hook trust paths."""
    dst = join(host_config_dir, "config.toml")
    raw_bytes = read_regular_bytes(src)
    if raw_bytes is None:
        remove_managed_file(dst)
        return
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        remove_managed_file(dst)
        return
    target_dir = (
        os.path.realpath(host_config_dir) if options.mode == "host" else mount_dst
    )
    target = os.path.normpath(join(target_dir, "hooks.json"))
    sources = _codex_hook_sources(options.host_home)
    rewritten = rewrite_codex_hook_trust(raw, sources - {target}, target)
    if rewritten != raw:
        sync_managed_file(dst, rewritten.encode("utf-8"))
    else:
        remove_managed_file(dst)


def _lock_claude_local_settings(raw: bytes) -> bytes:
    return lock_claude_settings_bytes(raw, only_if_present=True)


_EMPTY_DESCEND: Mapping[str, _DirSpec] = types.MappingProxyType({})
_EMPTY_TRANSFORMS: Mapping[str, Callable[[bytes], bytes]] = types.MappingProxyType({})


class _DirSpec(NamedTuple):
    reserved: frozenset[str] = frozenset()
    descend: Mapping[str, _DirSpec] = _EMPTY_DESCEND
    copy_transforms: Mapping[str, Callable[[bytes], bytes]] = _EMPTY_TRANSFORMS


_PROVIDER_SPECS: dict[str, _DirSpec] = {
    "claude": _DirSpec(
        reserved=frozenset(
            {
                ".credentials.json",
                ".claude.json",
                ".claude.json.lock",
                ".oauth_refresh.lock",
                "backups",
                "cache",
                "debug",
                "file-history",
                "history.jsonl",
                "projects",
                "session-env",
                "sessions",
                "state",
                "telemetry",
                "todos",
                "transcripts",
            }
        ),
        copy_transforms=types.MappingProxyType(
            {
                "settings.json": lock_claude_settings_bytes,
                "settings.local.json": _lock_claude_local_settings,
            }
        ),
    ),
    "codex": _DirSpec(
        reserved=frozenset(
            {
                ".tmp",
                "archived_sessions",
                "auth.json",
                "auth.json.lock",
                "auth.lock",
                "cache",
                "history.jsonl",
                "installation_id",
                "session_index.jsonl",
                "session_index.jsonl.lock",
                "sessions",
                "thread-writer-locks",
                "tmp",
            }
        ),
        descend={"skills": _DirSpec(reserved=frozenset({".system"}))},
    ),
    "agy": _DirSpec(
        reserved=frozenset({"jetski-standalone-oauth-token", "logs"}),
        descend={
            "antigravity-cli": _DirSpec(
                reserved=frozenset(
                    {
                        "annotations",
                        "antigravity-oauth-token",
                        "brain",
                        "builtin",
                        "cache",
                        "conversation_summaries.db",
                        "conversation_summaries.db-shm",
                        "conversation_summaries.db-wal",
                        "conversations",
                        "crashes",
                        "history.jsonl",
                        "implicit",
                        "installation_id",
                        "jetbox_summaries_proto.pb",
                        "jetski_state.pbtxt",
                        "log",
                        "presence",
                    }
                ),
            ),
            "config": _DirSpec(
                reserved=frozenset({".migrated", "projects"}),
                descend={"skills": _DirSpec()},
            ),
        },
    ),
}


def _session_directory(path: str) -> None:
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            raise NotADirectoryError(path) from None


def ensure_session_dir(containers_root: str, container_dir: str) -> None:
    """Create and validate a direct child session directory under `containers_root`."""
    os.makedirs(containers_root, mode=0o700, exist_ok=True)
    root = os.path.realpath(containers_root, strict=True)
    session = container_dir.rstrip(os.sep)
    if container_dir_name(root, session, strict_root=True) is None:
        raise NotADirectoryError(session)
    _session_directory(session)


@contextlib.contextmanager
def templates_lock(containers_root: str, *, exclusive: bool = False) -> Generator[None]:
    """Acquire a shared or exclusive flock on `_templates.lock`."""
    fcntl = importlib.import_module("fcntl")
    os.makedirs(containers_root, mode=0o700, exist_ok=True)
    lock_path = join(containers_root, TEMPLATES_LOCK_FILE)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


def _link_entry(src: str, dst: str, forbidden: PrivatePaths) -> set[str]:
    trace = trace_safe_target(src, forbidden, tree=True)
    if os.path.islink(dst):
        if trace and os.readlink(dst) == src:
            return trace[1]
        os.unlink(dst)
    if trace and not os.path.exists(dst):
        os.symlink(src, dst)
        return trace[1]
    return set()


def _template_path(
    src: str, forbidden: PrivatePaths, accepts: Callable[[str], bool]
) -> str | None:
    trace = trace_safe_target(src, forbidden)
    return trace[0] if trace and accepts(trace[0]) else None


def _link_dir_entries(
    src: str, dst: str, spec: _DirSpec, forbidden: PrivatePaths, names: set[str]
) -> set[str]:
    mounts: set[str] = set()
    linked = names - spec.reserved - spec.descend.keys()
    folders = {
        name: folder
        for name in names & spec.descend.keys()
        if (folder := _template_path(join(src, name), forbidden, os.path.isdir))
    }
    for name in set(os.listdir(dst)) - linked - spec.reserved - folders.keys():
        entry = join(dst, name)
        if os.path.islink(entry) and (
            os.readlink(entry) == join(src, name)
            or forbidden.overlaps(os.path.realpath(entry))
        ):
            os.unlink(entry)
    for name, child in spec.descend.items():
        dest = join(dst, name)
        children: set[str] = set()
        if folder := folders.get(name):
            if os.path.islink(dest):
                os.unlink(dest)
            _session_directory(dest)
            children.update(os.listdir(folder))
        if is_real_dir(dest):
            source = join(src, name)
            mounts.update(_link_dir_entries(source, dest, child, forbidden, children))
    for name, transform in sorted(spec.copy_transforms.items()):
        source, dest = join(src, name), join(dst, name)
        target = (
            _template_path(source, forbidden, os.path.isfile)
            if name in linked
            else None
        )
        if target:
            copy_template_file(target, dest, transform)
        else:
            remove_managed_file(dest)
    for name in sorted(linked - spec.copy_transforms.keys()):
        mounts.update(_link_entry(join(src, name), join(dst, name), forbidden))
    return mounts


def link_templates_and_collect_mounts(
    containers_root: str,
    provider: str,
    host_config_dir: str,
    mount_dst: str,
    options: LinkOptions = DEFAULT_LINK_OPTIONS,
) -> list[dict[str, Any]]:
    """Link safe external templates and return RO sandbox mounts."""
    os.makedirs(containers_root, mode=0o700, exist_ok=True)
    root = os.path.realpath(containers_root, strict=True)
    config = host_config_dir.rstrip(os.sep)
    session, subdir = os.path.split(config)
    if (
        subdir != PROVIDER_SUBDIR[provider]
        or container_dir_name(root, session, strict_root=True) is None
    ):
        raise NotADirectoryError(config)
    _session_directory(session)
    _session_directory(config)
    if provider == "agy":
        _session_directory(join(config, "antigravity-cli"))
    private = {mount_dst, join(root, LEASES_DIR)}
    if options.host_home:
        private |= provider_homes(options.host_home)
    tpl = join(root, TEMPLATES_DIR, subdir)
    with templates_lock(root, exclusive=False):
        forbidden = PrivatePaths.covering(private, root)
        directory = _template_path(tpl, forbidden, os.path.isdir)
        if provider == "codex":
            cfg = (
                _template_path(join(tpl, "config.toml"), forbidden, os.path.isfile)
                if directory
                else None
            )
            if cfg:
                sync_codex_config(cfg, config, mount_dst, options)
            else:
                remove_managed_file(join(config, "config.toml"))
        names = set(os.listdir(directory)) if directory else set()
        paths = _link_dir_entries(
            tpl, config, _PROVIDER_SPECS[provider], forbidden, names
        )
    if provider == "claude":
        enforce_claude_telemetry_settings(config)
    kept: list[str] = []
    for path in sorted(paths, key=lambda p: p.split(os.sep)):
        if not kept or not is_under(path, kept[-1]):
            kept.append(path)
    return [{"src": p, "dst": p, "rw": False} for p in kept]


def _clear_claude_login(config_dir: str, fd: int, name: str) -> None:
    staged = f"/proc/self/fd/{fd}/{name}"
    moved = OSError(f"Claude directory moved: {config_dir}")
    try:
        # The caller holds the lease lock, so waiting here would stall other sessions.
        with ClaudeCredLocks(config_dir, timeout_s=0) as check:
            if os.path.realpath(f"/proc/self/fd/{fd}") != config_dir:
                raise moved
            others: dict[str, Any] = {}
            if stat.S_ISREG(os.lstat(staged).st_mode):
                with contextlib.suppress(ValueError, RecursionError):
                    others = read_json_object(staged, strict=True)
                others.pop("claudeAiOauth", None)
            check()
            if others:
                atomic_write_bytes(staged, encode_json_bytes(others, compact=True))
            else:
                os.unlink(name, dir_fd=fd)
    except FileNotFoundError:
        if os.path.lexists(staged):
            raise moved from None
        raise


def clear_staged_creds(
    containers_root: str, provider: str, host_config_dir: str
) -> bool:
    """Remove the staged account login of one session, never through a link.

    Other logins that Claude Code keeps in the same file stay, unless the file is
    not valid JSON: it can hold the account login, so it is deleted.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY
    prefix = join(os.path.realpath(containers_root), "")
    *parents, name = _STAGED_CRED_REL[provider]
    try:
        fd = os.open(host_config_dir, flags)
    except (FileNotFoundError, NotADirectoryError):
        return False
    try:
        path = os.path.realpath(f"/proc/self/fd/{fd}")
        if not path.startswith(prefix) or path.startswith(prefix + "_"):
            return False
        for part in parents:
            child = os.open(part, flags | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        if provider == "claude":
            _clear_claude_login(path, fd, name)
        else:
            os.unlink(name, dir_fd=fd)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False
    finally:
        os.close(fd)
    return True
