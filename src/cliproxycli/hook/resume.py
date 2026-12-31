"""Native resume index (`_by_native`) and read-only single-session import."""

from __future__ import annotations

import contextlib
import json
import os
import re
import stat
from collections.abc import Iterable
from os.path import islink, join
from typing import BinaryIO

from cliproxycli.hook.container import PROVIDERS, safe_id
from cliproxycli.hook.container_links import BY_NATIVE_DIR
from cliproxycli.hook.link_check import container_dir_name, is_real_dir

_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_CLAUDE_MAX_DIR_LEN = 200
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def encode_claude_project_dir(cwd: str) -> str:
    """Encode `cwd` matching Claude Code's `projects/<dir>` naming rule."""
    encoded = _NON_ALNUM_RE.sub("-", cwd)
    if len(encoded) <= _CLAUDE_MAX_DIR_LEN:
        return encoded
    h = 0
    for ch in cwd:
        h = ((h << 5) - h + ord(ch)) & 0xFFFFFFFF
    n = abs(h - 0x100000000 if h >= 0x80000000 else h)
    digits: list[str] = []
    while n:
        n, rem = divmod(n, 36)
        digits.append(_BASE36[rem])
    return f"{encoded[:_CLAUDE_MAX_DIR_LEN]}-{''.join(reversed(digits)) or '0'}"


def _valid_resume_token(resume_id: str) -> bool:
    return (
        bool(resume_id)
        and resume_id != "."
        and not any(bad in resume_id for bad in ("/", "\\", "..", "\x00"))
    )


def _open_regular_nofollow(
    path: str, flags: int = os.O_RDONLY, *, dir_fd: int | None = None
) -> int | None:
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=dir_fd)
    except OSError:
        return None
    with contextlib.suppress(OSError):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return fd
    os.close(fd)
    return None


def _open_parent(root_fd: int, parts: list[str]) -> int | None:
    parent = os.dup(root_fd)
    try:
        for part in parts:
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=parent)
            child = os.open(part, _DIR_FLAGS, dir_fd=parent)
            os.close(parent)
            parent = child
    except OSError:
        os.close(parent)
        return None
    return parent


def _validated_container_dir(containers_root: str, target: str) -> str | None:
    target_real = os.path.realpath(target)
    if container_dir_name(containers_root, target_real) is None or not os.path.isdir(
        target_real
    ):
        return None
    return target_real


def resolve_native_container(
    containers_root: str, provider: str, resume_id: str
) -> str | None:
    """Return the existing container dir linked by `_by_native`, or None."""
    if not _valid_resume_token(resume_id):
        return None
    link = join(containers_root, BY_NATIVE_DIR, provider, safe_id(resume_id))
    return _validated_container_dir(containers_root, link) if islink(link) else None


def register_native_link(
    containers_root: str,
    provider: str,
    native_session_id: str,
    container_dir: str,
) -> str | None:
    """Atomically link `_by_native/<provider>/<safe_id>` to `container_dir`."""
    if not _valid_resume_token(native_session_id):
        return None
    target = _validated_container_dir(containers_root, container_dir)
    if target is None:
        return None
    pdir = join(containers_root, BY_NATIVE_DIR, provider)
    os.makedirs(pdir, mode=0o700, exist_ok=True)
    dst = join(pdir, safe_id(native_session_id))
    tmp = join(pdir, f".tmp-{os.getpid()}-{os.urandom(4).hex()}")
    os.symlink(join("..", "..", os.path.basename(target)), tmp)
    try:
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return dst


def _publish_if_missing(root_fd: int, rel_path: str, source: bytes | BinaryIO) -> bool:
    *parts, fname = rel_path.split(os.sep)
    if (
        not fname
        or fname in (".", "..")
        or any(p in ("", ".", "..") or "\\" in p for p in parts)
    ):
        return False
    parent = _open_parent(root_fd, parts)
    if parent is None:
        return False
    try:
        with contextlib.suppress(FileNotFoundError):
            os.lstat(fname, dir_fd=parent)
            return False
        tmp = f".tmp-{os.urandom(16).hex()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as dst_f:
                os.fchmod(fd, 0o600)
                if isinstance(source, bytes):
                    dst_f.write(source)
                else:
                    while chunk := source.read(65536):
                        dst_f.write(chunk)
            os.link(
                tmp, fname, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False
            )
        except FileExistsError:
            return False
        finally:
            os.unlink(tmp, dir_fd=parent)
    finally:
        os.close(parent)
    return True


def write_file_nofollow(
    dest_dir: str | os.PathLike[str], rel_path: str, data: bytes
) -> bool:
    """Atomically create `rel_path` under `dest_dir` without following symlinks."""
    try:
        root_fd = os.open(os.fspath(dest_dir).rstrip(os.sep), _DIR_FLAGS)
    except OSError:
        return False
    try:
        return _publish_if_missing(root_fd, rel_path, data)
    finally:
        os.close(root_fd)


def import_single_session(
    provider: str,
    source_dir: str,
    dest_dir: str,
    resume_id: str,
    *,
    cwd: str | None = None,
) -> bool:
    """Copy one session transcript read-only from `source_dir` into `dest_dir`."""
    dest_dir = os.fspath(dest_dir).rstrip(os.sep)
    if (
        not _valid_resume_token(resume_id)
        or not is_real_dir(source_dir)
        or provider not in PROVIDERS
        or os.path.realpath(source_dir) == os.path.realpath(dest_dir)
    ):
        return False
    try:
        os.makedirs(dest_dir, mode=0o700, exist_ok=True)
        root_fd = os.open(dest_dir, _DIR_FLAGS)
    except OSError:
        return False
    try:
        if provider == "claude":
            return _import_claude(source_dir, root_fd, resume_id, cwd)
        if provider == "codex":
            return _import_codex(source_dir, root_fd, resume_id)
        return _import_agy(source_dir, root_fd, resume_id)
    finally:
        os.close(root_fd)


def _copy_file_if_missing(src: str, root_fd: int, rel_path: str) -> bool:
    src_fd = _open_regular_nofollow(src)
    if src_fd is None:
        return False
    with os.fdopen(src_fd, "rb") as src_f:
        return _publish_if_missing(root_fd, rel_path, src_f)


def _copy_tree_if_missing(src_dir: str, root_fd: int, rel_base: str) -> bool:
    copied = False
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        dirs[:] = [d for d in dirs if not islink(join(root, d))]
        rel = os.path.relpath(root, src_dir)
        out_rel = rel_base if rel == "." else join(rel_base, rel)
        for fname in files:
            fpath = join(root, fname)
            if not islink(fpath):
                copied |= _copy_file_if_missing(fpath, root_fd, join(out_rel, fname))
    return copied


def _import_claude(
    source_dir: str, root_fd: int, resume_id: str, cwd: str | None
) -> bool:
    src_projects = join(source_dir, "projects")
    if not is_real_dir(src_projects):
        return False
    target_file = f"{resume_id}.jsonl"
    candidates = [encode_claude_project_dir(cwd)] if cwd else []
    try:
        candidates.extend(sorted(set(os.listdir(src_projects)).difference(candidates)))
    except OSError:
        return False
    for proj in candidates:
        proj_dir = join(src_projects, proj)
        src_jsonl = join(proj_dir, target_file)
        if (
            not is_real_dir(proj_dir)
            or islink(src_jsonl)
            or not os.path.isfile(src_jsonl)
        ):
            continue
        rel_proj = join("projects", proj)
        copied = _copy_file_if_missing(src_jsonl, root_fd, join(rel_proj, target_file))
        companion = join(proj_dir, resume_id)
        if is_real_dir(companion):
            copied |= _copy_tree_if_missing(
                companion, root_fd, join(rel_proj, resume_id)
            )
        return copied
    return False


def find_codex_session(source_dir: str, resume_id: str) -> str | None:
    """Return the relative path to a Codex session transcript under `source_dir`."""
    suffix_dash, exact = f"-{resume_id}.jsonl", f"{resume_id}.jsonl"
    for sub in ("sessions", "archived_sessions"):
        base = join(source_dir, sub)
        if not is_real_dir(base):
            continue
        for root, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = [d for d in sorted(dirs) if not islink(join(root, d))]
            for fname in sorted(files):
                if fname == exact or fname.endswith(suffix_dash):
                    fpath = join(root, fname)
                    if not islink(fpath):
                        return os.path.relpath(fpath, source_dir)
    return None


def _import_codex(source_dir: str, root_fd: int, resume_id: str) -> bool:
    rel = find_codex_session(source_dir, resume_id)
    if rel is None or not _copy_file_if_missing(join(source_dir, rel), root_fd, rel):
        return False
    _copy_codex_index_line(source_dir, root_fd, resume_id)
    return True


def _find_codex_index_line(lines: Iterable[str], resume_id: str) -> str | None:
    matched = None
    for line in lines:
        with contextlib.suppress(ValueError):
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("id") == resume_id:
                matched = line.strip()
    return matched


def _copy_codex_index_line(source_dir: str, root_fd: int, resume_id: str) -> None:
    name = "session_index.jsonl"
    src = _open_regular_nofollow(join(source_dir, name))
    if src is None:
        return
    try:
        with os.fdopen(src, encoding="utf-8") as stream:
            entry = _find_codex_index_line(stream, resume_id)
        if entry is None:
            return
        dst = _open_regular_nofollow(
            name, os.O_RDWR | os.O_CREAT | os.O_APPEND, dir_fd=root_fd
        )
        if dst is None:
            return
        with os.fdopen(dst, "r+", encoding="utf-8") as index:
            existing = index.read()
            if _find_codex_index_line(existing.splitlines(), resume_id) is None:
                prefix = "\n" if existing and not existing.endswith("\n") else ""
                index.seek(0, os.SEEK_END)
                index.write(prefix + entry + "\n")
    except (OSError, UnicodeDecodeError):
        return


def _import_agy(source_dir: str, root_fd: int, resume_id: str) -> bool:
    src_cli = join(source_dir, "antigravity-cli")
    if not is_real_dir(src_cli):
        return False
    copied = False
    src_conv = join(src_cli, "conversations")
    if is_real_dir(src_conv):
        rel_conv = join("antigravity-cli", "conversations")
        for ext in (".db", ".db-wal", ".db-shm", ".pb"):
            fname = f"{resume_id}{ext}"
            copied |= _copy_file_if_missing(
                join(src_conv, fname), root_fd, join(rel_conv, fname)
            )
    src_brain = join(src_cli, "brain", resume_id)
    if is_real_dir(join(src_cli, "brain")) and is_real_dir(src_brain):
        copied |= _copy_tree_if_missing(
            src_brain, root_fd, join("antigravity-cli", "brain", resume_id)
        )
    src_ann = join(src_cli, "annotations")
    if is_real_dir(src_ann):
        rel_ann = join("antigravity-cli", "annotations")
        with contextlib.suppress(OSError):
            for fname in sorted(os.listdir(src_ann)):
                if fname == resume_id or fname.startswith(f"{resume_id}."):
                    copied |= _copy_file_if_missing(
                        join(src_ann, fname), root_fd, join(rel_ann, fname)
                    )
    return copied
