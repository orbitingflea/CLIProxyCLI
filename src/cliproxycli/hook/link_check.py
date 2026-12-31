"""Follow links and refuse the ones that reach private directories."""

from __future__ import annotations

import errno
import os
import stat
from os.path import join
from typing import NamedTuple

TEMPLATES_DIR = "_templates"
PROVIDER_DOTDIR: dict[str, str] = {
    "claude": ".claude",
    "codex": ".codex",
    "agy": ".gemini",
}
PROVIDER_SUBDIR: dict[str, str] = {
    "claude": "claude",
    "codex": "codex",
    "agy": "gemini",
}
MAX_SYMLINK_HOPS = 16


def provider_homes(home: str) -> set[str]:
    """Return the personal config directory of every provider in `home`."""
    return {join(home, dot) for dot in PROVIDER_DOTDIR.values()}


def is_real_dir(path: str) -> bool:
    """Return True when `path` is a non-symlink directory."""
    return not os.path.islink(path) and os.path.isdir(path)


def container_dir_name(
    containers_root: str, path: str, *, strict_root: bool = False
) -> str | None:
    """Return the folder name when `path` is directly under `containers_root`."""
    parent, name = os.path.split(path.rstrip(os.sep))
    if not name or name.startswith(("_", ".")):
        return None
    if os.path.realpath(parent, strict=strict_root) != os.path.realpath(
        containers_root, strict=strict_root
    ):
        return None
    return name


def is_under(path: str, prefix: str) -> bool:
    """Return True if `path` equals `prefix` or is nested beneath it."""
    norm_p = os.path.normpath(path)
    norm_pre = os.path.normpath(prefix)
    if norm_pre == os.sep:
        return norm_p.startswith(os.sep)
    return norm_p == norm_pre or norm_p.startswith(norm_pre + os.sep)


class PrivatePaths(NamedTuple):
    roots: tuple[str, ...] = ()
    containers: str | None = None

    @classmethod
    def covering(cls, paths: set[str], containers: str | None = None) -> PrivatePaths:
        """Protect every path under both its given and its resolved name."""
        return cls(tuple(paths | {os.path.realpath(p) for p in paths}), containers)

    def contains(self, path: str) -> bool:
        if any(is_under(path, root) for root in self.roots):
            return True
        if not self.containers:
            return False
        norm = os.path.normpath(path)
        for base in {
            os.path.normpath(self.containers),
            os.path.realpath(self.containers),
        }:
            prefix = join(base, "")
            if not norm.startswith(prefix):
                continue
            name = norm[len(prefix) :].partition(os.sep)[0]
            if name == TEMPLATES_DIR:
                return False
            if name.startswith("_"):
                return True
            session = join(base, name)
            if not os.path.islink(session) and any(
                os.path.isdir(join(session, sub)) for sub in PROVIDER_SUBDIR.values()
            ):
                return True
        return False

    def overlaps(self, path: str) -> bool:
        if self.contains(path) or any(is_under(root, path) for root in self.roots):
            return True
        if not self.containers:
            return False
        return any(
            is_under(base, path)
            for base in (
                os.path.normpath(self.containers),
                os.path.realpath(self.containers),
            )
        )


class ForbiddenLinkError(ValueError):
    pass


class LinkTarget(NamedTuple):
    path: str
    mode: int


class LinkWalk:
    """Follow leaf links and parent links with a single hop budget."""

    def __init__(self, src: str):
        self.src = join(os.getcwd(), src)
        self.pending = self.src.split(os.sep)[::-1]
        self.parent: str = os.sep
        self.links = 0
        self.hops: set[str] = set()
        self.aliases = {self.src}

    def step(self, forbidden: PrivatePaths) -> LinkTarget:
        """Resolve all parents and stop at the next leaf."""
        while True:
            part = self.pending.pop()
            if not part and self.pending:
                continue
            raw = join(self.parent, part or ".")
            path = os.path.normpath(raw)
            if forbidden.contains(path):
                raise ForbiddenLinkError(f"link enters forbidden root: {path}")
            mode = os.lstat(raw).st_mode
            if stat.S_ISLNK(mode):
                leaf = all(p in ("", ".") for p in self.pending)
                self.links += 1
                if self.links > MAX_SYMLINK_HOPS:
                    raise OSError(errno.ELOOP, "symlink hop limit exceeded", path)
                target = os.readlink(path)
                if leaf:
                    self.aliases.add(join(self.parent, target))
                if os.path.isabs(target):
                    self.parent = os.sep
                self.pending.extend(reversed(target.split(os.sep)))
            else:
                self.parent = path
                leaf = not self.pending
            if leaf:
                self.hops.add(path)
                return LinkTarget(path, mode)

    def finish(
        self, forbidden: PrivatePaths, hop: LinkTarget | None = None
    ) -> LinkTarget:
        """Require every remaining component to stay outside private roots."""
        while hop is None or stat.S_ISLNK(hop.mode):
            hop = self.step(forbidden)
            if forbidden.overlaps(hop.path):
                raise ForbiddenLinkError(f"forbidden target: {hop.path}")
        os.stat(self.src)
        return hop


def trace_safe_target(
    src: str, forbidden: PrivatePaths, *, tree: bool = False
) -> tuple[str, set[str]] | None:
    """Return safe sandbox mount paths or None if broken or forbidden."""
    walk = LinkWalk(src)
    try:
        target = walk.finish(forbidden).path
        for raw in walk.aliases - walk.hops:
            alias = os.path.normpath(raw)
            if not forbidden.overlaps(alias) and os.path.realpath(alias) == target:
                walk.hops.add(alias)
        if tree and os.path.isdir(target):
            walk.hops.update(tree_mounts(target, forbidden))
        return target, walk.hops
    except (OSError, ForbiddenLinkError):
        return None


def tree_mounts(root: str, forbidden: PrivatePaths) -> set[str]:
    seen: set[str] = set()
    mounts: set[str] = set()
    pending = [root]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_symlink():
                    trace = trace_safe_target(entry.path, forbidden)
                    if trace is None:
                        raise ForbiddenLinkError(f"unsafe nested link: {entry.path}")
                    target, hops = trace
                    mounts.update(hops)
                    if os.path.isdir(target):
                        pending.append(target)
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
    return mounts
