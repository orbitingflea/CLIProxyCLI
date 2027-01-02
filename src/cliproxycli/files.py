"""Atomic file writes, guarded reads and managed file copies."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import stat
from typing import Any

_SURROGATE_RE = re.compile("[\ud800-\udfff]")
LOCAL_RESOURCE_ERRNOS: frozenset[int] = frozenset(
    {errno.EMFILE, errno.ENFILE, errno.ENOMEM}
)


def is_local_resource_error(err: BaseException) -> bool:
    """Return whether `err` is a process-wide local OS resource error."""
    return isinstance(err, OSError) and err.errno in LOCAL_RESOURCE_ERRNOS


def format_os_error(err: Exception) -> str:
    """Format `err` with its type and POSIX errno without paths or secrets."""
    name = type(err).__name__
    if isinstance(err, OSError) and err.errno is not None:
        code = errno.errorcode.get(err.errno)
        if code:
            return f"{name}: errno={err.errno} ({code})"
        return f"{name}: errno={err.errno}"
    return name


def atomic_write_bytes(
    path: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int = 0o600,
    mtime_ns: int | None = None,
    fsync: bool = False,
) -> None:
    """Atomically replace a file in an existing directory.

    With `fsync`, the new file is on disk when the call returns.
    """
    folder = os.path.dirname(path) or "."
    tmp = os.path.join(
        folder,
        f".{os.path.basename(path)}.tmp-{os.getpid()}-{os.urandom(4).hex()}",
    )
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        if mtime_ns is not None:
            os.utime(tmp, ns=(mtime_ns, mtime_ns))
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    if fsync:
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def create_file_if_absent(
    path: str | os.PathLike[str],
    data: bytes,
    *,
    mode: int = 0o600,
    fsync: bool = False,
) -> bool:
    """Atomically create `path` with `data` if absent; return True if created."""
    folder = os.path.dirname(path) or "."
    tmp = os.path.join(
        folder,
        f".{os.path.basename(path)}.tmp-{os.getpid()}-{os.urandom(4).hex()}",
    )
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    if fsync:
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    return True


def escape_surrogates(text: str) -> str:
    """Escape lone UTF-16 surrogates so JSON encodes cleanly as UTF-8."""
    return _SURROGATE_RE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def encode_json_bytes(obj: dict[str, Any], *, compact: bool = False) -> bytes:
    text = (
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        if compact
        else json.dumps(obj, indent=2, ensure_ascii=False)
    )
    return escape_surrogates(text).encode("utf-8")


def atomic_write_json(path: str, obj: dict[str, Any], *, fsync: bool = False) -> None:
    """Serialize `obj` to UTF-8 JSON and atomically replace `path`."""
    atomic_write_bytes(path, encode_json_bytes(obj), fsync=fsync)


def require_private(path: str | os.PathLike[str], mode: int) -> None:
    """Raise ValueError if `mode` gives other users access to the secrets in `path`."""
    if mode & 0o077:
        raise ValueError(
            f"{path} holds secrets but has mode {stat.S_IMODE(mode):o};"
            " run chmod 600 on it"
        )


def read_regular_file(
    path: str | os.PathLike[str],
    *,
    follow_symlinks: bool = False,
    private: bool = False,
    max_bytes: int | None = None,
) -> tuple[bytes, int]:
    """Return the bytes of a regular file and the private mode for a copy of it."""
    flags = os.O_RDONLY | os.O_NONBLOCK
    if not follow_symlinks:
        flags |= os.O_NOFOLLOW
    with open(path, "rb", opener=lambda name, _: os.open(name, flags)) as stream:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"expected regular file: {path}")
        if private:
            require_private(path, st.st_mode)
        if max_bytes is not None:
            if st.st_size > max_bytes:
                raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
            data = stream.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
        else:
            data = stream.read()
        return data, 0o700 if st.st_mode & 0o111 else 0o600


def read_regular_bytes(path: str, *, follow_symlinks: bool = False) -> bytes | None:
    """Return the bytes of a regular file, or None if it cannot be read."""
    try:
        return read_regular_file(path, follow_symlinks=follow_symlinks)[0]
    except OSError as err:
        if is_local_resource_error(err):
            raise
        return None


def read_json_object(
    path: str | os.PathLike[str], *, strict: bool = False
) -> dict[str, Any]:
    """Return a JSON object, or an empty one if the file is missing.

    A strict read refuses links and raises for unreadable or invalid files.
    """
    try:
        raw, _ = read_regular_file(path, follow_symlinks=not strict)
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"JSON root in {path} is not an object")
        return obj
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as err:
        if strict or is_local_resource_error(err):
            raise
        return {}


def _managed_hash_path(path: str) -> str:
    return os.path.join(
        os.path.dirname(path) or ".", f".{os.path.basename(path)}.template-sha256"
    )


def is_managed_content(path: str, data: bytes) -> bool:
    """Return whether `data` is what `sync_managed_file` last wrote to `path`."""
    raw = read_regular_bytes(_managed_hash_path(path))
    recorded = raw.decode("ascii", "ignore").strip() if raw is not None else None
    return recorded == hashlib.sha256(data).hexdigest()


def sync_managed_file(path: str, desired: bytes) -> None:
    """Write `desired` to `path`, unless the file there has local edits."""
    current: bytes | None = None
    if os.path.lexists(path) and not os.path.islink(path):
        current = read_regular_bytes(path)
        if current is None:
            return
        managed = is_managed_content(path, current)
        if managed == (current == desired):
            return
    if current != desired:
        atomic_write_bytes(path, desired)
    digest = hashlib.sha256(desired).hexdigest()
    atomic_write_bytes(_managed_hash_path(path), f"{digest}\n".encode("ascii"))


def remove_managed_file(path: str) -> None:
    """Remove a file that `sync_managed_file` wrote, unless it has local edits."""
    data = read_regular_bytes(path)
    if data is None or not is_managed_content(path, data):
        return
    for name in (path, _managed_hash_path(path)):
        with contextlib.suppress(OSError):
            os.unlink(name)
