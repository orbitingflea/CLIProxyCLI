"""Tests for the shared file helpers in `cliproxycli.files`."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from cliproxycli.files import (
    atomic_write_bytes,
    remove_managed_file,
    sync_managed_file,
)


@pytest.mark.parametrize("fsync", [False, True])
def test_atomic_write_syncs_the_file_and_its_folder_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fsync: bool
) -> None:
    synced: list[str] = []

    def record(fd: int) -> None:
        synced.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")

    monkeypatch.setattr(os, "fsync", record)
    path = tmp_path / "doc"
    atomic_write_bytes(path, b"new", mode=0o640, fsync=fsync)
    assert synced == (["file", "folder"] if fsync else [])
    assert path.read_bytes() == b"new"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_failed_atomic_write_keeps_the_old_file_and_no_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "doc"
    path.write_bytes(b"old")

    def fail(_src: str, _dst: str) -> None:
        raise OSError("no space")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="no space"):
        atomic_write_bytes(path, b"new", fsync=True)
    assert path.read_bytes() == b"old"
    assert os.listdir(tmp_path) == ["doc"]


def test_managed_file_follows_updates_until_it_has_local_edits(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    sync_managed_file(str(path), b"one")
    sync_managed_file(str(path), b"two")
    assert path.read_bytes() == b"two"

    path.write_bytes(b"mine")
    sync_managed_file(str(path), b"three")
    remove_managed_file(str(path))
    assert path.read_bytes() == b"mine"

    sync_managed_file(str(path), b"mine")
    sync_managed_file(str(path), b"four")
    assert path.read_bytes() == b"four"
    remove_managed_file(str(path))
    assert os.listdir(tmp_path) == []


def test_daemon_and_contribute_do_not_load_the_hook() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys; sys.path.insert(0, {str(src_dir)!r})\n"
        "import cliproxycli.daemon.server\n"
        "import cliproxycli.contribute.cli\n"
        "import cliproxycli.contribute.web\n"
        "loaded = [m for m in sys.modules if m.startswith('cliproxycli.hook')]\n"
        "assert not loaded, loaded\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
