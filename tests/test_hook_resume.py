import os
import subprocess
import sys
from pathlib import Path

import pytest

from cliproxycli.hook import resume
from cliproxycli.hook.resume import find_codex_session, import_single_session

TRANSCRIPT = Path("sessions/2026/rollout-one.jsonl")
INDEX = "session_index.jsonl"
ENTRY = '{"id":"one"}\n'


@pytest.fixture
def source(tmp_path: Path) -> Path:
    src = tmp_path / "source"
    (src / TRANSCRIPT).parent.mkdir(parents=True)
    (src / TRANSCRIPT).write_bytes(b"original")
    (src / INDEX).write_text(ENTRY)
    return src


def test_import_once(source: Path, tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    assert import_single_session("codex", str(source), f"{dest}/", "one")
    (dest / TRANSCRIPT).write_bytes(b"continued")
    assert not import_single_session("codex", str(source), str(dest), "one")
    assert (dest / TRANSCRIPT).read_bytes() == b"continued"
    assert (dest / INDEX).read_text() == ENTRY
    assert (source / TRANSCRIPT).read_bytes() == b"original"


def test_rejected_sessions_leave_index_untouched(source: Path, tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "sessions").symlink_to(tmp_path)
    (dest / INDEX).write_text('{"id":"other"}\n')
    assert not import_single_session("codex", str(source), str(dest), "one")
    assert (dest / INDEX).read_text() == '{"id":"other"}\n'


def test_reject_symlink_with_trailing_slashes(source: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    dest = tmp_path / "dest"
    dest.symlink_to(outside)
    assert not import_single_session("codex", str(source), f"{dest}///", "one")
    assert not list(outside.iterdir())


def test_transcript_created_during_copy_wins(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "dest"
    target = dest / TRANSCRIPT
    target.parent.mkdir(parents=True)
    original_open = os.open

    def competing_open(
        path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        fd = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & os.O_CREAT and not target.exists():
            target.write_bytes(b"newer")
        return fd

    monkeypatch.setattr(os, "open", competing_open)
    copied = import_single_session("codex", str(source), str(dest), "one")
    assert target.read_bytes() == b"newer"
    assert not copied
    assert not (dest / INDEX).exists()
    assert list(target.parent.iterdir()) == [target]


def test_existing_index_entry_is_preserved(source: Path, tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    existing = '{"id":"one","name":"local"}\n'
    (dest / INDEX).write_text(existing)
    assert import_single_session("codex", str(source), str(dest), "one")
    assert (dest / INDEX).read_text() == existing


def test_index_pipe_does_not_block_import(source: Path, tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    os.mkfifo(dest / INDEX)
    src_dir = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from cliproxycli.hook.resume import import_single_session; "
            "assert import_single_session(*sys.argv[1:])",
            "codex",
            str(source),
            str(dest),
            "one",
        ],
        env={**os.environ, "PYTHONPATH": str(src_dir)},
        check=True,
        timeout=5,
    )
    assert (dest / INDEX).is_fifo()
    assert (dest / TRANSCRIPT).read_bytes() == b"original"


def test_append_index_inserts_missing_trailing_newline(
    source: Path, tmp_path: Path
) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / INDEX).write_text('{"id":"other"}')
    assert import_single_session("codex", str(source), str(dest), "one")
    assert (dest / INDEX).read_text() == '{"id":"other"}\n' + ENTRY


def test_find_codex_session_skips_islink_for_non_matching_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "source"
    day = src / "sessions" / "2026" / "01" / "02"
    day.mkdir(parents=True)
    non_matching = [
        day / "a-other.jsonl",
        day / "prefixone.jsonl",
        day / "rollout-one.jsonl.bak",
        day / "xtwo.jsonl",
    ]
    for path in non_matching:
        path.write_bytes(b"{}\n")
    hyphen_match = day / "rollout-one.jsonl"
    exact_match = day / "two.jsonl"
    hyphen_match.write_bytes(b"{}\n")
    exact_match.write_bytes(b"{}\n")

    checked: list[str] = []
    real_islink = resume.islink

    def tracked_islink(path: str) -> bool:
        checked.append(path)
        return real_islink(path)

    monkeypatch.setattr(resume, "islink", tracked_islink)

    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "01", "02", "rollout-one.jsonl"
    )
    assert str(hyphen_match) in checked
    assert {str(p) for p in non_matching}.isdisjoint(checked)
    assert str(exact_match) not in checked
    assert {
        str(src / "sessions" / "2026"),
        str(src / "sessions" / "2026" / "01"),
        str(day),
    }.issubset(checked)

    checked.clear()
    assert find_codex_session(str(src), "two") == os.path.join(
        "sessions", "2026", "01", "02", "two.jsonl"
    )
    assert str(exact_match) in checked
    assert {str(p) for p in non_matching}.isdisjoint(checked)
    assert str(hyphen_match) not in checked


def test_find_codex_session_rejects_matching_symlinks(tmp_path: Path) -> None:
    src = tmp_path / "source"
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(b"secret")
    day = src / "sessions" / "2026" / "01"
    day.mkdir(parents=True)

    (day / "a-rollout-one.jsonl").symlink_to(outside)
    assert find_codex_session(str(src), "one") is None

    (day / "b-rollout-one.jsonl").write_bytes(b"real")
    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "01", "b-rollout-one.jsonl"
    )


def test_find_codex_session_rejects_symlinked_directories(tmp_path: Path) -> None:
    src = tmp_path / "source"
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "rollout-one.jsonl").write_bytes(b"secret")

    nested = src / "sessions" / "2026"
    nested.mkdir(parents=True)
    (nested / "linked").symlink_to(outside_dir)
    assert find_codex_session(str(src), "one") is None

    src_top = tmp_path / "source_top"
    src_top.mkdir()
    (src_top / "sessions").symlink_to(outside_dir)
    archived = src_top / "archived_sessions"
    archived.mkdir()
    (archived / "rollout-one.jsonl").write_bytes(b"archived")
    assert find_codex_session(str(src_top), "one") == os.path.join(
        "archived_sessions", "rollout-one.jsonl"
    )


def test_find_codex_session_archived_fallback_and_sort_order(tmp_path: Path) -> None:
    src = tmp_path / "source"
    d1 = src / "sessions" / "2026" / "01"
    d2 = src / "sessions" / "2026" / "02"
    archived = src / "archived_sessions" / "2025"
    for d in (d1, d2, archived):
        d.mkdir(parents=True)

    (archived / "0-one.jsonl").write_bytes(b"archived")
    assert find_codex_session(str(src), "one") == os.path.join(
        "archived_sessions", "2025", "0-one.jsonl"
    )

    (d2 / "0-one.jsonl").write_bytes(b"later-dir")
    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "02", "0-one.jsonl"
    )

    (d1 / "z-one.jsonl").write_bytes(b"z")
    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "01", "z-one.jsonl"
    )

    (d1 / "one.jsonl").write_bytes(b"exact")
    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "01", "one.jsonl"
    )

    (d1 / "a-one.jsonl").write_bytes(b"a")
    assert find_codex_session(str(src), "one") == os.path.join(
        "sessions", "2026", "01", "a-one.jsonl"
    )


def _track_claude_project_visits(
    monkeypatch: pytest.MonkeyPatch, src_projects: Path
) -> list[str]:
    visited: list[str] = []
    real_is_real_dir = resume.is_real_dir
    projects_prefix = str(src_projects)

    def tracked_is_real_dir(path: str) -> bool:
        if os.path.dirname(path) == projects_prefix:
            visited.append(os.path.basename(path))
        return real_is_real_dir(path)

    monkeypatch.setattr(resume, "is_real_dir", tracked_is_real_dir)
    return visited


def test_import_claude_visit_order_preferred_present_absent_and_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src_projects = src / "projects"
    for name in ("-a-app", "-m-app", "-z-app"):
        (src_projects / name).mkdir(parents=True)

    visited = _track_claude_project_visits(monkeypatch, src_projects)

    # Preferred present, no match anywhere: preferred visited once first, rest sorted.
    assert not import_single_session(
        "claude", str(src), str(tmp_path / "dst-none"), "s1", cwd="/z/app"
    )
    assert visited == ["-z-app", "-a-app", "-m-app"]

    # Preferred present with transcript + companion wins over earlier sorted dir.
    (src_projects / "-a-app" / "s1.jsonl").write_bytes(b"from-a")
    (src_projects / "-z-app" / "s1.jsonl").write_bytes(b"from-z")
    (src_projects / "-z-app" / "s1" / "sub").mkdir(parents=True)
    (src_projects / "-z-app" / "s1" / "sub" / "meta.txt").write_bytes(b"companion")
    visited.clear()
    dst_pref = tmp_path / "dst-pref"
    assert import_single_session("claude", str(src), str(dst_pref), "s1", cwd="/z/app")
    assert visited == ["-z-app"]
    assert (dst_pref / "projects" / "-z-app" / "s1.jsonl").read_bytes() == b"from-z"
    assert (
        dst_pref / "projects" / "-z-app" / "s1" / "sub" / "meta.txt"
    ).read_bytes() == b"companion"

    # Preferred absent: tries preferred first, then sorted fallback dirs until match.
    (src_projects / "-a-app" / "s1.jsonl").unlink()
    visited.clear()
    dst_absent = tmp_path / "dst-absent"
    assert import_single_session(
        "claude", str(src), str(dst_absent), "s1", cwd="/missing/app"
    )
    assert visited == ["-missing-app", "-a-app", "-m-app", "-z-app"]
    assert (dst_absent / "projects" / "-z-app" / "s1.jsonl").read_bytes() == b"from-z"

    # Omitted cwd (None and empty string): strictly sorted order.
    for idx, cwd_val in enumerate((None, "")):
        visited.clear()
        dst_omit = tmp_path / f"dst-omit-{idx}"
        assert import_single_session(
            "claude", str(src), str(dst_omit), "s1", cwd=cwd_val
        )
        assert visited == ["-a-app", "-m-app", "-z-app"]
        assert (dst_omit / "projects" / "-z-app" / "s1.jsonl").read_bytes() == b"from-z"


def test_import_claude_suppresses_duplicate_listdir_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src_projects = src / "projects"
    for name in ("proj-a", "proj-b", "proj-pref"):
        (src_projects / name).mkdir(parents=True)

    visited = _track_claude_project_visits(monkeypatch, src_projects)
    real_listdir = os.listdir

    def dup_listdir(path: str | os.PathLike[str] = ".") -> list[str]:
        if os.fspath(path) == str(src_projects):
            return ["proj-b", "proj-a", "proj-pref", "proj-b", "proj-a", "proj-pref"]
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", dup_listdir)

    assert not import_single_session(
        "claude", str(src), str(tmp_path / "dst-1"), "missing", cwd="proj/pref"
    )
    assert visited == ["proj-pref", "proj-a", "proj-b"]

    visited.clear()
    assert not import_single_session(
        "claude", str(src), str(tmp_path / "dst-2"), "missing", cwd=None
    )
    assert visited == ["proj-a", "proj-b", "proj-pref"]


def test_import_claude_non_ascii_project_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src_projects = src / "projects"
    names = ["proj-日本", "proj-λ", "proj-é", "proj-z"]
    for name in names:
        (src_projects / name).mkdir(parents=True)
    (src_projects / "proj-日本" / "s1.jsonl").write_bytes(b"unicode")

    visited = _track_claude_project_visits(monkeypatch, src_projects)
    dst = tmp_path / "dst"
    assert import_single_session("claude", str(src), str(dst), "s1")
    assert visited == sorted(names)
    assert (dst / "projects" / "proj-日本" / "s1.jsonl").read_bytes() == b"unicode"


def test_import_claude_listdir_oserror_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    src_projects = src / "projects"
    (src_projects / "-srv-app").mkdir(parents=True)
    (src_projects / "-srv-app" / "s1.jsonl").write_bytes(b"data")

    real_listdir = os.listdir

    def failing_listdir(path: str | os.PathLike[str] = ".") -> list[str]:
        if os.fspath(path) == str(src_projects):
            raise PermissionError("denied")
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", failing_listdir)
    dst = tmp_path / "dst"
    assert not import_single_session("claude", str(src), str(dst), "s1", cwd="/srv/app")
    assert not (dst / "projects").exists()


def test_import_claude_rejects_symlinks_and_falls_through(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src_projects = src / "projects"
    src_projects.mkdir(parents=True)

    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "s1.jsonl").write_bytes(b"outside")
    (src_projects / "a-linked-dir").symlink_to(outside_dir)

    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_bytes(b"secret")
    b_dir = src_projects / "b-linked-file"
    b_dir.mkdir()
    (b_dir / "s1.jsonl").symlink_to(outside_file)

    c_dir = src_projects / "c-real"
    c_dir.mkdir()
    (c_dir / "s1.jsonl").write_bytes(b"real")

    dst = tmp_path / "dst"
    assert import_single_session("claude", str(src), str(dst), "s1")
    assert not (dst / "projects" / "a-linked-dir").exists()
    assert not (dst / "projects" / "b-linked-file").exists()
    assert (dst / "projects" / "c-real" / "s1.jsonl").read_bytes() == b"real"
