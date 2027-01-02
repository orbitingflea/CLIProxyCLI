"""Tests for the optional standalone terminal client (`cliproxycli-hook terminal`)."""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from cliproxycli.hook import terminal, terminal_sessions
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.state import EXIT_DAEMON_ERROR, EXIT_USAGE
from cliproxycli.hook.terminal import BASHRC_SOURCE_LINE, SNIPPET_REL, run_terminal

SRC_DIR = str((Path(__file__).resolve().parents[1] / "src").resolve())

_RECORDING_HOOK = f"""#!{sys.executable}
import json, sys
sys.path.insert(0, {SRC_DIR!r})
from cliproxycli.hook import terminal
from cliproxycli.hook.cli import main

argv = sys.argv[1:]
if (
    argv[:1] == ["terminal"]
    and len(argv) >= 2
    and argv[1] in ("codex", "claude", "agy")
):
    def _record(cfg, rest, env, **_):
        payload = {{
            "containers_dir": cfg.containers_root,
            "exec_args": rest,
            "terminal_active": (env or {{}}).get("CLI_PROXY_TERMINAL_ACTIVE"),
        }}
        print(json.dumps(payload), flush=True)
        if (env or {{}}).get("TEST_HOLD_OPEN") == "1":
            sys.stdin.read()
        return 0
    terminal.run_exec = _record
    sys.exit(
        terminal.run_terminal(
            {{}},
            argv[1:],
            (sys.stdin, sys.stdout, sys.stderr),
            None,
        )
    )
sys.exit(main(argv))
"""


def _write_agy_summaries(
    db_path: Path, col: str, rows: list[tuple[str, str | None]]
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            f"create table conversation_summaries "
            f"(conversation_id text primary key, {col} text)"
        )
        con.executemany("insert into conversation_summaries values (?, ?)", rows)
        con.commit()
    finally:
        con.close()


class _TerminalHarness:
    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.root = self.home / "custom root"
        self.other = self.home / "other work"
        self.other.mkdir()
        self.bin_dir = tmp_path / "bin"
        self.bin_dir.mkdir()
        self.hook = self.bin_dir / "cliproxycli-hook"
        self.hook.write_text(_RECORDING_HOOK, encoding="utf-8")
        self.hook.chmod(0o700)
        self.env: dict[str, str] = {
            "HOME": str(self.home),
            "PATH": f"{self.bin_dir}:/usr/bin:/bin",
            "PYTHONPATH": SRC_DIR,
            "CLIPROXYCLI_CONTAINERS_DIR": str(self.root),
            "CLIPROXYCLI_KEY": "test-client-key",
        }
        assert (
            hook_cli_main(
                ["terminal", "install"],
                env=self.env,
                out_stream=io.StringIO(),
                err_stream=io.StringIO(),
            )
            == 0
        )

    def run_inproc(
        self,
        *args: str,
        cwd: Path | None = None,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = {**self.env, **(extra_env or {})}
        out, err = io.StringIO(), io.StringIO()

        def _record(cfg: Any, rest: list[str], child_env: Any, **opts: Any) -> int:
            assert opts["require_import"]
            payload = {
                "containers_dir": cfg.containers_root,
                "exec_args": rest,
                "terminal_active": (child_env or {}).get("CLI_PROXY_TERMINAL_ACTIVE"),
            }
            out.write(json.dumps(payload) + "\n")
            return 0

        old_cwd = os.getcwd()
        os.chdir(cwd or self.home)
        try:
            with patch.object(terminal, "run_exec", _record):
                rc = run_terminal({}, list(args), (io.StringIO(""), out, err), env)
        finally:
            os.chdir(old_cwd)
        res = subprocess.CompletedProcess(
            list(args), rc, out.getvalue(), err.getvalue()
        )
        if check and rc != 0:
            raise subprocess.CalledProcessError(rc, list(args), res.stdout, res.stderr)
        return res

    def shell(
        self,
        *args: str,
        cwd: Path | None = None,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] in ("codex", "claude", "agy") and not extra_env:
            return self.run_inproc(*args, cwd=cwd, check=check)
        return self.bash_shell(*args, cwd=cwd, check=check, extra_env=extra_env)

    def bash_shell(
        self,
        *args: str,
        cwd: Path | None = None,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = {**self.env, **(extra_env or {})}
        return subprocess.run(
            ["bash", "--noprofile", "-ic", shlex.join(args)],
            cwd=cwd or self.home,
            env=env,
            capture_output=True,
            text=True,
            input="",
            check=check,
        )

    def launch_payload(self, *args: str, cwd: Path | None = None) -> dict[str, Any]:
        return json.loads(self.shell(*args, cwd=cwd).stdout)

    def launch(self, *args: str, cwd: Path | None = None) -> tuple[Path, list[str]]:
        payload = self.launch_payload(*args, cwd=cwd)
        cmd: list[str] = payload["exec_args"]
        return (
            self.root / cmd[cmd.index("--session-id") + 1],
            cmd[cmd.index("--") + 1 :],
        )

    def history(self, directory: Path, provider: str = "codex") -> str:
        native = str(uuid.uuid4())
        filename = {
            "codex": f"codex/sessions/2026/01/02/rollout-2026-01-02-{native}.jsonl",
            "claude": f"claude/projects/project/{native}.jsonl",
            "agy": f"gemini/antigravity-cli/conversations/{native}.db",
        }[provider]
        path = directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic history", encoding="utf-8")
        return native

    def claude_host_session(
        self, text: str = "synthetic history", sid: str | None = None
    ) -> tuple[str, Path]:
        native = sid or str(uuid.uuid4())
        source = self.home / ".claude/projects/work" / f"{native}.jsonl"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(text, encoding="utf-8")
        return native, source

    def pty_shell(
        self, cmd: str, payload: bytes, *, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        master, slave = os.openpty()
        try:
            os.write(master, payload)
            return subprocess.run(
                ["bash", "--noprofile", "-ic", cmd],
                env=self.env,
                cwd=cwd or self.other,
                stdin=slave,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        finally:
            os.close(master)
            os.close(slave)

    @contextlib.contextmanager
    def hold_open(self, *args: str) -> Generator[dict[str, Any]]:
        env = {**self.env, "TEST_HOLD_OPEN": "1"}
        with subprocess.Popen(
            [str(self.hook), "terminal", *args],
            env=env,
            cwd=self.home,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                assert proc.stdout is not None
                yield json.loads(proc.stdout.readline())
            finally:
                proc.kill()


@pytest.fixture
def harness(tmp_path: Path) -> _TerminalHarness:
    return _TerminalHarness(tmp_path)


def test_install_only_in_interactive_shells(harness: _TerminalHarness) -> None:
    subprocess.run(
        [str(harness.hook), "terminal", "install"],
        env=harness.env,
        check=True,
        capture_output=True,
        text=True,
    )
    rc_text = (harness.home / ".bashrc").read_text(encoding="utf-8")
    assert rc_text.count("cliproxycli/terminal.bashrc") == 1
    snippet = harness.home / SNIPPET_REL
    assert snippet.is_file()
    assert (snippet.stat().st_mode & 0o777) == 0o600
    result = subprocess.run(
        ["bash", "-c", ". ~/.bashrc; declare -F"],
        env=harness.env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout == ""
    assert not harness.root.exists()


def test_install_preserves_position_symlink_and_uninstall(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    target = dotfiles / "bashrc"
    line = BASHRC_SOURCE_LINE
    target.write_bytes(b"export EXAMPLE=1\n" + line + b"\n" + line + b"\nreturn 0\n")
    target.chmod(0o640)
    rc = home / ".bashrc"
    rc.symlink_to(target)

    out, err = io.StringIO(), io.StringIO()
    rc_code = hook_cli_main(
        ["--home", str(home), "terminal", "install", "--hook-bin", "/opt/my hook"],
        out_stream=out,
        err_stream=err,
    )
    assert rc_code == 0, err.getvalue()
    assert json.loads(out.getvalue())["installed"] is True
    assert rc.is_symlink()
    assert target.read_bytes() == b"export EXAMPLE=1\n" + line + b"\nreturn 0\n"
    assert (target.stat().st_mode & 0o777) == 0o640
    assert "'/opt/my hook' terminal codex" in (home / SNIPPET_REL).read_text("utf-8")

    out2, err2 = io.StringIO(), io.StringIO()
    assert (
        hook_cli_main(
            ["--home", str(home), "terminal", "uninstall"],
            out_stream=out2,
            err_stream=err2,
        )
        == 0
    )
    assert json.loads(out2.getvalue())["installed"] is False
    assert rc.is_symlink()
    assert target.read_bytes() == b"export EXAMPLE=1\nreturn 0\n"
    assert not (home / SNIPPET_REL).exists()


def test_init_outputs_bash_snippet() -> None:
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(["terminal", "init"], out_stream=out, err_stream=err)
    assert rc == 0, err.getvalue()
    snippet = out.getvalue()
    assert "CLI_PROXY_TERMINAL_ACTIVE" in snippet
    assert 'codex()  { cliproxycli-hook terminal codex "$@"; }' in snippet
    assert 'claude() { cliproxycli-hook terminal claude "$@"; }' in snippet
    assert 'agy()    { cliproxycli-hook terminal agy "$@"; }' in snippet


def test_scoped_history_and_arguments(harness: _TerminalHarness) -> None:
    a, _ = harness.launch("codex")
    b, _ = harness.launch("codex", "-C", "other work")
    assert a != b
    first = harness.history(a)
    second = harness.history(b)
    foreign = harness.history(harness.root / "t3-abc")

    here = harness.shell("codex", "resume").stdout
    assert first in here
    assert second not in here

    all_dirs = harness.shell("codex", "resume", "--all").stdout
    assert second in all_dirs
    assert foreign not in all_dirs

    path, cmd = harness.launch(
        "codex", "-m", "model", "resume", "--last", "quoted * $HOME"
    )
    assert path == a
    assert cmd == [
        "codex",
        "--no-daemon",
        "-m",
        "model",
        "resume",
        first,
        "quoted * $HOME",
    ]
    assert harness.launch("codex", "--cd=other work", "resume", "--last")[0] == b
    assert harness.launch("codex", "resume", second)[0] == b
    assert harness.shell("codex", "resume", foreign, check=False).returncode != 0


def test_concurrent_resume_is_rejected_before_hook(
    harness: _TerminalHarness,
) -> None:
    session, _ = harness.launch("codex")
    native = harness.history(session)
    fd = os.open(session, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        result = harness.shell("codex", "resume", native, check=False)
        assert result.returncode != 0
        assert "still running" in result.stderr
        assert result.stdout == ""
    finally:
        os.close(fd)
    assert harness.launch("codex", "resume", native)[0] == session


def test_claude_only_copies_confirmed_trust_for_this_directory(
    harness: _TerminalHarness,
) -> None:
    session, _ = harness.launch("claude")
    native = harness.history(session, "claude")
    config = "claude/.claude.json"
    trusted = {"hasTrustDialogAccepted": True}
    (session / config).write_text(
        json.dumps({"projects": {str(harness.home): trusted}, "other": 1}),
        encoding="utf-8",
    )
    assert harness.launch("claude", "-c", "hello") == (
        session,
        ["claude", "-r", native, "hello"],
    )
    new, _ = harness.launch("claude")
    assert json.loads((new / config).read_text(encoding="utf-8")) == {
        "projects": {str(harness.home): trusted}
    }
    assert harness.shell("claude", "-c", cwd=harness.other, check=False).returncode != 0


def test_agy_private_settings_and_onboarding(harness: _TerminalHarness) -> None:
    cli = Path("gemini/antigravity-cli")
    template = harness.root / "_templates" / cli / "settings.json"
    template.parent.mkdir(parents=True)
    template.write_text("{}", encoding="utf-8")
    session, _ = harness.launch("agy")
    native = harness.history(session, "agy")
    state = cli / "cache/onboarding.json"
    (session / state).parent.mkdir()
    (session / state).write_text(
        '{"onboardingComplete":true,"other":123}', encoding="utf-8"
    )
    assert native in harness.shell("agy", "conversations", "list").stdout
    assert harness.launch("agy", "-c")[1] == ["agy", "-r", native, "--no-server"]
    new, _ = harness.launch("agy")
    assert json.loads((new / state).read_text(encoding="utf-8")) == {
        "onboardingComplete": True
    }
    assert not (new / cli / "settings.json").samefile(template)


def test_legacy_import_uses_only_unclaimed_native_id(
    harness: _TerminalHarness,
) -> None:
    sid, _ = harness.claude_host_session()
    link = harness.root / "_by_native/claude" / sid
    link.parent.mkdir(parents=True)
    link.symlink_to(harness.root / "other-session")
    assert harness.shell("claude", "-r", sid, check=False).returncode != 0
    link.unlink()

    first = harness.launch_payload("claude", "-r", sid)["exec_args"]
    assert first[first.index("--resume") + 1] == sid
    retry = harness.launch_payload("claude", "-r", sid)["exec_args"]
    assert first == retry


def test_interactive_picker_forwards_selected_id(harness: _TerminalHarness) -> None:
    session, _ = harness.launch("codex")
    native = harness.history(session)
    result = harness.pty_shell("codex resume --all", b"1\n")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout[result.stdout.index("{") :])
    command: list[str] = payload["exec_args"]
    assert command[-2:] == ["resume", native]
    assert session.name in command
    assert command[command.index("--cwd") + 1] == str(harness.home)


def test_no_nested_shell_wrapping(harness: _TerminalHarness) -> None:
    out = harness.bash_shell(
        "declare", "-F", extra_env={"CLI_PROXY_TERMINAL_ACTIVE": "1"}
    ).stdout
    for name in ("codex", "claude", "agy"):
        assert name not in out


def test_rejects_incompatible_modes_before_hook(harness: _TerminalHarness) -> None:
    for args in [
        ("codex", "--remote=x"),
        ("codex", "--worktree"),
        ("claude", "--bg"),
        ("claude", "-w"),
        ("claude", "--session-id", "abc"),
        ("agy", "--server"),
        ("claude", "auth", "login"),
        ("claude", "mcp", "serve"),
        ("codex", "exec", "resume", "--last", "--ephemeral"),
        ("agy", "--hub"),
    ]:
        result = harness.shell(*args, check=False)
        assert result.returncode != 0, args
        assert result.stdout == "", args
    assert not harness.root.exists()


def test_ephemeral_runs_do_not_create_a_persistent_home(
    harness: _TerminalHarness,
) -> None:
    for args in [
        ("codex", "exec", "--ephemeral", "hello"),
        ("claude", "-p", "--no-session-persistence", "hello"),
    ]:
        command: list[str] = harness.launch_payload(*args)["exec_args"]
        assert "--session-id" not in command
        assert command[command.index("--lane") + 1] == "call"
    assert not harness.root.exists()


def test_codex_skips_subagents_and_preserves_argument_boundaries(
    harness: _TerminalHarness,
) -> None:
    directory, _ = harness.launch("codex")
    native = harness.history(directory)
    other = harness.history(directory)
    path = next(directory.rglob(f"*{other}.jsonl"))
    path.write_text(
        json.dumps({"payload": {"source": {"subagent": {}}}}), encoding="utf-8"
    )
    assert other not in harness.shell("codex", "resume").stdout
    payload = json.loads(
        harness.bash_shell(
            "codex",
            "-m",
            "demo",
            "-c",
            "a=b",
            "exec",
            "resume",
            "--last",
            "--",
            "--help",
        ).stdout
    )
    cmd: list[str] = payload["exec_args"]
    args = cmd[cmd.index("--") + 1 :]
    assert args[-4:] == ["resume", native, "--", "--help"]
    assert "a=b" in args


def test_codex_last_skips_newer_subagent_with_large_header(
    harness: _TerminalHarness,
) -> None:
    directory, _ = harness.launch("codex")
    parent = harness.history(directory)
    child = harness.history(directory)
    for timestamp, native, source in [
        (1, parent, "cli"),
        (2, child, {"subagent": {}}),
    ]:
        path = next(directory.rglob(f"*{native}.jsonl"))
        payload = {"id": native, "instructions": "x" * 70000, "source": source}
        path.write_text(
            json.dumps({"type": "session_meta", "payload": payload}) + "\n",
            encoding="utf-8",
        )
        os.utime(path, (timestamp, timestamp))
    assert harness.launch("codex", "resume", "--last")[1][-1] == parent
    listing = harness.shell("codex", "resume", "--all").stdout
    assert parent in listing
    assert child not in listing


def test_duplicate_agy_formats_represent_one_conversation(
    harness: _TerminalHarness,
) -> None:
    directory, _ = harness.launch("agy")
    native = harness.history(directory, "agy")
    next(directory.rglob("*.db")).with_suffix(".pb").write_bytes(b"old")
    assert harness.shell("agy", "conversations", "list").stdout.count(native) == 1
    assert harness.launch("agy", "-r", native)[0] == directory


def test_import_and_lock_survive_launcher_exec(harness: _TerminalHarness) -> None:
    sid, source = harness.claude_host_session("old")
    with harness.hold_open("claude", "-r", sid) as payload:
        argv: list[str] = payload["exec_args"]
        session = harness.root / argv[argv.index("--session-id") + 1]
        result = harness.shell("claude", "-r", sid, check=False)
        assert result.returncode != 0
        assert "still running" in result.stderr
        copy = session / "claude/projects/work" / source.name
        copy.parent.mkdir(parents=True)
        copy.write_text("imported", encoding="utf-8")
    cmd: list[str] = harness.launch_payload("claude", "-r", sid, cwd=harness.other)[
        "exec_args"
    ]
    assert session.name in cmd
    assert cmd[cmd.index("--cwd") + 1] == str(harness.home)
    assert "--resume" not in cmd


def test_help_and_version_passthrough_without_client_key(
    harness: _TerminalHarness,
) -> None:
    fake_codex = harness.bin_dir / "codex"
    fake_codex.write_text(
        f"#!{sys.executable}\nimport json, sys, os\n"
        "assert not any(k.startswith('CLIPROXYCLI_') for k in os.environ)\n"
        "print(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o700)
    fake_claude = harness.bin_dir / "claude"
    fake_claude.write_text(fake_codex.read_text(encoding="utf-8"), encoding="utf-8")
    fake_claude.chmod(0o700)

    harness.env.pop("CLIPROXYCLI_KEY", None)
    assert json.loads(harness.bash_shell("codex", "--help").stdout) == ["--help"]
    assert json.loads(harness.bash_shell("claude", "-v").stdout) == ["-v"]
    assert not harness.root.exists()


def test_missing_client_key_does_not_create_session_dir(tmp_path: Path) -> None:
    home = tmp_path / "h"
    home.mkdir()
    root = home / "containers"
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        ["--home", str(home), "--containers-dir", str(root), "terminal", "codex"],
        out_stream=out,
        err_stream=err,
        env={"HOME": str(home)},
    )
    assert rc == EXIT_USAGE
    assert json.loads(err.getvalue())["error"] == "missing_client_key"
    assert not root.exists()


def test_invalid_terminal_action_returns_usage_error() -> None:
    for argv in (["terminal"], ["terminal", "bogus"]):
        out, err = io.StringIO(), io.StringIO()
        rc = hook_cli_main(argv, out_stream=out, err_stream=err)
        assert rc == EXIT_USAGE
        assert out.getvalue() == ""
        assert json.loads(err.getvalue())["error"] == "invalid_terminal_action"


def test_terminal_help_exits_zero() -> None:
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(["terminal", "--help"], out_stream=out, err_stream=err)
    assert rc == 0
    assert "cliproxycli-hook" in out.getvalue()
    assert err.getvalue() == ""


def test_picker_cancel_invalid_and_eof(harness: _TerminalHarness) -> None:
    session, _ = harness.launch("codex")
    harness.history(session)
    for payload, expected_rc in [(b"\n", 0), (b"9\n", 1), (b"\x04", 130)]:
        res = harness.pty_shell("codex resume --all", payload)
        assert res.returncode == expected_rc, (payload, res.stdout, res.stderr)


def test_symlinked_settings_are_private(harness: _TerminalHarness) -> None:
    name = Path("gemini/antigravity-cli/settings.json")
    template = harness.root / "_templates" / name
    template.parent.mkdir(parents=True)
    source = harness.home / "shared.json"
    source.write_text('{"setting":true}')
    template.symlink_to(source)
    session, _ = harness.launch("agy")
    assert (session / name).read_bytes() == source.read_bytes()
    assert not (session / name).samefile(source)


@pytest.mark.parametrize(
    "provider,call,resume",
    [("codex", "exec", ["resume", "--last"]), ("claude", "-p", ["-c"])],
)
def test_last_selects_interactive_session(
    harness: _TerminalHarness, provider: str, call: str, resume: list[str]
) -> None:
    old, _ = harness.launch(provider)
    harness.history(old, provider)
    newer, _ = harness.launch(provider, call, "hi")
    sid = harness.history(newer, provider)
    assert harness.launch(provider, *resume)[0] == old
    if provider == "codex":
        assert harness.launch(provider, "exec", *resume)[0] == newer
    assert (
        harness.launch(provider, resume[0] if provider == "codex" else "-r", sid)[0]
        == newer
    )


@pytest.mark.parametrize("provider", ["codex", "claude"])
def test_legacy_cwd_with_linked_home(harness: _TerminalHarness, provider: str) -> None:
    link = harness.home.parent / "home-link"
    link.symlink_to(harness.home)
    harness.env["HOME"] = str(link)
    sid = str(uuid.uuid4())
    if provider == "codex":
        source = harness.home / ".codex/archived_sessions" / f"{sid}.jsonl"
        data = {"payload": {"cwd": str(harness.other)}}
    else:
        source = harness.home / ".claude/projects/work" / f"{sid}.jsonl"
        data = {"cwd": str(harness.other)}
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(data) + "\n")
    session, _ = harness.launch(
        provider, "resume" if provider == "codex" else "-r", sid
    )
    assert (session / ".terminal-cwd").read_text() == str(harness.other)


def test_failed_acquisition_is_collectible(harness: _TerminalHarness) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cliproxycli.hook", "terminal", "codex"],
        check=False,
        cwd=harness.home,
        env={**harness.env, "CLIPROXYCLI_URL": "http://127.0.0.1:1"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert list(harness.root.glob("term-codex-*/.ephemeral"))


def test_missing_cd_reports_plain_text_without_creating_session(
    harness: _TerminalHarness,
) -> None:
    for args in (
        ("codex", "-C", "does-not-exist"),
        ("codex", "-C", "does-not-exist", "resume", "--last"),
    ):
        result = harness.shell(*args, check=False)
        assert result.returncode == 1, args
        assert "Working directory unavailable" in result.stderr, args
        assert result.stdout == "", args
    assert not harness.root.exists()


def test_local_io_error_surfaces_as_hook_io_error(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("file", encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        [
            "--home",
            str(home),
            "--containers-dir",
            str(blocked),
            "terminal",
            "codex",
        ],
        out_stream=out,
        err_stream=err,
        env={"HOME": str(home), "CLIPROXYCLI_KEY": "test-client-key"},
    )
    assert rc == EXIT_DAEMON_ERROR
    assert out.getvalue() == ""
    assert json.loads(err.getvalue())["error"] == "hook_io_error"


def test_isolation_flags_not_duplicated_and_agy_acp_omits_no_server(
    harness: _TerminalHarness,
) -> None:
    _, codex_cmd = harness.launch("codex", "--no-daemon")
    assert codex_cmd.count("--no-daemon") == 1
    _, agy_cmd = harness.launch("agy", "--no-server")
    assert agy_cmd.count("--no-server") == 1
    _, acp_cmd = harness.launch("agy", "acp")
    assert "--no-server" not in acp_cmd


@pytest.mark.parametrize("provider", ["codex", "claude", "agy"])
def test_tty_picker_displays_session_title(
    harness: _TerminalHarness, provider: str
) -> None:
    session, _ = harness.launch(provider)
    native = harness.history(session, provider)
    expected_title = f"Title for {provider}"
    if provider == "codex":
        (session / "codex/session_index.jsonl").write_text(
            json.dumps({"id": native, "thread_name": "Before rename"})
            + "\n"
            + json.dumps({"id": native, "thread_name": expected_title})
            + "\n",
            encoding="utf-8",
        )
        cmd = "codex resume"
    elif provider == "claude":
        (session / "claude/history.jsonl").write_text(
            json.dumps({"sessionId": native, "display": expected_title})
            + "\n"
            + json.dumps({"sessionId": native, "display": "Second prompt"})
            + "\n",
            encoding="utf-8",
        )
        cmd = "claude -r"
    else:
        _write_agy_summaries(
            session / "gemini/antigravity-cli/conversation_summaries.db",
            "title",
            [(native, expected_title)],
        )
        cmd = "agy conversations list"
    master, slave = os.openpty()
    try:
        if provider != "agy":
            os.write(master, b"\n")
        res = subprocess.run(
            ["bash", "--noprofile", "-ic", cmd],
            env=harness.env,
            cwd=harness.home,
            stdin=slave,
            stdout=slave,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )
        os.close(slave)
        slave = -1
        chunks: list[bytes] = []
        while True:
            try:
                data = os.read(master, 4096)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
    finally:
        os.close(master)
        if slave >= 0:
            os.close(slave)
    output = b"".join(chunks).decode("utf-8", errors="replace")
    assert res.returncode == 0, (output, res.stderr)
    assert expected_title in output


def test_codex_include_non_interactive_selects_scripted_last(
    harness: _TerminalHarness,
) -> None:
    interactive, _ = harness.launch("codex")
    harness.history(interactive, "codex")
    scripted, _ = harness.launch("codex", "exec", "hi")
    harness.history(scripted, "codex")
    assert harness.launch("codex", "resume", "--last")[0] == interactive
    assert (
        harness.launch("codex", "resume", "--last", "--include-non-interactive")[0]
        == scripted
    )
    assert (
        harness.launch("codex", "resume", "--last", "--", "--include-non-interactive")[
            0
        ]
        == interactive
    )


def test_print_prompts_not_rejected_as_unsupported_commands(
    harness: _TerminalHarness,
) -> None:
    for args in (
        ("claude", "-p", "login"),
        ("claude", "-p", "server"),
        ("claude", "-p", "daemon"),
        ("claude", "login"),
        ("agy", "-p", "server"),
    ):
        _, cmd = harness.launch(*args)
        assert cmd[0] == args[0], args


def test_isolation_flags_added_when_matching_token_follows_double_dash(
    harness: _TerminalHarness,
) -> None:
    _, codex_cmd = harness.launch("codex", "--", "--no-daemon")
    assert codex_cmd == ["codex", "--no-daemon", "--", "--no-daemon"]
    _, agy_cmd = harness.launch("agy", "--", "--no-server")
    assert agy_cmd == ["agy", "--no-server", "--", "--no-server"]


def test_rejects_claude_rc_and_daemon_run(harness: _TerminalHarness) -> None:
    for args in (
        ("claude", "--rc"),
        ("claude", "--rc=demo"),
        ("claude", "--cloud", "hi"),
        ("claude", "daemon", "run"),
        ("claude", "daemon"),
        ("claude", "remote-control", "-c"),
        ("claude", "agents", "--resume", "x"),
        ("claude", "auth", "login", "-c"),
        ("claude", "-c", "auth", "login"),
        ("claude", "-r", "00000000-0000-0000-0000-000000000000", "setup-token"),
        ("claude", "-c", "agents"),
        ("agy", "server", "-c"),
        ("agy", "-c", "server"),
        ("agy", "-c", "login"),
    ):
        res = harness.shell(*args, check=False)
        assert res.returncode == 1, args
        assert "is unsupported" in res.stderr, args
        assert res.stdout == "", args
    assert not harness.root.exists()


def test_symlinked_home_claude_json_seeds_trust(harness: _TerminalHarness) -> None:
    dotfiles = harness.home / "dotfiles"
    dotfiles.mkdir()
    real_cfg = dotfiles / "claude.json"
    trusted = {"hasTrustDialogAccepted": True}
    real_cfg.write_text(
        json.dumps({"projects": {str(harness.home): trusted}}), encoding="utf-8"
    )
    (harness.home / ".claude.json").symlink_to(real_cfg)
    session, _ = harness.launch("claude")
    assert json.loads((session / "claude/.claude.json").read_text("utf-8")) == {
        "projects": {str(harness.home): trusted}
    }


def test_unreadable_or_overlong_cd_reports_working_directory_unavailable(
    harness: _TerminalHarness,
) -> None:
    locked = harness.home / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        for target in (str(locked / "child"), "a" * 300):
            res = harness.shell("codex", "-C", target, check=False)
            assert res.returncode == 1, target
            assert "Working directory unavailable" in res.stderr, target
            assert res.stdout == "", target
    finally:
        locked.chmod(0o700)
    assert not harness.root.exists()


def test_existing_import_dir_without_marker_not_marked_ephemeral(
    harness: _TerminalHarness,
) -> None:
    sid, _ = harness.claude_host_session()
    existing = harness.root / f"term-claude-import-{sid}"
    existing.mkdir(parents=True)
    keep = existing / "precious.txt"
    keep.write_text("keep", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "cliproxycli.hook", "terminal", "claude", "-r", sid],
        check=False,
        cwd=harness.home,
        env={**harness.env, "CLIPROXYCLI_URL": "http://127.0.0.1:1"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert not (existing / ".ephemeral").exists()
    assert keep.read_text(encoding="utf-8") == "keep"


def test_seeding_never_writes_through_symlinks_in_reused_import_dir(
    harness: _TerminalHarness,
) -> None:
    outside = harness.home / "outside"
    outside.mkdir()
    victim = outside / "victim.json"
    victim.write_text('{"untouched":true}', encoding="utf-8")

    (harness.home / ".claude.json").write_text(
        json.dumps({"projects": {str(harness.home): {"hasTrustDialogAccepted": True}}}),
        encoding="utf-8",
    )
    csid, _ = harness.claude_host_session("history")
    cdir = harness.root / f"term-claude-import-{csid}"
    (cdir / "claude").mkdir(parents=True)
    (cdir / "claude/.claude.json").symlink_to(victim)
    harness.launch("claude", "-r", csid)
    assert victim.read_text(encoding="utf-8") == '{"untouched":true}'

    tpl = harness.root / "_templates/gemini/antigravity-cli/settings.json"
    tpl.parent.mkdir(parents=True)
    tpl.write_text('{"seeded":true}', encoding="utf-8")
    onboard = harness.home / ".gemini/antigravity-cli/cache/onboarding.json"
    onboard.parent.mkdir(parents=True)
    onboard.write_text('{"onboardingComplete":true}', encoding="utf-8")
    asid = str(uuid.uuid4())
    asource = harness.home / f".gemini/antigravity-cli/conversations/{asid}.db"
    asource.parent.mkdir(parents=True)
    asource.write_text("history", encoding="utf-8")
    adir = harness.root / f"term-agy-import-{asid}"
    adir.mkdir(parents=True)
    (adir / "gemini").symlink_to(outside)
    harness.launch("agy", "-r", asid)
    assert not (outside / "antigravity-cli").exists()


def test_agy_template_symlink_to_private_path_is_not_copied(
    harness: _TerminalHarness,
) -> None:
    other, _ = harness.launch("agy")
    (other / "gemini").mkdir(exist_ok=True)
    other_secret = other / "gemini/secret.json"
    other_secret.write_text('{"secret":"other-session"}', encoding="utf-8")
    home_secret = harness.home / ".gemini/secret.json"
    home_secret.parent.mkdir(parents=True, exist_ok=True)
    home_secret.write_text('{"secret":"home"}', encoding="utf-8")
    lease_secret = harness.root / "_leases/secret.json"
    lease_secret.parent.mkdir(parents=True, exist_ok=True)
    lease_secret.write_text('{"secret":"lease"}', encoding="utf-8")

    tpl = harness.root / "_templates/gemini/antigravity-cli/settings.json"
    tpl.parent.mkdir(parents=True, exist_ok=True)
    for target in (other_secret, home_secret, lease_secret):
        tpl.unlink(missing_ok=True)
        tpl.symlink_to(target)
        session, _ = harness.launch("agy")
        assert not (session / "gemini/antigravity-cli/settings.json").exists(), target


@pytest.mark.parametrize(
    "provider,call_import,interactive_last",
    [
        ("codex", ["exec", "resume"], ["resume", "--last"]),
        ("claude", ["-p", "-r"], ["-c"]),
    ],
)
def test_legacy_call_import_uses_call_prefix_and_preserves_interactive_last(
    harness: _TerminalHarness,
    provider: str,
    call_import: list[str],
    interactive_last: list[str],
) -> None:
    interactive, _ = harness.launch(provider)
    harness.history(interactive, provider)
    sid = str(uuid.uuid4())
    if provider == "codex":
        src = harness.home / ".codex/sessions/2026/01/02" / f"rollout-{sid}.jsonl"
        src.parent.mkdir(parents=True)
        src.write_text(
            json.dumps({"payload": {"cwd": str(harness.home)}}) + "\n",
            encoding="utf-8",
        )
    else:
        harness.claude_host_session(
            json.dumps({"cwd": str(harness.home)}) + "\n", sid=sid
        )
    imported, _ = harness.launch(provider, *call_import, sid)
    harness.history(imported, provider)
    assert harness.launch(provider, *interactive_last)[0] == interactive
    assert (
        harness.launch(provider, "resume" if provider == "codex" else "-r", sid)[0]
        == imported
    )


def test_concurrent_cross_lane_legacy_import_shares_lock(
    harness: _TerminalHarness,
) -> None:
    sid, _ = harness.claude_host_session("old")
    with harness.hold_open("claude", "-p", "-r", sid):
        res = harness.shell("claude", "-r", sid, check=False)
        assert res.returncode == 1
        assert "still running" in res.stderr


def test_legacy_agy_import_recovers_workspace_cwd(harness: _TerminalHarness) -> None:
    sid = str(uuid.uuid4())
    cli = harness.home / ".gemini/antigravity-cli"
    conv = cli / "conversations" / f"{sid}.db"
    conv.parent.mkdir(parents=True)
    conv.write_text("synthetic history", encoding="utf-8")
    _write_agy_summaries(
        cli / "conversation_summaries.db",
        "workspace_uris",
        [(sid, json.dumps([harness.other.as_uri()]))],
    )
    session, _ = harness.launch("agy", "-r", sid, cwd=harness.home)
    assert (session / ".terminal-cwd").read_text(encoding="utf-8") == str(harness.other)


def test_legacy_agy_import_skips_missing_workspace_uris(
    harness: _TerminalHarness,
) -> None:
    cli = harness.home / ".gemini/antigravity-cli"
    (cli / "conversations").mkdir(parents=True)
    sid_second = str(uuid.uuid4())
    sid_gone = str(uuid.uuid4())
    for sid in (sid_second, sid_gone):
        (cli / "conversations" / f"{sid}.db").write_text("history", encoding="utf-8")
    missing_uri = (harness.home / "deleted-project").as_uri()
    _write_agy_summaries(
        cli / "conversation_summaries.db",
        "workspace_uris",
        [
            (sid_second, json.dumps([missing_uri, harness.other.as_uri()])),
            (sid_gone, json.dumps([missing_uri])),
        ],
    )

    session_second, _ = harness.launch("agy", "-r", sid_second, cwd=harness.home)
    assert (session_second / ".terminal-cwd").read_text(encoding="utf-8") == str(
        harness.other
    )
    session_gone, _ = harness.launch("agy", "-r", sid_gone, cwd=harness.home)
    assert (session_gone / ".terminal-cwd").read_text(encoding="utf-8") == str(
        harness.home
    )


def test_retry_import_updates_call_marker_to_matching_lane(
    harness: _TerminalHarness,
) -> None:
    interactive, _ = harness.launch("claude")
    harness.history(interactive, "claude")

    cwd_line = json.dumps({"cwd": str(harness.home)}) + "\n"
    sid1, _ = harness.claude_host_session(cwd_line)
    harness.launch("claude", "-p", "-r", sid1)
    retried_interactive, _ = harness.launch("claude", "-r", sid1)
    harness.history(retried_interactive, "claude")
    assert harness.launch("claude", "-c")[0] == retried_interactive

    sid2, _ = harness.claude_host_session(cwd_line)
    harness.launch("claude", "-r", sid2)
    retried_call, _ = harness.launch("claude", "-p", "-r", sid2)
    harness.history(retried_call, "claude")
    assert harness.launch("claude", "-c")[0] == retried_interactive


def test_only_the_histories_of_the_folder_are_read(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    here, _ = harness.launch("claude")
    harness.history(here, "claude")
    there, _ = harness.launch("claude", cwd=harness.other)
    harness.history(there, "claude")
    read: list[Path] = []
    history = terminal_sessions.history
    monkeypatch.setattr(
        terminal_sessions,
        "history",
        lambda d, p, n=None: read.append(d) or history(d, p, n),
    )
    assert harness.launch("claude", "-c")[0] == here
    assert here in read and there not in read
    new, _ = harness.launch("claude")
    assert new not in (here, there) and there not in read


def test_history_and_legacy_cwd_enforce_provider_suffixes_and_nonempty_files(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = str(uuid.uuid4())
    cl_dir = harness.root / "term-claude-1"
    (cl_dir / "claude/projects/a").mkdir(parents=True)
    (cl_dir / f"claude/projects/a/{sid}.db").write_text("wrong", encoding="utf-8")
    assert terminal_sessions.history(cl_dir, "claude") == {}

    ag_dir = harness.root / "term-agy-1"
    (ag_dir / "gemini/antigravity-cli/conversations").mkdir(parents=True)
    (ag_dir / f"gemini/antigravity-cli/conversations/{sid}.jsonl").write_text(
        "wrong", encoding="utf-8"
    )
    assert terminal_sessions.history(ag_dir, "agy") == {}

    (harness.home / ".claude/projects/a").mkdir(parents=True)
    (harness.home / ".claude/projects/b").mkdir(parents=True)
    (harness.home / f".claude/projects/a/{sid}.jsonl").write_text("", encoding="utf-8")
    (harness.home / f".claude/projects/b/{sid}.jsonl").write_text(
        json.dumps({"cwd": str(harness.other)}) + "\n", encoding="utf-8"
    )
    assert (
        terminal_sessions.legacy_cwd(harness.home, harness.root, "claude", sid)
        == harness.other
    )

    ag_conv = harness.home / ".gemini/antigravity-cli/conversations"
    ag_conv.mkdir(parents=True)
    (ag_conv / f"{sid}.jsonl").write_text("wrong", encoding="utf-8")
    with pytest.raises(terminal_sessions.TerminalError):
        terminal_sessions.legacy_cwd(harness.home, harness.root, "agy", sid)
    (ag_conv / f"{sid}.db").write_text("", encoding="utf-8")
    (ag_conv / f"{sid}.pb").write_bytes(b"ok")
    _write_agy_summaries(
        harness.home / ".gemini/antigravity-cli/conversation_summaries.db",
        "workspace_uris",
        [(sid, json.dumps([harness.other.as_uri()]))],
    )
    assert (
        terminal_sessions.legacy_cwd(harness.home, harness.root, "agy", sid)
        == harness.other
    )

    sid_vanish = str(uuid.uuid4())
    sid_keep = str(uuid.uuid4())
    vanish = cl_dir / f"claude/projects/a/{sid_vanish}.jsonl"
    keep = cl_dir / f"claude/projects/a/{sid_keep}.jsonl"
    vanish.write_text("bye", encoding="utf-8")
    keep.write_text("stay", encoding="utf-8")
    orig_stat = Path.stat

    def vanish_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == vanish:
            raise FileNotFoundError(str(self))
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", vanish_stat)
    assert list(terminal_sessions.history(cl_dir, "claude")) == [sid_keep]


def _write_transcript(
    directory: Path,
    provider: str,
    native: str,
    *,
    secondary: bool = False,
    payload: str = "synthetic history",
) -> Path:
    if provider == "codex":
        rel = (
            f"codex/archived_sessions/{native}.jsonl"
            if secondary
            else f"codex/sessions/2026/01/02/rollout-2026-01-02-{native}.jsonl"
        )
    elif provider == "claude":
        rel = f"claude/projects/{'other' if secondary else 'work'}/{native}.jsonl"
    else:
        rel = (
            f"gemini/antigravity-cli/conversations/{native}"
            f"{'.pb' if secondary else '.db'}"
        )
    path = directory / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path


@pytest.mark.parametrize("provider", ["codex", "claude", "agy"])
def test_explicit_uuid_choose_skips_non_matching_and_preserves_latest_mtime(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    target_dir, _ = harness.launch(provider)
    other_dir, _ = harness.launch(provider, cwd=harness.other)
    target = str(uuid.uuid4())
    for directory in (target_dir, other_dir):
        harness.history(directory, provider)
        harness.history(directory, provider)

    older = _write_transcript(target_dir, provider, target)
    newer = _write_transcript(target_dir, provider, target, secondary=True)
    os.utime(older, (1000, 1000))
    os.utime(newer, (2000, 2000))
    expected_mtime = newer.stat().st_mtime_ns

    checked_mtime: list[Path] = []
    orig_mtime = terminal_sessions._transcript_mtime

    def spy_mtime(path: Path, prov: str) -> int | None:
        checked_mtime.append(path)
        return orig_mtime(path, prov)

    checked_subagent: list[Path] = []
    orig_subagent = terminal_sessions._is_codex_subagent

    def spy_subagent(path: Path) -> bool:
        checked_subagent.append(path)
        return orig_subagent(path)

    monkeypatch.setattr(terminal_sessions, "_transcript_mtime", spy_mtime)
    monkeypatch.setattr(terminal_sessions, "_is_codex_subagent", spy_subagent)

    row = terminal_sessions.choose(
        harness.root.resolve(),
        provider,
        terminal_sessions.Invocation(resume=target),
        in_stream=io.StringIO(),
        out_stream=io.StringIO(),
    )
    assert row is not None
    assert row.directory == target_dir.resolve()
    assert row.native == target
    assert row.modified == expected_mtime
    assert set(checked_mtime) == {older.resolve(), newer.resolve()}
    if provider == "codex":
        assert set(checked_subagent) == {older.resolve(), newer.resolve()}
    else:
        assert checked_subagent == []


@pytest.mark.parametrize("provider", ["codex", "claude", "agy"])
def test_explicit_uuid_choose_preserves_duplicate_id_ambiguity(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    first, _ = harness.launch(provider)
    second, _ = harness.launch(provider, cwd=harness.other)
    third, _ = harness.launch(provider)
    shared = str(uuid.uuid4())
    for directory in (first, second, third):
        harness.history(directory, provider)
    first_file = _write_transcript(first, provider, shared)
    second_file = _write_transcript(second, provider, shared)

    checked: list[Path] = []
    orig_mtime = terminal_sessions._transcript_mtime

    def spy_mtime(path: Path, prov: str) -> int | None:
        checked.append(path)
        return orig_mtime(path, prov)

    monkeypatch.setattr(terminal_sessions, "_transcript_mtime", spy_mtime)
    with pytest.raises(terminal_sessions.TerminalError, match="Ambiguous"):
        terminal_sessions.choose(
            harness.root.resolve(),
            provider,
            terminal_sessions.Invocation(resume=shared),
            in_stream=io.StringIO(),
            out_stream=io.StringIO(),
        )
    assert set(checked) == {first_file.resolve(), second_file.resolve()}


def test_explicit_uuid_choose_rejects_codex_subagent_and_skips_others(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, _ = harness.launch("codex")
    harness.history(directory, "codex")
    subagent_id = str(uuid.uuid4())
    subagent_file = _write_transcript(
        directory,
        "codex",
        subagent_id,
        payload=json.dumps({"payload": {"source": {"subagent": {}}}}),
    )

    checked: list[Path] = []
    orig_subagent = terminal_sessions._is_codex_subagent

    def spy_subagent(path: Path) -> bool:
        checked.append(path)
        return orig_subagent(path)

    monkeypatch.setattr(terminal_sessions, "_is_codex_subagent", spy_subagent)
    assert (
        terminal_sessions.choose(
            harness.root.resolve(),
            "codex",
            terminal_sessions.Invocation(resume=subagent_id),
            in_stream=io.StringIO(),
            out_stream=io.StringIO(),
        )
        is None
    )
    assert checked == [subagent_file.resolve()]


@pytest.mark.parametrize("provider", ["codex", "claude", "agy"])
def test_explicit_uuid_choose_rejects_symlinks_and_handles_missing_ids(
    harness: _TerminalHarness, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    outside = harness.home / "outside.transcript"
    outside.write_text("external", encoding="utf-8")

    sym_dir, _ = harness.launch(provider)
    harness.history(sym_dir, provider)
    sym_id = str(uuid.uuid4())
    sym_path = _write_transcript(sym_dir, provider, sym_id)
    sym_path.unlink()
    sym_path.symlink_to(outside)

    dir_sym_container, _ = harness.launch(provider)
    dir_sym_id = str(uuid.uuid4())
    outside_dir = harness.home / "outside-dir"
    outside_dir.mkdir(exist_ok=True)
    if provider == "codex":
        (outside_dir / f"rollout-{dir_sym_id}.jsonl").write_text("ext", "utf-8")
        (dir_sym_container / "codex").mkdir(parents=True)
        (dir_sym_container / "codex/sessions").symlink_to(outside_dir)
    elif provider == "claude":
        (outside_dir / f"{dir_sym_id}.jsonl").write_text("ext", "utf-8")
        (dir_sym_container / "claude/projects").mkdir(parents=True)
        (dir_sym_container / "claude/projects/work").symlink_to(outside_dir)
    else:
        (outside_dir / f"{dir_sym_id}.db").write_text("ext", "utf-8")
        (dir_sym_container / "gemini/antigravity-cli").mkdir(parents=True)
        (dir_sym_container / "gemini/antigravity-cli/conversations").symlink_to(
            outside_dir
        )

    root = harness.root.resolve()
    for rejected in (sym_id, dir_sym_id):
        assert (
            terminal_sessions.choose(
                root,
                provider,
                terminal_sessions.Invocation(resume=rejected),
                in_stream=io.StringIO(),
                out_stream=io.StringIO(),
            )
            is None
        )

    # Symlinked copy in sym_dir must not make a valid copy ambiguous.
    real_dir, _ = harness.launch(provider)
    _write_transcript(real_dir, provider, sym_id)
    chosen = terminal_sessions.choose(
        root,
        provider,
        terminal_sessions.Invocation(resume=sym_id),
        in_stream=io.StringIO(),
        out_stream=io.StringIO(),
    )
    assert chosen is not None
    assert chosen.directory == real_dir.resolve()

    checked: list[Path] = []
    orig_mtime = terminal_sessions._transcript_mtime
    monkeypatch.setattr(
        terminal_sessions,
        "_transcript_mtime",
        lambda path, prov: checked.append(path) or orig_mtime(path, prov),
    )
    for missing in (str(uuid.uuid4()), "not-a-uuid", "*", "../escape"):
        assert (
            terminal_sessions.choose(
                root,
                provider,
                terminal_sessions.Invocation(resume=missing),
                in_stream=io.StringIO(),
                out_stream=io.StringIO(),
            )
            is None
        )
        assert terminal_sessions.history(real_dir.resolve(), provider, missing) == {}
    assert checked == []


def test_terminal_sessions_ignores_vanishing_cwd_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent removal of a terminal container before read does not crash."""
    root = tmp_path / "containers"
    vanishing = root / "term-claude-vanishing"
    vanishing.mkdir(parents=True)
    marker = vanishing / ".terminal-cwd"
    marker.write_bytes(str(tmp_path).encode())

    orig_read = terminal_sessions.read_regular_bytes

    def _vanish_then_read(path: str, *, follow_symlinks: bool = False) -> bytes | None:
        if path == str(marker):
            marker.unlink(missing_ok=True)
        return orig_read(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(terminal_sessions, "read_regular_bytes", _vanish_then_read)
    with pytest.raises(terminal_sessions.TerminalError, match="No matching"):
        terminal_sessions.choose(
            root,
            "claude",
            terminal_sessions.Invocation(resume="last", cwd=tmp_path),
            in_stream=io.StringIO(),
            out_stream=io.StringIO(),
        )


def test_titles_for_dir_retains_only_wanted_truncated_titles(tmp_path: Path) -> None:
    """Title lookup retains only requested sessions truncated to 72 characters."""
    long_keep = "A" * 200
    long_later = "B" * 200
    long_skip = "X" * 2000

    cl_dir = tmp_path / "term-claude-1"
    (cl_dir / "claude").mkdir(parents=True)
    (cl_dir / "claude/history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"sessionId": "skip-1", "display": long_skip}),
                json.dumps({"sessionId": "keep-1", "display": long_keep}),
                json.dumps({"sessionId": "keep-1", "display": long_later}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cl_titles = terminal_sessions._titles_for_dir(cl_dir, "claude", {"keep-1"})
    assert cl_titles == {"keep-1": long_keep[:72]}

    cx_dir = tmp_path / "term-codex-1"
    (cx_dir / "codex").mkdir(parents=True)
    (cx_dir / "codex/session_index.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "skip-1", "thread_name": long_skip}),
                json.dumps({"id": "keep-1", "thread_name": long_keep}),
                json.dumps({"id": "keep-1", "thread_name": long_later}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cx_titles = terminal_sessions._titles_for_dir(cx_dir, "codex", {"keep-1"})
    assert cx_titles == {"keep-1": long_later[:72]}

    ag_dir = tmp_path / "term-agy-1"
    db_path = ag_dir / "gemini/antigravity-cli/conversation_summaries.db"
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as con:
        con.execute(
            "create table conversation_summaries (conversation_id text, title text)"
        )
        con.execute(
            "insert into conversation_summaries values (?, ?)", ("skip-1", long_skip)
        )
        con.execute(
            "insert into conversation_summaries values (?, ?)", ("keep-1", long_keep)
        )
    ag_titles = terminal_sessions._titles_for_dir(ag_dir, "agy", {"keep-1"})
    assert ag_titles == {"keep-1": long_keep[:72]}


def test_choose_resume_last_skips_concurrent_terminal_call_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume-last skips a container marked `.terminal-call` during discovery."""
    root = tmp_path / "containers"
    cwd = tmp_path / "proj"
    cwd.mkdir()

    interactive = root / "term-claude-interactive"
    (interactive / "claude/projects/p").mkdir(parents=True)
    (interactive / ".terminal-cwd").write_bytes(str(cwd).encode())
    old_id = "11111111-1111-1111-1111-111111111111"
    old_file = interactive / "claude/projects/p" / f"{old_id}.jsonl"
    old_file.write_text("{}\n", encoding="utf-8")
    os.utime(old_file, (1_000, 1_000))

    raced = root / "term-claude-raced"
    (raced / "claude/projects/p").mkdir(parents=True)
    (raced / ".terminal-cwd").write_bytes(str(cwd).encode())
    new_id = "22222222-2222-2222-2222-222222222222"
    new_file = raced / "claude/projects/p" / f"{new_id}.jsonl"
    new_file.write_text("{}\n", encoding="utf-8")
    os.utime(new_file, (2_000, 2_000))

    orig_history = terminal_sessions.history

    def _race_history(
        directory: Path, provider: str, native_id: str | None = None
    ) -> dict[str, int]:
        if directory == raced:
            (raced / ".terminal-call").write_bytes(b"")
        return orig_history(directory, provider, native_id)

    monkeypatch.setattr(terminal_sessions, "history", _race_history)
    chosen = terminal_sessions.choose(
        root,
        "claude",
        terminal_sessions.Invocation(resume="last", cwd=cwd),
        in_stream=io.StringIO(),
        out_stream=io.StringIO(),
    )
    assert chosen is not None
    assert chosen.directory == interactive
    assert chosen.native == old_id
