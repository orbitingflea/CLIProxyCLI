"""Pure CLI argument parser for persistent terminal session routing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

_RESUME_FLAGS = frozenset({"-r", "--resume", "--conversation", "-c", "--continue"})


@dataclass(frozen=True)
class _CliSpec:
    value_flags: frozenset[str]
    unsupported_flags: frozenset[str]
    unsupported_commands: frozenset[str]
    isolation_flag: str = ""


def _flag_set(spec: str) -> frozenset[str]:
    return frozenset(spec.split())


_UNSUPPORTED_FLAGS = _flag_set(
    "--remote --remote-agent --server --fork-session --cloud"
    " --bg --background --hub --worktree --remote-control"
)
_COMMON_UNSUPPORTED_CMDS = frozenset({"agents", "remote-control", "mcp serve"})
_COMMON_VALUE_FLAGS = _flag_set(
    "--model --output-format --input-format --effort --settings"
)
_CLI_SPECS: dict[str, _CliSpec] = {
    "codex": _CliSpec(
        value_flags=_flag_set(
            "-c --config -m --model -p --profile -C --cd -s --sandbox"
            " -a --ask-for-approval -i --image --add-dir --enable --disable"
            " --color --output-schema -o --output-last-message"
        ),
        unsupported_flags=_UNSUPPORTED_FLAGS,
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("login logout fork cloud app-server"),
        isolation_flag="--no-daemon",
    ),
    "claude": _CliSpec(
        value_flags=_COMMON_VALUE_FLAGS
        | _flag_set(
            "--permission-mode --agent --system-prompt"
            " --append-system-prompt --add-dir --name -n"
        ),
        unsupported_flags=_UNSUPPORTED_FLAGS | _flag_set("-w --session-id --rc"),
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("auth setup-token daemon"),
    ),
    "agy": _CliSpec(
        value_flags=_COMMON_VALUE_FLAGS
        | _flag_set("-p --print --prompt --prompt-interactive -i --mode --project"),
        unsupported_flags=_UNSUPPORTED_FLAGS,
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("login logout server agentview"),
        isolation_flag="--no-server",
    ),
}


class TerminalError(Exception):
    """Controlled exit from the interactive terminal launcher."""

    def __init__(self, message: str = "", *, code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class Invocation:
    """Normalized provider CLI invocation parsed for terminal session routing."""

    args: list[str] = field(default_factory=list)
    cwd: Path | None = None
    lane: str = "long"
    model: str = ""
    resume: str = ""
    ephemeral: bool = False
    everywhere: bool = False
    include_non_interactive: bool = False
    insert_at: int = 0


class _ArgParser:
    def __init__(self, provider: str, args: Sequence[str]) -> None:
        self.provider = provider
        self.codex = provider == "codex"
        self.spec = _CLI_SPECS[provider]
        self.args = args
        self.request = Invocation()
        self.words: list[str] = []
        self.idx = 0
        self.has_isolation_flag = False

    def _consume_value(self, key: str, sep: str, value: str) -> None:
        start = self.idx - 1
        if not sep:
            if self.idx == len(self.args):
                raise TerminalError(f"{key} needs a value")
            value = self.args[self.idx]
            self.idx += 1
        if key in ("-C", "--cd"):
            try:
                path = Path(value).expanduser().resolve()
                if path.is_dir():
                    self.request.cwd = path
                    return
            except OSError:
                path = Path(value)
            raise TerminalError(f"Working directory unavailable: {str(path)!r}")
        if key in ("-m", "--model"):
            self.request.model = value
        self.request.args.extend(self.args[start : self.idx])

    def _consume_resume(self, key: str, sep: str, value: str) -> None:
        if self.request.resume:
            raise TerminalError("Choose one conversation to resume")
        if key in ("-c", "--continue"):
            self.request.resume = "last"
            return
        if (
            not sep
            and self.idx < len(self.args)
            and not self.args[self.idx].startswith("-")
        ):
            value = self.args[self.idx]
            self.idx += 1
        self.request.resume = value or "pick"

    def _handle_flag(self, arg: str) -> bool:
        key, sep, value = arg.partition("=")
        if self.codex and arg[:2] in ("-C", "-m") and len(arg) > 2:
            key, sep, value = arg[:2], "=", arg[2:].removeprefix("=")
        req = self.request
        if not self.codex and key in ("-p", "--print", "--prompt"):
            req.lane = "call"
        if key in self.spec.value_flags:
            self._consume_value(key, sep, value)
            return True
        if key in self.spec.unsupported_flags:
            raise TerminalError(f"{key} is unsupported for local terminal sessions")
        if (self.provider, arg) in (
            ("codex", "--ephemeral"),
            ("claude", "--no-session-persistence"),
        ):
            req.ephemeral = True
        elif self.codex and arg == "--include-non-interactive":
            req.include_non_interactive = True
        if arg == "--all" and (req.resume or self.words == ["conversations", "list"]):
            req.everywhere = True
            return True
        if self.codex and arg == "--last" and req.resume:
            if req.resume != "pick":
                raise TerminalError("Choose one conversation to resume")
            req.resume, req.insert_at = "last", len(req.args)
            return True
        if not self.codex and key in _RESUME_FLAGS:
            self._consume_resume(key, sep, value)
            return True
        return False

    def run(self) -> Invocation:
        req = self.request
        while self.idx < len(self.args):
            arg = self.args[self.idx]
            self.idx += 1
            if arg == "--":
                if self.codex and req.resume == "pick" and self.idx < len(self.args):
                    req.resume, req.insert_at = self.args[self.idx], len(req.args)
                    self.idx += 1
                req.args.extend(["--", *self.args[self.idx :]])
                break
            if self._handle_flag(arg):
                continue
            if self.spec.isolation_flag and arg == self.spec.isolation_flag:
                self.has_isolation_flag = True
            if not arg.startswith("-"):
                if (
                    self.codex
                    and self.words in ([], ["exec"], ["e"])
                    and arg == "resume"
                ):
                    req.resume = "pick"
                elif self.codex and req.resume == "pick":
                    req.resume, req.insert_at = arg, len(req.args)
                    continue
                elif (
                    not (self.provider == "claude" and req.lane == "call")
                    and (cmd := " ".join([*self.words, arg]))
                    in self.spec.unsupported_commands
                ):
                    raise TerminalError(
                        f"{cmd} is unsupported for local terminal sessions"
                    )
                elif self.codex and not self.words and arg in ("exec", "e", "review"):
                    req.lane = "call"
                self.words.append(arg)
            req.args.append(arg)
        return self._finalize()

    def _finalize(self) -> Invocation:
        req = self.request
        if self.codex and req.resume == "pick":
            req.insert_at = req.args.index("--") if "--" in req.args else len(req.args)
        if self.provider == "agy" and self.words == ["conversations", "list"]:
            req.resume = "list"
        if (
            self.spec.isolation_flag
            and not self.has_isolation_flag
            and not (self.provider == "agy" and self.words[:1] == ["acp"])
        ):
            req.args.insert(0, self.spec.isolation_flag)
            if self.codex:
                req.insert_at += 1
        return req


def parse(provider: str, args: Sequence[str]) -> Invocation:
    """Parse provider CLI arguments into a terminal session routing request."""
    return _ArgParser(provider, args).run()
