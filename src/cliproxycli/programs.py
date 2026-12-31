"""Runs the proven programs that are built next to this package."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import threading
import weakref
from dataclasses import dataclass

_TIMEOUT_S = 10.0


class ProgramError(RuntimeError):
    """The program is missing, did not run, or refused its input."""


@dataclass(frozen=True, slots=True)
class Program:
    """A program on `PATH`, or the one that the variable `env` names."""

    name: str
    env: str

    def start(self) -> Resident:
        """Start the program and return the connection to it."""
        return Resident(self.name, self._path())

    def _path(self) -> str:
        path = os.environ.get(self.env) or shutil.which(self.name)
        if path is None:
            raise ProgramError(f"{self.name} is not installed")
        return path

    def run(self, *words: str) -> str:
        """Return what the program prints for `words` and an empty input."""
        try:
            done = subprocess.run(
                [self._path(), *words],
                input="",
                capture_output=True,
                encoding="utf-8",
                timeout=_TIMEOUT_S,
                check=False,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            raise ProgramError(f"{self.name} did not run: {err}") from err
        if done.returncode != 0:
            raise ProgramError(done.stderr.strip() or f"{self.name} failed")
        return done.stdout


class Resident:
    """A running program that answers every line with one line.

    Signals that stop this process leave it running. It ends when its input
    closes, which is when nothing refers to this object.
    """

    def __init__(self, name: str, path: str) -> None:
        self._name = name
        self._lock = threading.Lock()
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            self._proc = subprocess.Popen(
                [path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                encoding="utf-8",
            )
        except OSError as err:
            raise ProgramError(f"{name} did not run: {err}") from err
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        weakref.finalize(self, _finish_proc, self._proc)

    def check(self) -> None:
        """Raise `ProgramError` if the program has ended."""
        if self._proc.poll() is not None:
            raise ProgramError(f"{self._name} has ended")

    def ask(self, line: str) -> str:
        """Return the answer to `line`. Any thread may ask."""
        to, back = self._proc.stdin, self._proc.stdout
        assert to is not None and back is not None
        with self._lock:
            try:
                to.write(line + "\n")
                to.flush()
                state, _, reply = back.readline().rstrip("\n").partition("\t")
            except (OSError, ValueError) as err:
                raise ProgramError(f"{self._name} did not answer: {err}") from err
        if state != "ok":
            raise ProgramError(reply or f"{self._name} did not answer")
        return reply


def _finish_proc(proc: subprocess.Popen[str]) -> None:
    if proc.stdin is not None:
        with contextlib.suppress(OSError):
            proc.stdin.close()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc.wait(timeout=1.0)
    if proc.stdout is not None:
        with contextlib.suppress(OSError):
            proc.stdout.close()
