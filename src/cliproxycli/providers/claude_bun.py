"""Per-account Bun HTTP sender for opt-in Claude reset-credit calls."""

from __future__ import annotations

import contextlib
import json
import logging
import mmap
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping
from typing import Any

from cliproxycli.telemetry import (
    CLAUDE_TELEMETRY_ENV_KEY,
    CLAUDE_TELEMETRY_ENV_VAL,
)

_LOG = logging.getLogger("cliproxycli.providers.claude_bun")

BETA = "oauth-2025-04-20"
READ_S = 5.0
CLAIM_S = 25.0
START_S = 2.0
IDLE_S = 3600.0
EXIT_S = 60.0

_CLAUDE_BUN_RE = re.compile(rb"Bun v(\d+\.\d+\.\d+) \(")
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_KEEP_ENV = ("PATH", "LANG")
_NETWORK_ENV = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "NODE_EXTRA_CA_CERTS",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)
_PATH_ENV = frozenset({"NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR"})

_FileId = tuple[str, int, int]


class PreSendError(OSError):
    """Raised when a Bun request failed provably before any network send."""


_BUN_JS = r"""
const https = require("node:https");
const zlib = require("node:zlib");
const readline = require("node:readline");
const send = (r, done) => {
  if (r.begin_by_ms != null && Date.now() >= r.begin_by_ms)
    return done({ error: "too late to begin", pre_send: true });
  const headers = {};
  for (const [k, v] of r.headers) headers[k] = v;
  let timer;
  const finish = (out) => {
    clearTimeout(timer);
    done(out);
  };
  const req = https.request(r.url, { method: r.method, headers }, (res) => {
    const parts = [];
    let ended = false;
    res.on("data", (c) => parts.push(c));
    res.on("error", (e) => finish({ error: e.code || e.name || "Error" }));
    res.on("aborted", () => finish({ error: "aborted" }));
    res.on("close", () => {
      if (!ended) finish({ error: "aborted" });
    });
    res.on("end", () => {
      ended = true;
      if (res.aborted || res.complete === false)
        return finish({ error: "aborted" });
      let data = Buffer.concat(parts);
      const enc = String(res.headers["content-encoding"] || "").toLowerCase();
      try {
        if (["gzip", "x-gzip", "compress", "x-compress", "deflate"].includes(enc))
          data = zlib.unzipSync(data);
        else if (enc === "br") data = zlib.brotliDecompressSync(data);
      } catch (e) {
        return finish({ error: "bad " + enc });
      }
      finish({ status: res.statusCode, text: data.toString("utf8") });
    });
  });
  timer = setTimeout(() => {
    finish({ error: "timeout" });
    req.destroy();
  }, r.timeout_ms);
  req.on("close", () => clearTimeout(timer));
  req.on("error", (e) => finish({ error: e.code || e.message || "Error" }));
  if (r.body !== null) req.write(Buffer.from(r.body, "utf8"));
  req.end();
};
let idle;
const wait = () => {
  clearTimeout(idle);
  idle = setTimeout(() => process.exit(0), EXIT_AFTER_MS);
};
wait();
const lines = readline.createInterface({ input: process.stdin });
lines.on("line", (line) => {
  clearTimeout(idle);
  let settled = false;
  send(JSON.parse(line), (out) => {
    if (settled) return;
    settled = true;
    process.stdout.write(JSON.stringify(out) + "\n");
    wait();
  });
});
lines.on("close", () => process.exit(0));
"""


def claude_credit_headers(
    token: str, user_agent: str, body: str | None
) -> list[list[str]]:
    """Build Claude Code axios-ordered HTTP headers as `[name, value]` pairs."""
    out = [
        ["Accept", "application/json, text/plain, */*"],
        ["Content-Type", "application/json"],
        ["User-Agent", user_agent],
        ["Authorization", f"Bearer {token}"],
        ["anthropic-beta", BETA],
    ]
    if body is not None:
        out.append(["Content-Length", str(len(body.encode("utf-8")))])
    out.append(["Accept-Encoding", "gzip, compress, deflate, br"])
    return out


class BunWorker:
    """One account's long-lived `bun` subprocess sharing TLS session cache."""

    def __init__(
        self,
        bun: str,
        seen: _FileId,
        *,
        ca_cert_path: str | None = None,
        reserved: bool = False,
    ) -> None:
        self.seen = seen
        self.used = time.monotonic()
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._in_flight = 1 if reserved else 0
        exit_ms = int((IDLE_S + EXIT_S) * 1000)
        resolved_bun = _resolve_bin(bun)
        workdir: tempfile.TemporaryDirectory[str] | None = None
        try:
            workdir = tempfile.TemporaryDirectory(prefix="cliproxycli-bun-")
            os.chmod(workdir.name, 0o700)
            self._p: subprocess.Popen[bytes] | None = subprocess.Popen(
                [resolved_bun, "-e", _BUN_JS.replace("EXIT_AFTER_MS", str(exit_ms))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=workdir.name,
                env=_bun_env(
                    workdir.name, ca_cert_path=ca_cert_path, include_network_env=True
                ),
            )
            self._workdir: tempfile.TemporaryDirectory[str] | None = workdir
        except OSError as err:
            _cleanup_dir(workdir)
            raise PreSendError(
                f"{os.path.basename(bun)}: {type(err).__name__}"
            ) from None

    def _usable_locked(self, seen: _FileId) -> bool:
        p = self._p
        if self._closed or p is None or self.seen != seen:
            return False
        if self._in_flight > 0:
            return True
        return p.poll() is None and time.monotonic() - self.used < IDLE_S

    def usable(self, seen: _FileId) -> bool:
        """Return whether the worker matches `seen`, is alive, and is not idle."""
        with self._state_lock:
            return self._usable_locked(seen)

    def reserve(self, seen: _FileId) -> bool:
        """Atomically verify usability and claim an in-flight call slot."""
        with self._state_lock:
            if not self._usable_locked(seen):
                return False
            self._in_flight += 1
            self.used = time.monotonic()
            return True

    def call(
        self,
        request: dict[str, Any],
        timeout: float,
        begin_by: float | None = None,
        *,
        reserved: bool = False,
    ) -> dict[str, Any]:
        """Send one JSON request line on stdin and decode one JSON answer line."""
        failed = False
        claimed = reserved
        try:
            with self._lock:
                with self._state_lock:
                    p = None if self._closed else self._p
                    if p is None or p.stdin is None or p.stdout is None:
                        raise PreSendError("bun has ended")
                    if p.poll() is not None:
                        self._closed = True
                        raise PreSendError("bun has ended")
                    if begin_by is not None and time.time() >= begin_by:
                        raise PreSendError("too late to begin")
                    if not claimed:
                        self._in_flight += 1
                        claimed = True
                    self.used = time.monotonic()
                if begin_by is not None:
                    request = {**request, "begin_by_ms": int(begin_by * 1000)}
                payload = json.dumps(request).encode("utf-8") + b"\n"
                try:
                    p.stdin.write(payload)
                    p.stdin.flush()
                    answer = json.loads(_read_line(p.stdout.fileno(), timeout))
                except (OSError, ValueError, RecursionError):
                    failed = True
                    with self._state_lock:
                        self._closed = True
                    raise OSError("bun gave no answer") from None
        finally:
            close_proc: subprocess.Popen[bytes] | None = None
            workdir: tempfile.TemporaryDirectory[str] | None = None
            with self._state_lock:
                if claimed:
                    self._in_flight -= 1
                    self.used = time.monotonic()
                if self._closed and self._in_flight == 0:
                    close_proc, self._p = self._p, None
                    workdir, self._workdir = self._workdir, None
            if close_proc is not None:
                _close_proc(close_proc, 0.0 if failed else 1.0)
            _cleanup_dir(workdir)
        return answer if isinstance(answer, dict) else {"error": "bad answer"}

    def stop(self, grace: float = 1.0) -> None:
        """Close stdin and wait up to `grace` seconds before killing the worker."""
        with self._state_lock:
            self._closed = True
            if self._in_flight > 0:
                return
            p, self._p = self._p, None
            workdir, self._workdir = self._workdir, None
        if p is not None:
            _close_proc(p, grace)
        _cleanup_dir(workdir)


class BunSender:
    """Thread-safe local `bun` sender logging version diffs without blocking."""

    def __init__(
        self,
        bun: str = "bun",
        claude: str = "claude",
        *,
        ca_cert_path: str | None = None,
    ) -> None:
        self.bun = os.path.expanduser(bun)
        self.claude = os.path.expanduser(claude)
        self.ca_cert_path = ca_cert_path
        self._claude_seen: tuple[_FileId, tuple[str, str | None]] | None = None
        self._bun_seen: tuple[_FileId, str] | None = None
        self._logged_pair: tuple[_FileId, _FileId] | None = None
        self._lock = threading.Lock()
        self._workers: dict[str, BunWorker] = {}
        self._closed = False

    def __call__(
        self,
        account: str,
        url: str,
        token: str,
        body: str | None,
        begin_by: float | None = None,
    ) -> tuple[int, str]:
        """Send one GET or POST request from `account`'s Bun process."""
        bun = shutil.which(self.bun)
        if bun is None:
            raise PreSendError(f"no {self.bun} on PATH")
        version, claude_bun, claude_id = self.claude_versions(begin_by)
        bun_ver, bun_id = self.bun_version(bun, begin_by)
        self._log_version_drift(bun_ver, version, claude_bun, (bun_id, claude_id))
        timeout = READ_S if body is None else CLAIM_S
        request = {
            "method": "GET" if body is None else "POST",
            "url": url,
            "headers": claude_credit_headers(
                token, f"claude-cli/{version} (external, cli)", body
            ),
            "body": body,
            "timeout_ms": int(timeout * 1000),
        }
        answer = self._worker(account, bun, bun_id).call(
            request, timeout + START_S, begin_by, reserved=True
        )
        if "error" in answer:
            msg = str(answer["error"])
            if answer.get("pre_send") is True:
                raise PreSendError(msg)
            raise OSError(msg)
        status = answer.get("status")
        text = answer.get("text")
        if (
            type(status) is not int
            or not 100 <= status <= 599
            or not isinstance(text, str)
        ):
            raise OSError("malformed bun reply")
        return status, text

    def claude_versions(
        self, begin_by: float | None = None
    ) -> tuple[str, str | None, _FileId]:
        """Return `(claude_version, embedded_bun_version, file_id)` for `claude`."""
        claude = shutil.which(self.claude)
        if claude is None:
            raise PreSendError(f"no {self.claude} on PATH")
        seen = _file_id(claude)
        with self._lock:
            cached = self._claude_seen
        if cached is not None and cached[0] == seen:
            return cached[1][0], cached[1][1], seen
        version = _claude_version(claude, _left(begin_by, 30.0))
        embedded = _bun_in(seen[0])
        with self._lock:
            self._claude_seen = (seen, (version, embedded))
        return version, embedded, seen

    def bun_version(
        self, bun: str, begin_by: float | None = None
    ) -> tuple[str, _FileId]:
        """Return `(bun_version, file_id)` for `bun`."""
        seen = _file_id(bun)
        with self._lock:
            cached = self._bun_seen
        if cached is not None and cached[0] == seen:
            return cached[1], seen
        out = _run([bun, "--version"], _left(begin_by, 10.0)).strip()
        if _VERSION_RE.fullmatch(out) is None:
            raise PreSendError(f"{bun} --version gave no version")
        with self._lock:
            self._bun_seen = (seen, out)
        return out, seen

    def detach_account(self, account: str) -> BunWorker | None:
        """Detach `account`'s Bun worker for stopping outside caller locks."""
        with self._lock:
            return self._workers.pop(account, None)

    def close(self) -> None:
        """Stop every account's Bun subprocess."""
        with self._lock:
            self._closed = True
            workers = list(self._workers.values())
            self._workers = {}
        _stop_all(workers)

    def _log_version_drift(
        self, bun: str, claude: str, embedded: str | None, pair: tuple[_FileId, _FileId]
    ) -> None:
        with self._lock:
            if self._logged_pair == pair:
                return
            self._logged_pair = pair
        if bun != embedded:
            _LOG.warning(
                "claude reset credits: local bun %s differs from Claude Code %s "
                "embedded bun %s (continuing with local bun)",
                bun,
                claude,
                embedded or "unknown",
            )

    def _worker(self, account: str, bun: str, seen: _FileId) -> BunWorker:
        ended: list[BunWorker] = []
        try:
            with self._lock:
                if self._closed:
                    raise PreSendError("bun sender closed")
                old = [
                    k
                    for k, w in self._workers.items()
                    if k != account and not w.usable(seen)
                ]
                ended = [self._workers.pop(k) for k in old]
                worker = self._workers.get(account)
                if worker is not None and not worker.reserve(seen):
                    ended.append(self._workers.pop(account))
                    worker = None
                if worker is None:
                    worker = BunWorker(
                        bun, seen, ca_cert_path=self.ca_cert_path, reserved=True
                    )
                    self._workers[account] = worker
                return worker
        finally:
            if ended:
                threading.Thread(target=_stop_all, args=(ended,), daemon=True).start()


def _close_proc(p: subprocess.Popen[bytes], grace: float) -> None:
    for stream in (p.stdin, p.stdout):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()
    try:
        p.wait(grace)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def _stop_all(workers: list[BunWorker]) -> None:
    for worker in workers:
        worker.stop()


def _file_id(path: str) -> _FileId:
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError as err:
        raise PreSendError(f"{os.path.basename(path)}: {type(err).__name__}") from None
    return real, st.st_mtime_ns, st.st_size


def _left(begin_by: float | None, most: float) -> float:
    if begin_by is None:
        return most
    left = begin_by - time.time()
    if left <= 0.0:
        raise PreSendError("too late to begin")
    return min(most, left)


def _resolve_bin(program: str) -> str:
    target = program if os.sep in program else shutil.which(program)
    if target is None:
        return program
    parent, name = os.path.split(target)
    if not name or name in (".", ".."):
        return os.path.realpath(target)
    return os.path.join(os.path.realpath(parent or "."), name)


def _resolve_env_path(key: str, val: str) -> str:
    if not val or key not in _PATH_ENV:
        return val
    if key == "SSL_CERT_DIR":
        return os.pathsep.join(
            os.path.realpath(p) if p else "" for p in val.split(os.pathsep)
        )
    return os.path.realpath(val)


def _bun_env(
    workdir: str,
    *,
    ca_cert_path: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    include_network_env: bool = False,
) -> dict[str, str]:
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    if include_network_env:
        for key in _NETWORK_ENV:
            val = os.environ.get(key)
            if val is not None:
                env[key] = _resolve_env_path(key, val)
    env["HOME"] = workdir
    env["TMPDIR"] = workdir
    if ca_cert_path is not None:
        env["NODE_EXTRA_CA_CERTS"] = os.path.realpath(ca_cert_path)
    if extra_env:
        env.update(extra_env)
    return env


def _cleanup_dir(workdir: tempfile.TemporaryDirectory[str] | None) -> None:
    if workdir is not None:
        with contextlib.suppress(OSError):
            workdir.cleanup()


def _claude_version(claude: str, timeout: float) -> str:
    extra = {CLAUDE_TELEMETRY_ENV_KEY: CLAUDE_TELEMETRY_ENV_VAL}
    parts = _run([claude, "--version"], timeout, extra_env=extra).split()
    if not parts or _VERSION_RE.fullmatch(parts[0]) is None:
        raise PreSendError(f"{claude} --version gave no version")
    return parts[0]


def _bun_in(binary: str) -> str | None:
    try:
        with open(binary, "rb") as stream:
            if os.fstat(stream.fileno()).st_size == 0:
                return None
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                found = _CLAUDE_BUN_RE.search(mm)
                return found[1].decode("ascii") if found is not None else None
    except OSError:
        return None


def _run(
    argv: list[str],
    timeout: float,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> str:
    run_argv = [_resolve_bin(argv[0]), *argv[1:]]
    try:
        with tempfile.TemporaryDirectory(prefix="cliproxycli-bun-") as workdir:
            os.chmod(workdir, 0o700)
            proc = subprocess.run(
                run_argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
                cwd=workdir,
                env=_bun_env(workdir, extra_env=extra_env),
            )
    except (OSError, subprocess.TimeoutExpired) as err:
        raise PreSendError(
            f"{os.path.basename(argv[0])}: {type(err).__name__}"
        ) from None
    return proc.stdout


def _read_line(fd: int, timeout: float) -> bytes:
    deadline, data = time.monotonic() + timeout, b""
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        while b"\n" not in data:
            left = deadline - time.monotonic()
            if left <= 0.0 or not sel.select(left):
                raise OSError("timeout")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise OSError("ended")
            data += chunk
    return data.split(b"\n", 1)[0]
