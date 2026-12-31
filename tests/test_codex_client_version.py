"""Start of `codex app-server`: the sent version and stray output."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from cliproxycli.providers._codex_rpc import CodexServer

_FAKE_CODEX = """#!{python}
import json, sys
if sys.argv[1:] == ["--version"]:
    print("codex-cli {version}")
    raise SystemExit
request = json.loads(sys.stdin.readline())
seen = request["params"]["clientInfo"]["version"]
print(json.dumps({{"id": request["id"], "result": {{"seen": seen}}}}), flush=True)
sys.stdin.read()
"""


_NOISY_CODEX = """#!{python}
import sys
if sys.argv[1:] == ["--version"]:
    raise SystemExit
sys.stdin.readline()
sys.stdout.buffer.write(b"\\xff\\n" + b"[" * 100000 + b"\\n")
print('{{"id": 1, "result": {{"seen": "reply"}}}}', flush=True)
sys.stdin.read()
"""


def _version_seen_by_codex(folder: Path) -> str:
    server = CodexServer(["codex", "app-server"], {"PATH": str(folder)}, "/", None)
    try:
        assert server.start(time.monotonic() + 10.0)
        assert server.last_reply is not None
        return server.last_reply["result"]["seen"]
    finally:
        server.close(time.monotonic() + 5.0)


def test_upgrade_in_place_changes_the_sent_version(tmp_path: Path) -> None:
    codex = tmp_path / "codex"
    for installed in ("1.0.0", "1.2.0"):
        codex.write_text(
            _FAKE_CODEX.format(python=sys.executable, version=installed),
            encoding="utf-8",
        )
        codex.chmod(0o755)
        assert _version_seen_by_codex(tmp_path) == installed


def test_reply_after_unreadable_output_lines_is_used(tmp_path: Path) -> None:
    codex = tmp_path / "codex"
    codex.write_text(_NOISY_CODEX.format(python=sys.executable), encoding="utf-8")
    codex.chmod(0o755)
    assert _version_seen_by_codex(tmp_path) == "reply"
