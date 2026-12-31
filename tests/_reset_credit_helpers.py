"""Account homes, fake provider CLIs and a daemon for the reset-credit tests."""

from __future__ import annotations

import contextlib
import json
import re
import socket
import ssl
import sys
import threading
import zlib
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from _contribute_helpers import codex_jwt
from _http_helpers import http_json
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import Provider, QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import Command, ProviderCommands
from cliproxycli.proxy.limits import UpstreamObservation

NOW = 1_750_000_000.0
ADMIN_KEY = "admin-key-0123456789abcdef0"
USAGE_KEY = "usage-key-0123456789abcdef0"

FAKE_CLAUDE = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("request", {}).get("subtype") == "initialize":
        resp = {"account": {"email": "cl1@example.test", "subscriptionType": "max"}}
    else:
        pct = json.load(open(STATE))["five_hour_pct"]
        w5 = {"utilization": pct, "resets_at": "2026-06-15T15:00:00Z"}
        resp = {"rate_limits_available": True, "rate_limits": {"five_hour": w5}}
    inner = {"request_id": msg.get("request_id"), "subtype": "success"}
    inner["response"] = resp
    print(json.dumps({"type": "control_response", "response": inner}), flush=True)
"""

FAKE_CODEX = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    st = json.load(open(STATE))
    error = result = None
    if msg["method"] == "initialize":
        result = {"userAgent": "codex/0.177"}
    elif msg["method"] == "account/rateLimits/read":
        st["reads"] += 1
        prim = {"usedPercent": st["used5"], "resetsAt": 1750018000}
        rl = {"limitId": "codex", "planType": "pro", "primary": prim}
        rc = {"availableCount": len(st["credits"]), "credits": st["credits"]}
        result = {"rateLimits": rl, "rateLimitResetCredits": rc}
        if st["read_fail"]:
            error = {"code": -32000, "message": "temporary read error"}
    else:
        params = msg["params"]
        st["consume_calls"].append(params)
        mode = st["modes"].pop(0)
        result = {"outcome": mode}
        if mode in ("reset", "lost_reset"):
            st["used5"] = 0
            cid = params.get("creditId")
            st["credits"] = [c for c in st["credits"] if c["id"] != cid]
        if mode == "lost_reset":
            error = {"code": -32000, "message": "dropped"}
        elif isinstance(mode, dict):
            error = mode
        st.update(st["after_consume"])
    json.dump(st, open(STATE, "w"))
    reply = {"error": error} if error else {"result": result}
    print(json.dumps({"id": msg["id"], **reply}), flush=True)
"""


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def http_reply(status: int, body: bytes, encoding: str | None = None) -> bytes:
    enc = f"content-encoding: {encoding}\r\n" if encoding else ""
    return (f"HTTP/1.1 {status} OK\r\n{enc}content-length: {len(body)}\r\n\r\n").encode(
        "ascii"
    ) + body


def make_localhost_tls(scratch: Path) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    sub = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(sub)
        .issuer_name(sub)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    crt_p, key_p = scratch / "cert.pem", scratch / "key.pem"
    crt_p.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_p.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return crt_p, key_p


class LocalTlsServer:
    def __init__(self, scratch: Path) -> None:
        crt, key = make_localhost_tls(scratch)
        self.ca = str(crt)
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.load_cert_chain(str(crt), str(key))
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.base_url = f"https://localhost:{self.port}"
        self.answer: bytes | None = http_reply(200, b'{"five_hour":null}')
        self.claim_answer = http_reply(
            200, zlib.compress(b'{"result":"reset"}'), encoding="deflate"
        )
        self.keep = False
        self.requests: list[tuple[list[str], bytes, int]] = []
        self.connections: list[bool] = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                raw, _ = self.sock.accept()
                conn = self.ctx.wrap_socket(raw, server_side=True)
            except OSError:
                if self.sock.fileno() < 0:
                    return
                continue
            self.connections.append(bool(conn.session_reused))
            idx = len(self.connections) - 1
            threading.Thread(target=self._serve, args=(conn, idx), daemon=True).start()

    def _serve(self, conn: ssl.SSLSocket, idx: int) -> None:
        data = b""
        while True:
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                data += chunk
            head, _, data = data.partition(b"\r\n\r\n")
            m = re.search(rb"(?i)content-length:\s*(\d+)", head)
            size = int(m[1]) if m else 0
            while len(data) < size:
                data += conn.recv(65536)
            body, data = data[:size], data[size:]
            self.requests.append((head.decode("utf-8").split("\r\n"), body, idx))
            answer = self.claim_answer if head.startswith(b"POST") else self.answer
            if answer is None:
                continue
            conn.sendall(answer)
            if not self.keep:
                conn.close()
                return

    def stop(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()


def write_claude_creds(
    home: Path, *, access_token: str = "fake-cl-at", expires_at_s: float = NOW + 7200.0
) -> None:
    oauth = {
        "accessToken": access_token,
        "refreshToken": "fake-cl-rt",
        "expiresAt": int(expires_at_s * 1000),
        "subscriptionType": "max",
        "rateLimitTier": "default_claude_max_20x",
    }
    (home / ".credentials.json").write_text(json.dumps({"claudeAiOauth": oauth}))


def seed_claude_home(home: Path, *, access_token: str = "fake-cl-at") -> None:
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_claude_creds(home, access_token=access_token)
    account = {
        "emailAddress": "cl1@example.test",
        "organizationUuid": "org-uuid-1",
        "accountUuid": f"user-of-{access_token}",
    }
    (home / ".claude.json").write_text(json.dumps({"oauthAccount": account}))


def seed_codex_home(home: Path, *, plan: str = "pro") -> None:
    home.mkdir(parents=True, mode=0o700, exist_ok=True)
    auth = {"chatgpt_account_id": "acct-cx-1", "chatgpt_plan_type": plan}
    token = codex_jwt(
        {
            "email": "cx@example.test",
            "exp": NOW + 7200.0,
            "https://api.openai.com/auth": auth,
        }
    )
    tokens = {
        "id_token": token,
        "access_token": token,
        "refresh_token": "rt-cx-1",
        "account_id": "acct-cx-1",
    }
    (home / "auth.json").write_text(json.dumps({"tokens": tokens}))


def claude_home(tmp_path: Path) -> Path:
    return tmp_path / "state" / "accounts" / "cl-1" / "home"


def codex_home(tmp_path: Path) -> Path:
    return tmp_path / "state" / "accounts" / "cx-1" / "home"


def set_claude_usage(tmp_path: Path, five_hour_pct: float | None) -> None:
    """Set the share of the 5-hour window that the fake Claude CLI reports."""
    doc = {"five_hour_pct": five_hour_pct}
    (tmp_path / "claude_usage.json").write_text(json.dumps(doc))


def codex_state(tmp_path: Path, **changes: Any) -> dict[str, Any]:
    """Change and return what the fake Codex CLI reports and was asked."""
    path = tmp_path / "codex_state.json"
    state = json.loads(path.read_text()) | changes
    path.write_text(json.dumps(state))
    return state


def claude_command(tmp_path: Path) -> Command:
    """Seed account cl-1 and return its fake CLI."""
    seed_claude_home(claude_home(tmp_path))
    set_claude_usage(tmp_path, 100.0)
    state = str(tmp_path / "claude_usage.json")
    script = write_script(
        tmp_path / "fake_claude.py", f"STATE = {state!r}\n{FAKE_CLAUDE}"
    )
    return lambda h: ([str(script)], {"CLAUDE_CONFIG_DIR": h})


def codex_command(
    tmp_path: Path,
    offered: Sequence[dict[str, Any]],
    *modes: str | dict[str, Any],
    after_consume: dict[str, Any] | None = None,
    plan: str = "pro",
) -> Command:
    """Seed account cx-1 and return a fake CLI that answers each consume by `modes`."""
    seed_codex_home(codex_home(tmp_path), plan=plan)
    state = tmp_path / "codex_state.json"
    state.write_text(
        json.dumps(
            {
                "credits": offered,
                "used5": 100,
                "modes": modes,
                "after_consume": after_consume or {},
                "read_fail": False,
                "reads": 0,
                "consume_calls": [],
            }
        )
    )
    script = write_script(
        tmp_path / "fake_codex.py", f"STATE = {str(state)!r}\n{FAKE_CODEX}"
    )
    return lambda h: ([str(script)], {"CODEX_HOME": h})


def codex_credit(credit_id: str, expires_at: float) -> dict[str, Any]:
    return {"id": credit_id, "status": "available", "expiresAt": expires_at}


def claude_balance(
    grant_ids: Sequence[str], ends_at: str = "2099-01-01T00:00:00Z"
) -> str:
    """Return the balance reply that offers one reset for each grant."""
    grants = [
        {
            "id": grant_id,
            "resets_left": 1,
            "ends_at": ends_at,
            "paused": False,
            "usable_now": True,
            "type": "weekly",
        }
        for grant_id in grant_ids
    ]
    cedar = {
        "eligible": True,
        "next_grant_id": grant_ids[0] if grant_ids else None,
        "grants": grants,
    }
    return json.dumps({"five_hour": {"utilization": 100.0}, "cedar_ember": cedar})


def base_config(tmp_path: Path, *accounts: dict[str, Any]) -> dict[str, Any]:
    return {
        "state_dir": str(tmp_path / "state"),
        "probe_s": 0.0,
        "clients": [
            {"name": "admin", "key": ADMIN_KEY, "role": "admin"},
            {"name": "usage", "key": USAGE_KEY, "role": "usage"},
        ],
        "accounts": list(accounts),
    }


def claude_config(tmp_path: Path) -> dict[str, Any]:
    account = {"id": "cl-1", "provider": "claude"}
    return {
        **base_config(tmp_path, account),
        "claude_reset_credits": {"enabled": True},
    }


@contextmanager
def run_daemon(
    config: dict[str, Any],
    now: list[float],
    commands: ProviderCommands,
    claude_sender: Any = None,
) -> Generator[tuple[PoolEngine, CLIProxyDaemon]]:
    engine = PoolEngine(
        parse_config(config),
        options=PoolOptions(
            commands=commands, clock=lambda: now[0], claude_credit_sender=claude_sender
        ),
    )
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen="127.0.0.1",
            port=0,
            proxy_port=0,
            management_port=0,
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        yield engine, daemon
    finally:
        daemon.stop()
        engine.close()


@contextmanager
def claude_daemon(
    tmp_path: Path, now: list[float], sender: Any
) -> Generator[tuple[PoolEngine, CLIProxyDaemon]]:
    """Run a daemon for account cl-1 whose reset requests go to `sender`."""
    commands = ProviderCommands(claude=claude_command(tmp_path))
    with run_daemon(claude_config(tmp_path), now, commands, sender) as running:
        yield running


@contextmanager
def codex_daemon(
    tmp_path: Path,
    now: list[float],
    offered: Sequence[dict[str, Any]],
    *modes: str | dict[str, Any],
    after_consume: dict[str, Any] | None = None,
) -> Generator[tuple[PoolEngine, CLIProxyDaemon]]:
    """Run a daemon for account cx-1; see `codex_command`."""
    command = codex_command(tmp_path, offered, *modes, after_consume=after_consume)
    config = base_config(tmp_path, {"id": "cx-1", "provider": "codex"})
    with run_daemon(config, now, ProviderCommands(codex=command)) as running:
        yield running


def mark_limited(
    engine: PoolEngine, account_id: str, provider: Provider, at: float = NOW
) -> None:
    """Record a usage limit for 600 s and a 429 wait of 120 s."""
    engine.snapshots[account_id] = UsageSnapshot(
        account_id,
        provider,
        "rate_limited",
        at,
        QuotaWindows(WindowUsage(1.0, at + 3600.0)),
        limited_until=at + 600.0,
    )
    engine.observe_upstream_status(
        UpstreamObservation(
            account_id=account_id,
            provider=provider,
            client_name="admin",
            lease_id="lease-1",
            status_code=429,
            retry_after_s=120.0,
            host="chatgpt.com" if provider == "codex" else "api.anthropic.com",
            observed_at=at,
            ticket=engine.snapshots.ticket(),
        )
    )


def account_usage(daemon: CLIProxyDaemon, account_id: str) -> dict[str, Any]:
    code, usage = http_json(daemon.base_url, "GET", "/v1/usage", USAGE_KEY)
    assert code == 200
    return next(acct for acct in usage["accounts"] if acct["id"] == account_id)


def assert_claude_grant(daemon: CLIProxyDaemon, grant_id: str) -> None:
    """Check that the daemon shows one reset for cl-1, from `grant_id`."""
    balance = account_usage(daemon, "cl-1")["reset_credits"]
    assert balance is not None
    assert (balance["available_count"], balance["next_credit_id"]) == (1, grant_id)


def assert_still_limited(daemon: CLIProxyDaemon, account_id: str) -> None:
    """Check that both limits of `mark_limited` hold."""
    acct = account_usage(daemon, account_id)
    limits = (acct["health"], acct["limited_until"], acct["cooldown_until"])
    assert limits == ("rate_limited", NOW + 600.0, NOW + 120.0)


def post_consume(
    daemon: CLIProxyDaemon,
    account_id: str,
    credit_id: str | None = None,
    *,
    key: str = ADMIN_KEY,
) -> tuple[int, dict[str, Any]]:
    path = f"/v1/accounts/{account_id}/reset-credits/consume"
    body = {} if credit_id is None else {"credit_id": credit_id}
    return http_json(daemon.base_url, "POST", path, key, body)
