"""Unit tests for PoolEngine, ConfigStore hot reload, fencing, and proxy resolution."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
    PoolOptions,
    SyncItem,
)
from cliproxycli.model import (
    AcquireRequest,
    ForcedSwitch,
    Provider,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.providers.base import (
    OK,
    AccountMeta,
    IssuedCredential,
    LeaseContext,
    Outcome,
    RefreshError,
)
from cliproxycli.providers.normalize import (
    build_agy_placeholder_payload,
    build_claude_placeholder_payload,
    build_codex_placeholder_payload,
)
from cliproxycli.proxy.limits import UpstreamObservation
from cliproxycli.proxy.types import ProxyLeaseContext
from cliproxycli.tokens import verify_proxy_credential

SIGN_KEY = b"0123456789abcdef0123456789abcdef"
KEY_A = "runner-key-alpha-0123456789"
KEY_B = "runner-key-bravo-0123456789"
KEY_USAGE = "usage-key-only-01234567890"


class FakeClock:
    def __init__(self, now: float = 1_750_000_000.0) -> None:
        self.t = now

    def __call__(self) -> float:
        return self.t

    def advance(self, secs: float) -> None:
        self.t += secs


@dataclass
class FakeAdapter:
    account_id: str
    provider: Provider
    home: str
    clock: FakeClock
    token_ver: int = 1
    expires_in_s: float = 3600.0
    used_5h: float = 0.1
    fail_issue: bool = False
    usage_calls: int = 0
    issue_calls: int = 0

    def read_usage(self, *, force: bool = False) -> UsageSnapshot:
        del force
        self.usage_calls += 1
        return UsageSnapshot(
            self.account_id,
            self.provider,
            "healthy",
            self.clock(),
            QuotaWindows(WindowUsage(self.used_5h, self.clock() + 3600.0)),
        )

    def issue_credential(self, ctx: LeaseContext | None = None) -> IssuedCredential:
        self.issue_calls += 1
        if self.fail_issue:
            raise RefreshError("login expired")
        if ctx is not None and ctx.force_refresh:
            self.token_ver += 1
        access = f"real-{self.account_id}-v{self.token_ver}"
        exp = self.clock() + self.expires_in_s
        if self.provider == "codex":
            payload: dict[str, Any] = build_codex_placeholder_payload(
                chatgpt_account_id=f"chatgpt-{self.account_id}",
                email=f"{self.account_id}@example.test",
                now=self.clock(),
            )
        elif self.provider == "claude":
            payload = build_claude_placeholder_payload(
                {"accountUuid": f"uuid-{self.account_id}"},
                now=self.clock(),
            )
        else:
            payload = build_agy_placeholder_payload(
                email=f"{self.account_id}@example.test",
                now=self.clock(),
            )
        return IssuedCredential(
            provider=self.provider,
            account_id=self.account_id,
            payload=payload,
            sha=f"sha-{self.account_id}-v{self.token_ver}",
            expires_at=exp,
            email=f"{self.account_id}@example.test",
            chatgpt_account_id=(
                f"chatgpt-{self.account_id}" if self.provider == "codex" else None
            ),
            access_token=access,
        )

    def probe(
        self, model: str | None = None, group: str = ""
    ) -> tuple[Outcome, UsageSnapshot | None, str | None]:
        del model, group
        return OK, self.read_usage(), None

    def metadata(self) -> AccountMeta:
        return AccountMeta(email=f"{self.account_id}@example.test")

    def group_disabled(self, group: str) -> bool:
        del group
        return False

    def update_config(self, cfg: object) -> None:
        del cfg


@dataclass
class RecordingWaker:
    """A proxy with one tunnel per lease, which closes as a real tunnel does."""

    engine: PoolEngine
    closed: list[tuple[str, str, int]] = field(default_factory=list)

    def wake_lease(self, client_name: str, lease_id: str, lease_epoch: int) -> int:
        lease = client_name, lease_id, lease_epoch
        if not isinstance(self.engine.resolve_proxy_lease(*lease), ProxyLeaseContext):
            self.closed.append(lease)
        return 1


def _install_fakes(engine: PoolEngine, clock: FakeClock) -> dict[str, FakeAdapter]:
    fakes: dict[str, FakeAdapter] = {}
    with engine.lock:
        for aid, acct in engine.accounts.items():
            fake = FakeAdapter(aid, acct.spec.provider, acct.home, clock)
            engine.adapters[aid] = fake
            fakes[aid] = fake
    return fakes


def _cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "lease_ttl_s": 60.0,
        "recovery_window_s": 30.0,
        "refresh_margin_s": 600.0,
        "clients": [
            {"name": "px", "key": KEY_A, "role": "runner"},
            {"name": "dr", "key": KEY_B, "role": "runner"},
        ],
        "accounts": [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "h2")},
        ],
    }
    raw.update(extra)
    return raw


def test_pool_acquire_proxy_mode_fail_closed_and_resolution(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "clients": [
                {
                    "name": "sbx",
                    "key": KEY_A,
                    "role": "runner",
                    "max_concurrent_leases": 1,
                },
                {"name": "metrics", "key": KEY_USAGE, "role": "usage"},
            ],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
                {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "h2")},
            ],
        }
    )
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as eng:
        _install_fakes(eng, clock)

        assert not eng.acquire(
            "metrics", "lu", AcquireRequest("claude", "long", "metrics")
        ).ok

        out1 = eng.acquire("sbx", "l1", AcquireRequest("claude", "long", "sbx"))
        assert out1.ok and out1.lease is not None and out1.credential is not None
        assert out1.proxy_credential is not None
        assert verify_proxy_credential(
            SIGN_KEY,
            out1.proxy_credential.username,
            out1.proxy_credential.password,
            client_key=lambda _: KEY_A,
        ) == ("sbx", "l1", 1)
        assert "real-cl-" not in json.dumps(out1.credential.payload)

        resolved = eng.resolve_proxy_lease("sbx", "l1", 1)
        assert isinstance(resolved, ProxyLeaseContext)
        assert resolved.access_token == f"real-{out1.lease.account_id}-v1"
        assert eng.resolve_proxy_lease("sbx", "l1", 99) is None

        waker = RecordingWaker(eng)
        eng.set_tunnel_waker(waker)
        out2 = eng.acquire("sbx", "l1", AcquireRequest("claude", "long", "sbx"))
        assert out2.ok and out2.lease is not None and out2.lease.lease_epoch == 2
        assert ("sbx", "l1", 1) in waker.closed

        stale = eng.release("sbx", "l1", 1)
        assert stale.status == "stale_ignored" and stale.current_epoch == 2
        rel = eng.release("sbx", "l1", 2)
        assert rel.status == "released"
        assert ("sbx", "l1", 2) in waker.closed
        assert eng.resolve_proxy_lease("sbx", "l1", 2) is None


def test_pool_hot_reload_downgrade_key_rotation_and_sync_recovery(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg_file = tmp_path / "config.toml"
    h1 = tmp_path / "h1"

    def write_cfg(key: str, role: str) -> None:
        cfg_file.write_text(
            f"""
state_dir = "{tmp_path / 'state'}"
[[clients]]
name = "sbx"
key = "{key}"
role = "{role}"
[[accounts]]
id = "cx-1"
provider = "codex"
home = "{h1}"
""",
            encoding="utf-8",
        )

    write_cfg(KEY_A, "runner")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    with closing(
        PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as eng:
        _install_fakes(eng, clock)
        events: list[PoolEvent] = []
        waker = RecordingWaker(eng)
        eng.subscribe(events.append)
        eng.set_tunnel_waker(waker)

        out = eng.acquire("sbx", "l1", AcquireRequest("codex", "long", "sbx"))
        assert out.ok and out.lease_token is not None

        with closing(
            PoolEngine(store, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
        ) as eng2:
            _install_fakes(eng2, clock)
            synced = eng2.sync("sbx", [SyncItem(lease_token=out.lease_token)])
            assert len(synced) == 1 and synced[0].status == "ok"
            resolved = eng2.resolve_proxy_lease("sbx", "l1", 1)
            assert (
                isinstance(resolved, ProxyLeaseContext)
                and resolved.access_token == "real-cx-1-v1"
            )
            assert resolved.chatgpt_account_id == "chatgpt-cx-1"

        write_cfg(KEY_A, "usage")
        res = eng.reload()
        assert any(
            sw.reason == "client_revoked" and sw.lease_id == "l1"
            for sw in res.forced_switches
        )
        assert any(
            isinstance(ev, ForcedSwitch) and ev.reason == "client_revoked"
            for ev in events
        )
        assert waker.closed == [("sbx", "l1", 1)]
        waker.closed.clear()

        write_cfg(KEY_B, "runner")
        eng.reload()
        assert waker.closed == []


def test_pool_cooldown_and_background_refresh(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "refresh_margin_s": 600.0,
            "recovery_window_s": 30.0,
            "proxy": {"upstream_cooldown_s": 120.0},
            "clients": [
                {"name": "prox", "key": KEY_B, "role": "runner"},
            ],
            "accounts": [
                {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "h1")},
                {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "h2")},
            ],
        }
    )
    with closing(
        PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    ) as eng:
        fakes = _install_fakes(eng, clock)

        fakes["cl-2"].expires_in_s = 100.0
        eng.observe_upstream_status(
            UpstreamObservation(
                "cl-1",
                "claude",
                "prox",
                "l1",
                429,
                90.0,
                "api.anthropic.com",
                clock(),
                eng.snapshots.ticket(),
            )
        )
        picked = eng.acquire("prox", "px-1", AcquireRequest("claude", "long", "prox"))
        assert (
            picked.ok and picked.lease is not None and picked.lease.account_id == "cl-2"
        )
        eng.refresh_account("cl-1")
        assert eng.snapshots.cooldown_until("cl-1") is None

        fakes["cl-2"].token_ver = 2
        fakes["cl-2"].expires_in_s = 3600.0
        eng.tick()
        resolved_px = eng.resolve_proxy_lease("prox", "px-1", picked.lease.lease_epoch)
        assert (
            isinstance(resolved_px, ProxyLeaseContext)
            and resolved_px.access_token == "real-cl-2-v2"
        )

        rep = eng.report(
            "prox",
            "px-1",
            picked.lease.lease_epoch,
            LeaseReport(error_kind="rate_limit", rate_limit_reset_at=clock() + 300.0),
        )
        assert rep.status == "accepted"
        assert any(
            sw.reason == "rate_limited" and sw.lease_id == "px-1"
            for sw in rep.forced_switches
        )
