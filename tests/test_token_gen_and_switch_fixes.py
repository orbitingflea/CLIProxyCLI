"""Regression tests for exact token stamps, proxy deadline wake, and switch dedup."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from _proxy_helpers import HOST, open_tls, running_proxy
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.pool_state import cache_access_token_locked
from cliproxycli.model import AcquireRequest
from cliproxycli.providers.base import IssuedCredential
from cliproxycli.proxy.ca import CertificateAuthority


def _pool_cfg(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "clients": [
            {"name": "prox", "key": KEY_A, "role": "runner"},
            {
                "name": "other",
                "key": "other-key-" + "0" * 16,
                "role": "runner",
            },
        ],
        "accounts": [
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "h1"),
                "allowed_cwd_prefixes": ["/allowed"],
            },
        ],
    }
    raw.update(extra)
    return raw


def test_expiryless_token_replaced_by_known_expiry_and_rejected_ticket_blocked(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_pool_cfg(tmp_path))
    eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    _install_fakes(eng, clock)

    with eng.lock:
        t1 = eng.snapshots.ticket()
        t2 = eng.snapshots.ticket()
        t3 = eng.snapshots.ticket()
        c_no_exp = IssuedCredential(
            "claude", "cl-1", {}, "sha-1", expires_at=None, access_token="tok-same"
        )
        stamp1 = cache_access_token_locked(eng, c_no_exp, t1)
        assert stamp1 is not None
        assert eng.snapshots.holds_token("cl-1", stamp1)

        c_with_exp = IssuedCredential(
            "claude",
            "cl-1",
            {},
            "sha-2",
            expires_at=clock() + 120.0,
            access_token="tok-same",
        )
        stamp3 = cache_access_token_locked(eng, c_with_exp, t3)
        assert stamp3 is not None and stamp3 != stamp1
        assert eng.token_cache["cl-1"].expires_at == clock() + 120.0
        assert not eng.snapshots.holds_token("cl-1", stamp1)
        assert eng.snapshots.holds_token("cl-1", stamp3)

        c_late = IssuedCredential(
            "claude",
            "cl-1",
            {},
            "sha-3",
            expires_at=clock() + 60.0,
            access_token="tok-different",
        )
        assert cache_access_token_locked(eng, c_late, t2) is None
        assert not eng.snapshots.holds_token("cl-1", t2.split()[0])
        assert eng.snapshots.holds_token("cl-1", stamp3)
    eng.close()


def test_shortened_grace_deadline_wakes_idle_proxy_tunnel(tmp_path: Path) -> None:
    class _LiveClock(FakeClock):
        def __call__(self) -> float:
            return time.time()

    async def _run() -> None:
        clock = _LiveClock()
        cfg = parse_config(_pool_cfg(tmp_path, switch_grace_s=300.0, lease_ttl_s=600.0))
        eng = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
        _install_fakes(eng, clock)
        ca = CertificateAuthority.ensure(tmp_path / "ca")
        async with running_proxy(cfg, eng, ca) as (proxy, addr):
            eng.set_tunnel_waker(proxy.registry)
            acq = eng.acquire(
                "prox",
                "l-wake",
                AcquireRequest("claude", "long", "prox", cwd="/allowed/w"),
            )
            assert acq.ok and acq.proxy_credential is not None
            reader, writer = await open_tls(addr, HOST, acq.proxy_credential, ca)

            acct = cfg.accounts[0]
            disabled_cfg = replace(
                cfg, accounts=(replace(acct, spec=replace(acct.spec, disabled=True)),)
            )
            eng.reload(disabled_cfg)
            assert eng.lease_core.records["prox", "l-wake"].leave_by is not None

            short_cfg = replace(disabled_cfg, switch_grace_s=0.15)
            started = time.monotonic()
            eng.reload(short_cfg)
            data = await asyncio.wait_for(reader.read(64), timeout=3.0)
            elapsed = time.monotonic() - started
            assert data == b""
            assert elapsed < 2.5
            writer.close()
        eng.close()

    asyncio.run(_run())
