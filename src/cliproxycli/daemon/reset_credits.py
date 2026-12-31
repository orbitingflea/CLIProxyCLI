"""Daemon-level orchestration for Codex and opt-in Claude reset credits."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from cliproxycli.config import ClientConfig, Config
from cliproxycli.daemon.account_state import Reach
from cliproxycli.daemon.pool_state import AccountRead, record_poll
from cliproxycli.model import Provider
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.claude_bun import BunSender, BunWorker
from cliproxycli.providers.claude_credits import (
    ClaudeCreditLogin,
    ClaudeResetCreditsService,
    SendFn,
)
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.reset_claims import ResetClaims, failed
from cliproxycli.reset_credits import (
    ConsumeErrorCode,
    ConsumeResult,
    prune_expired_reset_credits,
)
from cliproxycli.tokens import client_with_key

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_LOG = logging.getLogger("cliproxycli.daemon.reset_credits")


class ResetCreditManager:
    """Manages Codex official-CLI and default-off Claude reset-credit operations."""

    def __init__(
        self,
        initial_cfg: Config,
        *,
        clock: Callable[[], float],
        send_override: SendFn | None = None,
    ) -> None:
        self._clock = clock
        self._send_override = send_override
        self._lock = threading.Lock()
        self._bun_sender: BunSender | None = None
        self._cfg = initial_cfg
        self._closed = False
        self._claiming: set[str] = set()
        self._claims = ResetClaims(initial_cfg.state_dir)
        self._claude_svc: ClaudeResetCreditsService | None = None
        self._apply_cfg_locked(initial_cfg)

    def on_config_changed(self, engine: PoolEngine) -> None:
        """Sync Claude reset-credit worker lifecycle with hot-reloaded config."""
        with engine.lock, self._lock:
            if self._closed:
                return
            old_sender, dropped_workers = self._apply_cfg_locked(engine.cfg)
        if old_sender is not None:
            old_sender.close()
        for worker in dropped_workers:
            worker.stop()

    def close(self) -> None:
        """Stop any running Claude Bun sender workers."""
        with self._lock:
            sender, self._bun_sender = self._bun_sender, None
            self._closed = True
            self._claude_svc = None
        if sender is not None:
            sender.close()

    def refresh_claude_account(
        self, engine: PoolEngine, account_id: str, *, force: bool = False
    ) -> None:
        """Refresh opt-in Claude reset credits for `account_id` if enabled."""
        with engine.lock:
            if account_id not in engine.adapters:
                return
            read = engine.account_read_locked(account_id)
        self._refresh_claude_checked(engine, read, force=force)

    def _refresh_claude_checked(
        self, engine: PoolEngine, read: AccountRead, *, force: bool
    ) -> bool:
        adapter = read.adapter
        if not isinstance(adapter, ClaudeAdapter):
            return False
        bound = self._claude_login(engine, read)
        if isinstance(bound, ConsumeResult):
            return False
        svc, login = bound
        with engine.lock:
            if not read.current_locked(engine):
                return False
            snap = engine.snapshots[adapter.account_id]
        read_at = snap.read_at if snap.health in ("healthy", "rate_limited") else None
        ok = svc.read_credits(login, read_at, force=force)
        with engine.lock:
            return (
                ok
                and read.current_locked(engine)
                and engine.cfg.claude_reset_credits.enabled
            )

    def consume(
        self,
        engine: PoolEngine,
        account_id: str,
        *,
        credit_id: str | None = None,
        client: ClientConfig | None = None,
    ) -> ConsumeResult:
        """Consume one reset credit for `account_id`, refreshing usage on reset."""
        read = self._resolve_target(engine, account_id, client)
        if isinstance(read, ConsumeResult):
            return read
        provider = read.adapter.provider
        with self._lock:
            if account_id in self._claiming:
                return failed(account_id, provider, "busy", credit_id)
            self._claiming.add(account_id)
        try:
            res = self._use(engine, read, credit_id)
            return self._after_consume(engine, read, res) if res.ok else res
        finally:
            with self._lock:
                self._claiming.remove(account_id)

    def heard(self, request_id: str) -> None:
        """Record that the caller got the result of `request_id`."""
        self._claims.heard(request_id)

    def _use(
        self, engine: PoolEngine, read: AccountRead, credit_id: str | None
    ) -> ConsumeResult:
        adapter = read.adapter
        if isinstance(adapter, CodexAdapter):
            return adapter.consume_reset_credit(self._claims, credit_id)
        if isinstance(adapter, ClaudeAdapter):
            bound = self._claude_login(engine, read)
            if isinstance(bound, ConsumeResult):
                return bound
            svc, login = bound
            return svc.claim(login, credit_id)
        return _refuse(
            adapter.account_id, "unsupported_provider", 400, adapter.provider
        )

    def _after_consume(
        self, engine: PoolEngine, read: AccountRead, res: ConsumeResult
    ) -> ConsumeResult:
        adapter = read.adapter
        assert isinstance(adapter, (ClaudeAdapter, CodexAdapter))
        clear_codex = (
            isinstance(adapter, CodexAdapter) and res.outcome != "nothing_to_reset"
        )
        with engine.lock:
            if not read.current_locked(engine):
                return res
            read = engine.account_read_locked(adapter.account_id)
            if clear_codex:
                adapter.clear_reset_credits()
        refreshed = False
        if res.used_by is not None or clear_codex:
            refreshed = _refresh_after_use(engine, read, res.used_by)
        if isinstance(adapter, ClaudeAdapter):
            refreshed = (
                self._refresh_claude_checked(engine, read, force=True) and refreshed
            )
        return replace(
            res,
            refreshed=refreshed,
            reset_credits=prune_expired_reset_credits(
                adapter.metadata().reset_credits, self._clock()
            ),
        )

    def _resolve_target(
        self, engine: PoolEngine, account_id: str, client: ClientConfig | None
    ) -> AccountRead | ConsumeResult:
        with engine.lock:
            acct = engine.accounts.get(account_id)
            adapter = engine.adapters.get(account_id)
            live: ClientConfig | None = None
            if client is not None:
                live = client_with_key(engine.clients, client.name, client.key)
                if live is None:
                    return _refuse(account_id, "unauthorized", 401)
                if live.role != "admin":
                    return _refuse(account_id, "forbidden", 403)
            if acct is None or adapter is None:
                return _refuse(account_id, "unknown_account", 404)
            if live is not None and not live.spec.may_see(acct.spec):
                return _refuse(account_id, "forbidden", 403)
            return engine.account_read_locked(account_id)

    def _claude_login(
        self, engine: PoolEngine, read: AccountRead
    ) -> tuple[ClaudeResetCreditsService, ClaudeCreditLogin] | ConsumeResult:
        adapter = read.adapter
        assert isinstance(adapter, ClaudeAdapter)
        aid = adapter.account_id
        with self._lock:
            svc = self._claude_svc
            if svc is None or not self._cfg.claude_reset_credits.enabled:
                return _refuse(aid, "claude_reset_credits_disabled", 403, "claude")
        try:
            login = adapter.read_credit_credentials()
        except ValueError:
            return failed(aid, "claude", "needs_login")
        except OSError:
            return failed(aid, "claude", "upstream_error")
        with engine.lock, self._lock:
            if self._closed or not engine.cfg.claude_reset_credits.enabled:
                return _refuse(aid, "claude_reset_credits_disabled", 403, "claude")
            current = self._cfg is engine.cfg and read.current_locked(engine)
        return (svc, login) if current else failed(aid, "claude", "busy")

    def _apply_cfg_locked(
        self, cfg: Config
    ) -> tuple[BunSender | None, list[BunWorker]]:
        prev, self._cfg = self._cfg, cfg
        sender = self._bun_sender
        homes = {(a.spec.id, a.spec.provider, a.home) for a in cfg.accounts}
        gone = [
            a.spec.id
            for a in prev.accounts
            if (a.spec.id, a.spec.provider, a.home) not in homes
        ]
        workers = [sender.detach_account(aid) for aid in gone] if sender else []
        dropped = [worker for worker in workers if worker is not None]
        cc = cfg.claude_reset_credits
        if not cc.enabled:
            self._bun_sender = None
            return sender, dropped

        old = prev.claude_reset_credits
        send = self._send_override
        if send is None:
            paths = (cc.bun_path, cc.claude_path)
            if sender is None or paths != (old.bun_path, old.claude_path):
                send = self._bun_sender = BunSender(*paths)
            else:
                send = sender
        if self._claude_svc is None:
            self._claude_svc = ClaudeResetCreditsService(
                send, self._clock, self._claims
            )
        self._claude_svc.configure(
            send=send,
            read_interval_s=cc.read_interval_s,
            retry_interval_s=cc.retry_interval_s,
        )
        return (sender if sender is not self._bun_sender else None), dropped


def _refuse(
    aid: str,
    error: ConsumeErrorCode,
    http_status: int,
    provider: Provider | None = None,
) -> ConsumeResult:
    return ConsumeResult(False, aid, provider, error=error, http_status=http_status)


def _refresh_after_use(
    engine: PoolEngine, read: AccountRead, used_by: str | None
) -> bool:
    adapter = read.adapter
    assert isinstance(adapter, (ClaudeAdapter, CodexAdapter))
    try:
        snap = adapter.read_usage(force=True)
        if used_by is not None and adapter.credit_owner() != used_by:
            return False
        reach: Reach = "windows" if used_by is None else "account"
        stored = record_poll(engine, read, snap, engine.now(), reach=reach)
        return stored is not None and snap.health == "healthy"
    except (LookupError, OSError, ValueError, RuntimeError) as err:
        _LOG.warning(
            "account %s: refresh after a reset credit failed (%s)",
            adapter.account_id,
            type(err).__name__,
        )
        return False
