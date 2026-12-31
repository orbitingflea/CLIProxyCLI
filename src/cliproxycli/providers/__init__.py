"""Standalone Claude, Codex, and Antigravity (`agy`) provider adapters."""

from __future__ import annotations

import time
from collections.abc import Callable

from cliproxycli.config import AccountConfig, Config
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import (
    DEFAULT_PROVIDER_COMMANDS,
    ProviderAdapter,
    ProviderCommands,
)
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter


def make_adapter(
    acct: AccountConfig,
    cfg: Config,
    *,
    commands: ProviderCommands = DEFAULT_PROVIDER_COMMANDS,
    clock: Callable[[], float] = time.time,
) -> ProviderAdapter:
    """Construct the provider adapter matching `acct.spec.provider`."""
    if acct.spec.provider == "claude":
        return ClaudeAdapter(acct, cfg, command=commands.claude, clock=clock)
    if acct.spec.provider == "codex":
        return CodexAdapter(acct, cfg, command=commands.codex, clock=clock)
    return AgyAdapter(acct, cfg, command=commands.agy, clock=clock)
