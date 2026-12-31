"""CLIProxyCLI daemon: pool, lease control plane, proxy bridge, and management API."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cliproxycli.daemon.apps import HttpServerLimits
    from cliproxycli.daemon.pool import PoolEngine
    from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
    from cliproxycli.daemon.types import (
        LeaseReport,
        PoolEvent,
        PoolOptions,
        SyncItem,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "CLIProxyDaemon": "cliproxycli.daemon.server",
    "DaemonOptions": "cliproxycli.daemon.server",
    "HttpServerLimits": "cliproxycli.daemon.apps",
    "LeaseReport": "cliproxycli.daemon.types",
    "PoolEngine": "cliproxycli.daemon.pool",
    "PoolEvent": "cliproxycli.daemon.types",
    "PoolOptions": "cliproxycli.daemon.types",
    "SyncItem": "cliproxycli.daemon.types",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CLIProxyDaemon",
    "DaemonOptions",
    "HttpServerLimits",
    "LeaseReport",
    "PoolEngine",
    "PoolEvent",
    "PoolOptions",
    "SyncItem",
]
