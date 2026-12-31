"""Write-only account contribution and re-login service for CLIProxyCLI."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cliproxycli.contribute.registry import Registry

_LAZY_EXPORTS: dict[str, str] = {
    "Registry": "cliproxycli.contribute.registry",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Registry"]
