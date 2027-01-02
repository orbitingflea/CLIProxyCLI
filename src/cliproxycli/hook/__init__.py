"""Stdlib-only Linux launch hook and per-session mini-home isolation package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cliproxycli.hook.cli import main
    from cliproxycli.hook.doctor import run_doctor
    from cliproxycli.hook.exec_cmd import run_exec
    from cliproxycli.hook.protocol import prepare, release, run_gc
    from cliproxycli.hook.state import HookConfig, HookError, resolve_hook_config
    from cliproxycli.hook.template_sync import check_templates, sync_templates
    from cliproxycli.hook.watch import WatchRunner

_LAZY_EXPORTS: dict[str, str] = {
    "HookConfig": "cliproxycli.hook.state",
    "HookError": "cliproxycli.hook.state",
    "WatchRunner": "cliproxycli.hook.watch",
    "check_templates": "cliproxycli.hook.template_sync",
    "main": "cliproxycli.hook.cli",
    "prepare": "cliproxycli.hook.protocol",
    "release": "cliproxycli.hook.protocol",
    "resolve_hook_config": "cliproxycli.hook.state",
    "run_doctor": "cliproxycli.hook.doctor",
    "run_exec": "cliproxycli.hook.exec_cmd",
    "run_gc": "cliproxycli.hook.protocol",
    "sync_templates": "cliproxycli.hook.template_sync",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "HookConfig",
    "HookError",
    "WatchRunner",
    "check_templates",
    "main",
    "prepare",
    "release",
    "resolve_hook_config",
    "run_doctor",
    "run_exec",
    "run_gc",
    "sync_templates",
]
