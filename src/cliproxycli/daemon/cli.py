"""Command-line entrypoint for the `cliproxyclid` daemon."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import select
import signal
import sys
import time
from collections.abc import Sequence
from typing import Any

from cliproxycli._forwarder_shared import raise_soft_nofile_limit

DEFAULT_CONFIG_PATH = "~/.config/cliproxycli/config.toml"
DEFAULT_SHUTDOWN_TIMEOUT_S = 5.0
EXIT_UNSUPPORTED_PLATFORM = 78
_STOP_SIGNALS = frozenset({int(signal.SIGINT), int(signal.SIGTERM)})
_LOG = logging.getLogger("cliproxycli.daemon.cli")


def _ignore_signal(_signum: int, _frame: object) -> None:
    pass


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cliproxyclid",
        description="CLIProxyCLI account-pool daemon and transparent credential proxy.",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("CLIPROXYCLI_CONFIG", DEFAULT_CONFIG_PATH),
        help=(
            "Path to config.toml "
            "(default: $CLIPROXYCLI_CONFIG or ~/.config/cliproxycli/config.toml)"
        ),
    )
    parser.add_argument(
        "--listen",
        default=None,
        help="Override control-plane bind IP address",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override control-plane TCP port",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("CLIPROXYCLI_LOG_LEVEL", "INFO"),
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args(argv)


def _serve_until_signal(daemon: Any, engine: Any, store: Any) -> int:
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    prev_wakeup = signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)
    prev_int = signal.signal(signal.SIGINT, _ignore_signal)
    prev_term = signal.signal(signal.SIGTERM, _ignore_signal)
    poller = select.poll()
    poller.register(wake_r, select.POLLIN)
    try:
        daemon.start()
        while True:
            if poller.poll(500):
                raw = os.read(wake_r, 64)
                stop_sig = next((b for b in raw if b in _STOP_SIGNALS), None)
                if stop_sig is not None:
                    _LOG.info("received signal %d; shutting down", stop_sig)
                    return 0
            engine.snapshots.check()
            store.check()
    except (OSError, ValueError, RuntimeError) as err:
        _LOG.error("daemon failed: %s", err)
        return 1
    finally:
        deadline = time.monotonic() + DEFAULT_SHUTDOWN_TIMEOUT_S
        daemon.stop(timeout=DEFAULT_SHUTDOWN_TIMEOUT_S)
        engine.close(timeout=max(0.1, deadline - time.monotonic()))
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        signal.set_wakeup_fd(prev_wakeup)
        os.close(wake_r)
        os.close(wake_w)


def main(argv: Sequence[str] | None = None) -> int:
    """Run `cliproxyclid` until interrupted by SIGINT or SIGTERM."""
    if sys.platform != "linux":
        _LOG.error(
            "unsupported platform %r: cliproxyclid requires linux",
            sys.platform,
        )
        return EXIT_UNSUPPORTED_PLATFORM
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    raise_soft_nofile_limit(
        on_error=lambda err: _LOG.warning("failed to raise soft NOFILE limit: %s", err)
    )
    config_store_cls = importlib.import_module("cliproxycli.config_store").ConfigStore
    pool_engine_cls = importlib.import_module("cliproxycli.daemon.pool").PoolEngine
    daemon_cls = importlib.import_module("cliproxycli.daemon.server").CLIProxyDaemon
    try:
        store = config_store_cls.load(args.config, listen=args.listen, port=args.port)
    except (OSError, ValueError) as err:
        _LOG.error("failed to load config %s: %s", args.config, err)
        return 2
    except RuntimeError as err:
        _LOG.error("daemon failed to start: %s", err)
        return 1
    try:
        engine = pool_engine_cls(store)
    except (OSError, ValueError, RuntimeError) as err:
        _LOG.error("daemon failed to start: %s", err)
        return 1
    return _serve_until_signal(daemon_cls(engine), engine, store)


if __name__ == "__main__":
    sys.exit(main())
