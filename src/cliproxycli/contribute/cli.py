"""Command-line entrypoint for the `cliproxycli-contribute` Unix HTTP service."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import signal
import sqlite3
import sys
import threading
from collections.abc import Sequence
from contextlib import ExitStack

EXIT_UNSUPPORTED_PLATFORM = 78


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cliproxycli-contribute",
        description="CLIProxyCLI write-only account contribution and re-login service.",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("CLIPROXYCLI_CONTRIBUTE_CONFIG"),
        help="Path to contribute.toml (or set $CLIPROXYCLI_CONTRIBUTE_CONFIG)",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("CLIPROXYCLI_LOG_LEVEL", "INFO"),
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("the following arguments are required: --config")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the contribution intake on its Unix socket until SIGTERM or SIGINT."""
    if sys.platform != "linux":
        print(
            f"unsupported platform {sys.platform!r}: "
            "cliproxycli-contribute requires linux",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_UNSUPPORTED_PLATFORM
    args = _parse_args(argv)
    os.umask(0o077)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        stream=sys.stderr,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    error_text = importlib.import_module("cliproxycli.contribute.common").error_text
    settings_cls = importlib.import_module("cliproxycli.contribute.settings").Settings
    server_cls = importlib.import_module("cliproxycli.contribute.web").Server
    try:
        settings = settings_cls.load(args.config)
        server = server_cls(settings)
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as err:
        print(f"Intake configuration unavailable: {error_text(err)}", flush=True)
        return 78

    def _stop(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    with ExitStack() as cleanup, server:
        for sig in (signal.SIGTERM, signal.SIGINT):
            cleanup.callback(signal.signal, sig, signal.signal(sig, _stop))
        server.serve_forever()
    return 0
