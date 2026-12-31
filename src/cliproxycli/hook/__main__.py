"""Entrypoint for `python3 -m cliproxycli.hook`."""

from __future__ import annotations

import sys

from cliproxycli.hook.cli import main

if __name__ == "__main__":
    sys.exit(main())
