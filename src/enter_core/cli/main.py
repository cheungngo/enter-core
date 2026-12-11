"""CLI runner entry point (`python -m enter_core.cli.main`)."""

from __future__ import annotations

import sys

from enter_core.cli._app import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
