#!/usr/bin/env python3
"""Convenience launcher equivalent to `ncalive-brain` console script."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.cli import main

if __name__ == "__main__":
    sys.exit(main())
