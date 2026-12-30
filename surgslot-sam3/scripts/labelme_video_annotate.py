#!/usr/bin/env python3
"""Deprecated compatibility entry point for :mod:`video_annotate`."""

from pathlib import Path
import sys


SAM3_ROOT = Path(__file__).resolve().parents[1]
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from video_annotate.sam3_engine import *  # noqa: F401,F403,E402
from video_annotate.sam3_engine import main as legacy_main  # noqa: E402


if __name__ == "__main__":
    legacy_main()
