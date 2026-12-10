#!/usr/bin/env python3
"""Plot expressive ranges for A, A-prime, and B in one ranked collection split."""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from player_exp_era import main


if __name__ == "__main__":
    main(SCRIPT_DIR, __doc__, include_b=True)
