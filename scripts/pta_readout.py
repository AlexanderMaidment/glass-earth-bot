"""
The PT-A read-out from the command line. It reads a pairs file and prints a
short plain report: the paired gain of the research loop over the live path,
its bootstrap interval, the completion and cost checks, and PASS, FAIL or
OPEN for each round and for the rounds pooled. pta_readout.py, at the top of
this repository, says what it reads and how it decides.

    uv run --locked python scripts/pta_readout.py --pairs <pairs.jsonl>
        [--gate two_sided_95|one_sided_80] [--out <readout.json>]

The gate comes from --gate, else GLASS_EARTH_PTA_GATE, else two_sided_95. It
reads one local file and writes at most one: no network, no key, no cost.
The exit code is 0 when the read-out is made, whatever its verdict, and 1 when
it stops or refuses.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# This script has the same name as the module at the top of the repository, so the top goes first
# on the path, ahead of this folder, even when it is on the path already.
sys.path.insert(0, str(ROOT))

import pta_readout  # noqa: E402

if __name__ == "__main__":
    sys.exit(pta_readout.main())
