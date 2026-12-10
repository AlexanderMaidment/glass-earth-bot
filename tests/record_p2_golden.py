"""
Records the P2 dry run's switch-off golden, tests/fixtures/p2_mix/golden_off.json:
the 60-question mix (tests/p2_mix.py) run once with GLASS_EARTH_P2_NUMERIC
unset, one question at a time, on fake models and a fake Metaculus. Nothing
is spent and nothing leaves this computer.

    python tests/record_p2_golden.py [--force] [--out PATH]

It refuses to overwrite a file without --force, and prints the file's
SHA-256 (of its bytes with LF line endings), which tests/test_p2_dry_run.py
pins, so that a new recording shows in review. Its name does not match
test*.py, so the test suite never runs it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import REPO, OfflineTestCase  # isort: skip

from p2_mix import GOLDEN_FILE, file_sha256, golden_text, golden_view, run_mix

QUESTIONS = 60


class _Recording(OfflineTestCase):
    """A test case only for its fakes and its own empty folder."""

    def runTest(self) -> None:  # unittest needs one method to make a case
        pass


def _commit() -> str:
    try:
        found = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return found.stdout.strip()


def record() -> dict:
    case = _Recording()
    case.setUp()
    try:
        result = run_mix(case, switch=None)
    finally:
        case.tearDown()
        case.doCleanups()
    counts = {
        "forecasts": len(result.forecasts),
        "comments": len(result.comments),
        "records": len(result.records),
    }
    if any(n != QUESTIONS for n in counts.values()) or result.exceptions or result.posted_twice:
        raise SystemExit(
            f"Not recorded: every one of the {QUESTIONS} questions must post once ({counts}; "
            f"exceptions {result.exceptions}; posted twice {result.posted_twice})"
        )
    return golden_view(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="overwrite the file if it exists")
    parser.add_argument("--out", type=Path, default=GOLDEN_FILE, help="where to write (default: the golden file)")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists() and not args.force:
        print(f"{out} exists; record again with --force", file=sys.stderr)
        return 2
    text = golden_text(record(), commit=_commit())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("ascii"))
    print(f"Recorded {out}")
    print(f"SHA-256 (LF line endings): {file_sha256(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
