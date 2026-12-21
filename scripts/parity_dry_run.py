"""
Prints parity's dry-run table again (tests/parity_dry_day.py): the calls and
cost of a question at each level of the plan at listed prices, the cost of
a MiniBench day, and how many of its questions get five draws at each daily
cap. No model call and no network: the bot runs on the tests' fakes, and the
costs come from the spend log and spend.MODEL_PRICES.

From the repository's top folder (under a minute):

    .venv\\Scripts\\python.exe scripts\\parity_dry_run.py
    .venv\\Scripts\\python.exe scripts\\parity_dry_run.py --questions 60 --caps 4.30 19.40 --at-once 1 8

With --mixed AMOUNT it prints instead the mixed day of 40 and 60 questions
with GLASS_EARTH_PARITY_NUMERIC on (dry.mixed_days), a draw costing AMOUNT.
A numeric draw and a re-ask can have costs of their own, and a share of the
numeric draws can be asked again:

    .venv\\Scripts\\python.exe scripts\\parity_dry_run.py --mixed 0.0228
    .venv\\Scripts\\python.exe scripts\\parity_dry_run.py --mixed 0.0228 --numeric-draw 0.03 --reask 0.03 --reask-share 0.1
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import support  # noqa: E402,F401  First: it blocks the network and keeps litellm on its local price list.

import parity  # noqa: E402
import parity_dry_day as dry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parity's dry run on fakes: prints the table.")
    parser.add_argument("--spend", type=Path, default=ROOT / "forecasts" / "spend.jsonl", help="the spend log read for costs and counts")
    parser.add_argument("--day", default=None, help="the UTC day modelled (default: the day after the log's last day)")
    parser.add_argument("--questions", type=int, default=60)
    parser.add_argument("--caps", nargs="+", default=["4.30", "19.40"])
    parser.add_argument("--at-once", nargs="+", type=int, default=[1, 8], help="questions side by side")
    parser.add_argument("--max-usd", default=None, help="the per-question cap (default: GLASS_EARTH_PARITY_MAX_USD's default)")
    parser.add_argument(
        "--high-value-max-usd", default=None,
        help="a high-value question's cap, which every question of the day here has "
        "(default: GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD's default)",
    )
    parser.add_argument("--mixed", type=Decimal, default=None, metavar="AMOUNT", help="the mixed day, a draw at this many US dollars")
    parser.add_argument("--numeric-draw", type=Decimal, default=None, metavar="AMOUNT", help="with --mixed: a numeric or discrete draw's cost (default: --mixed's)")
    parser.add_argument("--reask", type=Decimal, default=None, metavar="AMOUNT", help="with --mixed: a re-ask's cost (default: --numeric-draw's)")
    parser.add_argument("--reask-share", type=Decimal, default=Decimal(0), metavar="SHARE", help="with --mixed: the share of numeric and discrete draws asked again, 0 to 1 (default 0)")
    args = parser.parse_args(argv)
    spend = args.spend.resolve()
    inputs = dry.measure(spend, args.day)
    if args.mixed is not None:
        print(dry.mixed_days(
            inputs, spend, draw_usd=args.mixed, numeric_draw_usd=args.numeric_draw, reask_usd=args.reask,
            reask_share=args.reask_share,
        ))
        return 0
    days = [
        dry.run_day(inputs, spend_path=spend, cap=cap, questions=args.questions, at_once=at_once,
                    scenario=scenario, max_usd=args.max_usd, on=on, high_value_max_usd=args.high_value_max_usd)
        for on, scenario in ((False, dry.SCENARIOS[0]), *((True, scenario) for scenario in dry.SCENARIOS))
        for cap in args.caps
        for at_once in args.at_once
    ]
    max_usd = Decimal(args.max_usd) if args.max_usd else parity.DEFAULT_MAX_USD
    high = Decimal(args.high_value_max_usd) if args.high_value_max_usd else parity.DEFAULT_HIGH_VALUE_MAX_USD
    print(dry.table(inputs, spend, days, questions=args.questions, max_usd=max_usd, high_value_max_usd=high))
    return 0


if __name__ == "__main__":
    sys.exit(main())
