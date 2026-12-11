r"""
The shadow's smoke test: the research loop in shadow (shadow.py) on two
public questions that are not Metaculus questions, with real calls to the
model, search and page fetch, under a cap of at most US$3.00 that the
shadow's meter enforces. It posts nothing, and it makes no Metaculus or
GitHub request. It spends real money, so it is written to run once, on
Alex's yes, and the tests never run it.

The command, from the top of this repository:

    uv run --locked python scripts/shadow_smoke.py --cards tests/fixtures/shadow/smoke_cards.json \
        --out smoke-out --public-key <the seal's public key, base64 or a file> --yes-spend-up-to 3.00

with OPENROUTER_API_KEY and GLASS_EARTH_SHADOW_CREDIT_FLOOR_USD set, and the
loop's other settings as the loop job has them (GLASS_EARTH_SHADOW_EFFORT,
GLASS_EARTH_SHADOW_SEARCH_ROUTE, GLASS_EARTH_SHADOW_PYTHON, and
GLASS_EARTH_DAILY_CAP_USD with GLASS_EARTH_DAILY_CAP_UNTIL_UTC for the
floor). On GitHub: Actions, "Shadow research loop (posts nothing)", Run
workflow, mode smoke. That runs the same command (the smoke job). The two
cards close on 28 January and 4 February 2027; a card closing within 25
minutes (rule) is not started, so later runs need new cards.

The cap: the run budget is the amount given to --yes-spend-up-to, at most
US$3.00 (rule: 2 questions at the US$1.50 question cap). The meter reserves
each call's worst case before it is made and refuses a call that could take
its question past US$1.50 or the run past the budget. Without the flag, with
an amount above 3.00, with a card that mentions Metaculus, with no public
key, or with the credit floor unset, nothing starts and nothing is called.

What exit 0 shows: the model accepted each question's forecast request, the
live parsers read its answer (with the command's cards: a yes/no and a
numeric question), and each question's record was sealed to the public key
given.

What is read from out/ afterwards, by hand, because the exit code does not
check it:
- that the model accepted the research requests (tools, effort, cache marks,
  and reasoning passed back across turns): no stop_reason on the status
  lines is model_error, and no model call in out/spend.jsonl failed. When
  every research call fails, each forecast is still asked for, and a run
  whose forecasts are answered still exits 0;
- that the search route answered and pages were fetched: tool_calls on the
  status lines, and the tool log inside the records. A model that calls no
  tool still exits 0;
- that every real call cost less than its reservation, and that OpenRouter
  reported each cost (out/spend.jsonl);
- that the records open with Alex's private key
  (shadow_seal.open_shadow_box). This script holds no private key and opens
  nothing, so a wrong public key shows only here;
- whether the Python sandbox's probe passed on the runner, or which check
  failed (python_on on the status lines, python_why in the records);
- two measured loop durations and costs.

What it does not prove:
- anything that touches Metaculus: the cards job, the post reads and the
  crowd stripping, the handoff, the yield to a live run, the record job and
  the shadow-log branch do not run;
- forecast quality: two questions say nothing about accuracy;
- AskNews (off here), or multiple choice, date, discrete, group and
  conditional questions;
- throughput: 2 questions at once, not 8; the timings are two samples.

Exit codes: 0 when every card completed with a sealed record; 1 when one
did not (a forecast that could not be sealed ends failed, not_sealed); 2
when it refused to start.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import python_tool  # noqa: E402
import run_log  # noqa: E402
import shadow  # noqa: E402
import shadow_seal  # noqa: E402
import web_tools  # noqa: E402
from agent_loop import metered_completion  # noqa: E402
from spend import SHADOW_QUESTION_CAP_USD, money_display, money_text  # noqa: E402

SPEND_FLAG = "--yes-spend-up-to"
# (rule) two questions at the question cap.
SMOKE_CAP_USD = 2 * SHADOW_QUESTION_CAP_USD
MOST_CARDS = 2
# What the smoke test leaves out of the loop job's settings: AskNews, and its keys.
LEFT_OUT = (web_tools.NEWS_SWITCH_ENV, web_tools.NEWS_PRICE_ENV, "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET")


class SmokeRefused(Exception):
    """The smoke test does not start: nothing is called and nothing spends."""


def spend_limit(raw: str | None) -> Decimal:
    """The run budget the flag allows: more than 0 and at most US$3.00."""
    if raw is None:
        raise SmokeRefused(
            f"it spends real money, so it starts only with {SPEND_FLAG} and an amount of at most "
            f"US${money_text(SMOKE_CAP_USD)}"
        )
    try:
        amount = Decimal(raw.strip())
    except InvalidOperation:
        amount = None
    if amount is None or not amount.is_finite() or amount <= 0 or amount > SMOKE_CAP_USD:
        raise SmokeRefused(f"{SPEND_FLAG} must be more than 0 and at most US${money_text(SMOKE_CAP_USD)}")
    return amount


def load_cards(path: Path) -> list[dict[str, Any]]:
    """The smoke cards: one or two, none that mentions Metaculus, none with a post or a page address."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SmokeRefused(f"the cards file cannot be read ({type(error).__name__})") from None
    cards = data.get("cards") if isinstance(data, dict) else None
    if not isinstance(cards, list) or not 1 <= len(cards) <= MOST_CARDS:
        raise SmokeRefused(f"the cards file must hold 1 to {MOST_CARDS} cards")
    for card in cards:
        if not isinstance(card, dict):
            raise SmokeRefused("a card is not an object")
        if "metaculus" in json.dumps(card).casefold():
            raise SmokeRefused("a card mentions Metaculus; the smoke test runs only on other questions")
        try:
            shadow.question_from_card(card)
            ids = shadow.card_ids(card)
        except (KeyError, TypeError, ValueError) as error:
            raise SmokeRefused(f"a card cannot be read ({type(error).__name__})") from None
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise SmokeRefused("a card has no question id")
        for part in [card] + [card[name] for name in shadow.PART_FIELDS if isinstance(card.get(name), dict)]:
            if part.get("id_of_post") is not None or part.get("page_url"):
                raise SmokeRefused("a card has a post id or a page address")
    return cards


def public_key_text(raw: str) -> str:
    """The seal's public key: the text given, or the text of the file it names."""
    try:
        path = Path(raw)
        if path.is_file():
            return path.read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        pass
    return raw.strip()


def smoke_settings(environ: Mapping[str, str], public_key: str) -> tuple[dict[str, str], shadow.ShadowSettings]:
    """The loop job's settings with this public key and AskNews off. The credit floor must be set."""
    env = {name: value for name, value in environ.items() if name not in LEFT_OUT}
    env[shadow_seal.PUBLIC_KEY_ENV] = public_key
    settings = shadow.settings_from_env(env)
    if settings.seal_public_key is None:
        raise SmokeRefused("--public-key is empty, so nothing could be sealed")
    if settings.credit_floor_usd is None:
        raise SmokeRefused(f"{shadow.CREDIT_FLOOR_ENV} is unset")
    return env, dataclasses.replace(settings, news_price_usd=None)


def smoke_command(
    argv: Sequence[str],
    environ: Mapping[str, str],
    *,
    now_utc: Callable[[], datetime] | None = None,
    complete: Callable[..., Awaitable[Any]] = metered_completion,
    toolbox_factory: Callable[[Any], Callable[[], Any]] | None = None,
    credit_fetch: Callable[[str], dict[str, Any]] | None = None,
    python_status: python_tool.SandboxStatus | None = None,
    runner_loop: Callable[[Awaitable[Any]], Any] | None = None,
) -> int:
    """The smoke test. The fakes the tests give stand in for the model, the tools and OpenRouter's key check."""
    parser = argparse.ArgumentParser(description="The shadow's smoke test: two public questions, at most US$3.00.")
    parser.add_argument("--cards", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--public-key", required=True)
    parser.add_argument(SPEND_FLAG, dest="spend", default=None)
    args = parser.parse_args(list(argv))
    try:
        budget = spend_limit(args.spend)
        cards = load_cards(args.cards)
        env, settings = smoke_settings(environ, public_key_text(args.public_key))
    except (SmokeRefused, shadow.ShadowSettingError) as error:
        run_log.show(f"Shadow smoke: not started: {error}.")
        return 2
    outcomes, meter = shadow.run_in_shadow(
        env,
        settings,
        cards=cards,
        budget=budget,
        out_dir=args.out,
        run_id=environ.get("GITHUB_RUN_ID") or "smoke",
        at_once=len(cards),
        now_utc=now_utc if now_utc is not None else (lambda: datetime.now(timezone.utc)),
        complete=complete,
        toolbox_factory=toolbox_factory,
        credit_fetch=credit_fetch,
        python_status=python_status,
        runner_loop=runner_loop,
    )
    for outcome in outcomes:
        ids = ",".join(str(i) for i in outcome.question_ids)
        run_log.show(
            f"Shadow smoke: question {ids}: {outcome.status}"
            + (f" ({outcome.stop_reason})" if outcome.stop_reason else "")
            + f", {outcome.seconds:.0f} s, US${money_display(outcome.cost_usd)}."
        )
    run_log.show(
        f"Shadow smoke: booked US${money_display(meter.spent_this_run)} of its cap of US${money_text(budget)}."
    )
    finished = len(outcomes) == len(cards) and all(outcome.status == "completed" for outcome in outcomes)
    return 0 if finished else 1


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    environ = dict(os.environ) if environ is None else environ
    if environ.get("GITHUB_ACTIONS") == "true":
        # Workflow logs of a public repository are public: ids, codes, seconds and money only.
        run_log.start_quiet(environ)
    return smoke_command(sys.argv[1:] if argv is None else argv, environ)


if __name__ == "__main__":
    sys.exit(main())
