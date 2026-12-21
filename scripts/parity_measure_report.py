"""
What Alex asked of parity measurement 2, from the JSON that
scripts/parity_measure.py wrote. (rule) His ruling 7 of 21 Dec 2026: "Report
the cost per draw, how many hit the limit, and the cost of a 60-question day
at 3 draws and at 5. Our spending rule: an upgrade must add more than
17 x c / 3.0 points a question, where c is its extra cost a question in USD.
Show that bar for each option."

    <bot venv python> scripts\\parity_measure_report.py <result>.json

It prints:
- the cost per draw: mean, median and max, each draw with its parsing;
- how many replies ended at the token limit, and what the bot did with them
  (it drops them: ruling 5);
- for 3 and for 5 draws a question: the draws' cost a question at the mean
  cost a draw, a 60-question day (60 times that, as the note of 20 Dec
  counted it) and the bar, 17 x c / 3.0 points a question. c is the draws'
  cost: the research, its summary and the single forecast are made either
  way (ruling 6), so the draws are all that parity adds;
- how many draws a question gets under the bot's own gate when its draws
  cost what was measured, with the room ruling 6 keeps for the single
  forecast and without it. The gate is not copied here: each case goes
  through parity.choose_plan, parity.Gate and parity.run_draws, with draws
  that book the measured money and make no call.

It reads that one file: no model call, no network, no key, no cost. It
prints no forecast value, and the file holds none. Figures are labelled (m)
measured by the run, (c) calculated here from them, (rule) Alex's words.
Exit code 0, or 2 when the file cannot be used.

--before-usd is what a question has booked before its draws start (its
research and summary). The fixtures carry no research, so the default is 0;
give it more than once to see several. --single-usd is what the single
forecast books when it is made; the default is its worst case, the most it
can book.
"""

from __future__ import annotations

import os

# Set before parity brings in forecasting_tools and litellm, as
# scripts/parity_measure.py does and for its reason: in its default mode
# litellm loads a .env file from the folders above its own, every name in it.
os.environ["LITELLM_MODE"] = "PRODUCTION"
os.environ["GLASS_EARTH_SKIP_DOTENV"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import contextlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from decimal import Decimal, InvalidOperation  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterable, Iterator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    # forecasting_tools warns, when it is first imported, that no Metaculus
    # token is set. This script needs none and asks Metaculus nothing.
    logging.getLogger("forecasting_tools").setLevel(logging.ERROR)

import parity  # noqa: E402
from spend import ZERO, money_display  # noqa: E402

# (rule) "an upgrade must add more than 17 x c / 3.0 points a question, where
# c is its extra cost a question in USD".
BAR_POINTS = Decimal("17")
BAR_USD = Decimal("3.0")
# (rule) "the cost of a 60-question day at 3 draws and at 5".
QUESTIONS_A_DAY = 60
OPTIONS = (parity.MIN_DRAWS, parity.DRAWS)
CENT = Decimal("0.01")
# A draw call that got no reply is booked at its worst case, not at a cost.
NO_REPLY = ("timeout", "api_error")


class Unusable(Exception):
    """The file is not a result of scripts/parity_measure.py that this report can read."""


def usd(amount: Decimal) -> str:
    return f"US${money_display(amount)}"


def bar(extra_usd: Decimal) -> Decimal:
    """(rule) The points a question an upgrade must add to pay for an extra cost of extra_usd a question."""
    return BAR_POINTS * extra_usd / BAR_USD


def _money(value: Any, what: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise Unusable(f"{what} is not an amount of money") from None
    if not amount.is_finite() or amount < ZERO:
        raise Unusable(f"{what} is not an amount of money")
    return amount


def load(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Unusable(f"{path} cannot be read ({type(error).__name__})") from None
    if not isinstance(result, dict) or not isinstance(result.get("draws"), list) or not isinstance(result.get("inputs"), list):
        raise Unusable(f"{path} is not a result of scripts/parity_measure.py")
    return result


# ------------------------------------------------------------------ the measured draws


@dataclass(frozen=True)
class Draw:
    number: int
    fixture_id: Any
    read: bool
    # Whether the draw call got a reply: its money is then a cost, not a worst case.
    replied: bool
    at_limit: bool
    dropped: bool
    booked: Decimal
    output_tokens: int | None
    seconds: float | None


def measured_draws(result: dict[str, Any]) -> list[Draw]:
    """The draws that reached the model, in run order. A draw a limit refused made no call and is left out."""
    draws: list[Draw] = []
    for row in result["draws"]:
        if not isinstance(row, dict) or not row.get("draw_call_made"):
            continue
        at_limit = row.get("at_limit")
        if at_limit is None:
            # A result of the first measurement holds the finish reason only.
            at_limit = row.get("finish_reason") == "length"
        draws.append(
            Draw(
                number=row.get("draw"),
                fixture_id=row.get("fixture_id", row.get("question_id")),
                read=row.get("outcome") == "ok",
                replied=not (row.get("stage") == "draw" and row.get("failure") in NO_REPLY),
                at_limit=bool(at_limit),
                dropped=bool(row.get("dropped")),
                booked=_money(row.get("booked_usd"), f"draw {row.get('draw')}'s booked_usd"),
                output_tokens=row.get("output_tokens") if isinstance(row.get("output_tokens"), int) else None,
                seconds=row.get("draw_call_seconds") if isinstance(row.get("draw_call_seconds"), (int, float)) else None,
            )
        )
    return draws


def spread(values: list[Any]) -> tuple[Any, Any, Any]:
    """(the least, the median, the most)."""
    return min(values), statistics.median(values), max(values)


# ------------------------------------------------------------------ the gate


@dataclass(frozen=True)
class Outcome:
    """What one question got under the gate. Counts, money and limit names only."""

    started: int
    read: int
    retried: bool
    stopped_by: str | None
    # Whether the draws read are the question's forecast (parity.DrawRun.stands).
    stands: bool
    # Today's single forecast, kept unposted: when it was made, or why not. None when no room is kept for it.
    single: str | None
    booked: Decimal

    def text(self) -> str:
        parts = [f"{self.read} read of {self.started} started"]
        if self.retried:
            parts.append("its retry round made")
        if self.stopped_by is not None:
            parts.append(f"stopped by the {self.stopped_by}")
        text = ", ".join(parts)
        if not self.stands:
            text += "; the question falls back to today's single call"
        elif self.single is not None:
            text += f"; single forecast {self.single}"
        return f"{text}; {usd(self.booked)} booked in all"


class _NotRead(Exception):
    """A measured draw that gave no forecast."""


@contextlib.contextmanager
def _parity_logs_kept_back() -> Iterator[None]:
    """parity.run_draws logs a warning for each draw that fails. Here they are replays of the measured ones."""
    logger = logging.getLogger(parity.__name__)
    before = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(before)


def question_under_gate(
    *,
    cap: Decimal,
    draw_worst: Decimal,
    single_worst: Decimal,
    before: Decimal,
    draws: Iterable[tuple[Decimal, bool]],
    single_usd: Decimal,
    room_for_single: bool,
    runner: Callable[[Any], Any] = asyncio.run,
) -> Outcome:
    """
    One question through the bot's own gate, with no model call. `draws`
    gives, for each draw the gate lets start, what it books and whether it is
    read; `before` is what the question booked before its draws. The plan is
    the bot's for a question with the day's money to spare (five draws and
    the single forecast); without room for the single forecast it is five
    draws alone, which is the gate as it stood before ruling 6. After the
    draws the single forecast is made as GlassEarthBot._parity_draws_for
    makes it: when the draws stand and the cap still has its worst case.
    """
    booked = [before]
    supply = iter(draws)
    plan = parity.choose_plan(room=cap, draw_worst=draw_worst, old_worst=single_worst, max_usd=cap)
    if not room_for_single:
        plan = replace(plan, level=parity.LEVEL_FIVE, old_forecast=False)
    gate = parity.Gate(plan, lambda: booked[0])
    ticks = itertools.count()
    started = 0
    ran_out = False

    async def make_draw(number: int) -> None:
        nonlocal started, ran_out
        try:
            cost, read = next(supply)
        except StopIteration:
            ran_out = True
            raise _NotRead() from None
        started += 1
        booked[0] += cost
        if not read:
            raise _NotRead()

    async def make_single() -> dict[str, Any]:
        booked[0] += single_usd
        gate.old_settled = True
        return {"made": True}

    with _parity_logs_kept_back():
        run = runner(
            parity.run_draws(
                plan=plan,
                gate=gate,
                make_draw=make_draw,
                refusal_of=lambda error: None,
                timer=lambda: float(next(ticks)),
                make_old=make_single if plan.old_forecast else None,
            )
        )
    if ran_out:
        raise ValueError("The gate let more draws start than were given")
    single: str | None = None
    if plan.old_forecast:
        if run.old is not None:
            single = f"made before draw {run.old['before_draw']}"
        elif not run.stands:
            single = "not made"
        elif run.limited in parity.LIMITS_THAT_DROP_OLD:
            single = f"not made ({run.limited})"
        else:
            refusal = gate.refusal(plan.old_worst_usd)
            if refusal is None:
                booked[0] += single_usd
                single = "made after the draws"
            else:
                single = f"not made (no room under the {refusal})"
    return Outcome(
        started=started,
        read=len(run.read),
        retried=run.retried,
        stopped_by=run.limited,
        stands=run.stands,
        single=single,
        booked=booked[0],
    )


# ------------------------------------------------------------------ the report


def lines(
    result: dict[str, Any],
    *,
    before_usd: list[Decimal],
    single_usd: Decimal | None,
    runner: Callable[[Any], Any] = asyncio.run,
) -> list[str]:
    draws = measured_draws(result)
    rows = [row for row in result["draws"] if isinstance(row, dict)]
    request = result.get("request") if isinstance(result.get("request"), dict) else {}
    limit = request.get("max_tokens")
    planned = sum(item.get("draws_planned", 0) for item in result["inputs"] if isinstance(item, dict))
    out = [
        f"Parity measurement under the label {result.get('label')}, "
        + ("paid" if result.get("paid") else "on fakes (no figure below is a real cost)")
        + f", code {str(result.get('code_commit'))[:7]}.",
        f"Draws: {len(draws)} made of {planned} planned, {sum(1 for draw in draws if draw.read)} read, "
        f"{sum(1 for draw in draws if not draw.read)} not read; stopped by: {result.get('stopped_by') or 'nothing'}. "
        f"Model {str(result.get('model')).removeprefix('openrouter/')} at reasoning effort {result.get('effort')}, "
        f"at most {limit} tokens a draw. (m)",
    ]
    refused = sum(1 for row in rows if row.get("outcome") == "refused")
    if refused:
        out.append(f"{refused} more draw(s) were refused by a limit before their call and are in no figure below. (m)")
    replied = [draw for draw in draws if draw.replied]
    if not replied:
        out.append("No draw call got a reply, so there is no cost per draw to report.")
        return out
    costs = [draw.booked for draw in replied]
    mean = sum(costs, ZERO) / len(costs)
    _, median, most = spread(costs)
    out.append(
        f"Cost per draw, its parsing included: mean {usd(mean)}, median {usd(median)}, max {usd(most)}; "
        f"{usd(sum(costs, ZERO))} for the {len(costs)} draws that got a reply. (m)"
    )
    no_reply = [draw for draw in draws if not draw.replied]
    if no_reply:
        out.append(
            f"{len(no_reply)} draw call(s) got no reply (an error or a timeout) and were booked at their worst case, "
            f"{usd(sum((draw.booked for draw in no_reply), ZERO))} in all: left out of the cost per draw. (m)"
        )
    at_limit = [draw for draw in replied if draw.at_limit]
    by_fixture = ", ".join(
        f"{fixture_id}: {sum(1 for draw in at_limit if draw.fixture_id == fixture_id)} of "
        f"{sum(1 for draw in replied if draw.fixture_id == fixture_id)}"
        for fixture_id in dict.fromkeys(draw.fixture_id for draw in replied)
    )
    out.append(f"Ended at the token limit: {len(at_limit)} of {len(replied)} (m). By question, {by_fixture}.")
    if at_limit:
        dropped = sum(1 for draw in at_limit if draw.dropped)
        read = sum(1 for draw in at_limit if draw.read)
        whole = [draw.booked for draw in replied if not draw.at_limit]
        out.append(
            f"  Of those {len(at_limit)}: {dropped} dropped by the bot (ruling 5), {read} read as an answer. "
            f"One cost {usd(sum((draw.booked for draw in at_limit), ZERO) / len(at_limit))} on average"
            + (f", a draw that stopped by itself {usd(sum(whole, ZERO) / len(whole))}" if whole else "")
            + ". (m)"
        )
    tokens = [draw.output_tokens for draw in replied if draw.output_tokens is not None]
    if tokens:
        least, middle, top = spread(tokens)
        out.append(f"Output tokens a draw, reasoning included: {least} to {top}, median {middle:g}; the limit is {limit}. (m)")
    seconds = [draw.seconds for draw in replied if draw.seconds is not None]
    if seconds:
        least, middle, top = spread(seconds)
        out.append(f"Seconds a draw call: {least:.1f} to {top:.1f}, median {middle:.1f}. (m)")
    out.append(
        f"At the mean cost a draw, with c the draws' cost a question (the research, its summary and the single "
        f"forecast are made either way), and the bar {BAR_POINTS} x c / {BAR_USD} points a question (rule):"
    )
    for count in OPTIONS:
        extra = count * mean
        out.append(
            f"  {count} draws: c = {usd(extra)} a question (c); a {QUESTIONS_A_DAY}-question day "
            f"US${(QUESTIONS_A_DAY * extra).quantize(CENT)} (c); the bar: more than {bar(extra).quantize(CENT)} "
            f"points a question (c)."
        )
    out.extend(gate_lines(result, replied, mean=mean, median=median, most=most, before_usd=before_usd, single_usd=single_usd, runner=runner))
    return out


def gate_lines(
    result: dict[str, Any],
    replied: list[Draw],
    *,
    mean: Decimal,
    median: Decimal,
    most: Decimal,
    before_usd: list[Decimal],
    single_usd: Decimal | None,
    runner: Callable[[Any], Any],
) -> list[str]:
    gate = result.get("gate") if isinstance(result.get("gate"), dict) else None
    inputs = {
        item.get("question_id"): item
        for item in result["inputs"]
        if isinstance(item, dict) and "single_forecast_worst_case_usd" in item and "worst_case_usd" in item
    }
    if gate is None or not inputs:
        return ["The result holds no figures of the bot's gate (it is from before 21 Dec 2026): no count of draws a question gets."]
    cap = _money(gate.get("question_cap_usd"), "the gate's question_cap_usd")
    worst = {
        question_id: (
            _money(item["worst_case_usd"], f"question {question_id}'s worst_case_usd"),
            _money(item["single_forecast_worst_case_usd"], f"question {question_id}'s single_forecast_worst_case_usd"),
        )
        for question_id, item in inputs.items()
    }
    # For the rows at one cost a draw: the fixture whose draw is dearest at its worst case.
    dearest = max(worst, key=lambda question_id: worst[question_id][0])
    out: list[str] = []
    if gate.get("high_value_question_cap_usd") is not None:
        # Answer 6 of 21 Dec 2026, evening: a high-value question has its own cap. These rows use the low one.
        high = _money(gate["high_value_question_cap_usd"], "the gate's high_value_question_cap_usd")
        out.append(
            f"The rows below model a low-value question's cap, {usd(cap)} (rule). A high-value question's cap, "
            f"{usd(high)} (rule), is not modelled here."
        )

    def both(draw_worst: Decimal, single_worst: Decimal, before: Decimal, supply: Callable[[], Iterable[tuple[Decimal, bool]]]) -> list[str]:
        made = []
        for room, label in ((True, "room kept for the single forecast"), (False, "no room kept")):
            outcome = question_under_gate(
                cap=cap,
                draw_worst=draw_worst,
                single_worst=single_worst,
                before=before,
                draws=supply(),
                single_usd=single_worst if single_usd is None else single_usd,
                room_for_single=room,
                runner=runner,
            )
            made.append(f"      {label}: {outcome.text()}")
        return made

    for before in before_usd:
        out.append(
            f"Draws a question gets under the bot's gate (c): cap {usd(cap)} a question (rule), {usd(before)} booked "
            f"before its draws, the single forecast taken at "
            + ("its worst case" if single_usd is None else usd(single_usd))
            + " when made."
        )
        draw_worst, single_worst = worst[dearest]
        out.append(
            f"  With the worst cases of question {dearest} (a draw {usd(draw_worst)}, the single forecast "
            f"{usd(single_worst)}) and every draw read:"
        )
        for name, cost in (("mean", mean), ("median", median), ("max", most)):
            out.append(f"    each draw at the {name}, {usd(cost)}:")
            out.extend(both(draw_worst, single_worst, before, lambda cost=cost: itertools.repeat((cost, True))))
        out.append("  With each question's own worst cases and its own measured draws in run order:")
        for question_id, (draw_worst, single_worst) in worst.items():
            own = [draw for draw in replied if draw.fixture_id == question_id]
            for start in range(0, len(own), parity.DRAWS):
                chunk = own[start: start + parity.DRAWS]
                # A draw past the chunk (a retry round's) takes the question's next measured draw.
                order = own[start:] + own[:start]
                numbers = ", ".join(str(draw.number) for draw in chunk)
                out.append(f"    question {question_id}, draws {numbers} of the run:")
                out.extend(
                    both(
                        draw_worst,
                        single_worst,
                        before,
                        lambda order=order: itertools.cycle([(draw.booked, draw.read) for draw in order]),
                    )
                )
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="What Alex asked of parity measurement 2, from the JSON that scripts/parity_measure.py wrote."
    )
    parser.add_argument("result", type=Path, help="the JSON that scripts/parity_measure.py wrote")
    parser.add_argument(
        "--before-usd",
        action="append",
        default=None,
        help="what a question has booked before its draws start (research and summary); default 0; may be given more than once",
    )
    parser.add_argument(
        "--single-usd",
        default=None,
        help="what the single forecast books when it is made; default: its worst case",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    runner: Callable[[Any], Any] = asyncio.run,
    say: Callable[[str], None] = print,
) -> int:
    args = parse_args(argv)
    try:
        before_usd = [_money(value, "--before-usd") for value in (args.before_usd or ["0"])]
        single_usd = _money(args.single_usd, "--single-usd") if args.single_usd is not None else None
        result = load(args.result)
        report = lines(result, before_usd=before_usd, single_usd=single_usd, runner=runner)
    except Unusable as refusal:
        say(f"No report: {refusal}.")
        return 2
    for line in report:
        say(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
