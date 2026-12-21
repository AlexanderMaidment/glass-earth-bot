"""
Parity's dry run on fakes (parity.py, GLASS_EARTH_PARITY): what a question
costs at each level of the plan, what a MiniBench day of them costs, and how
many of the day's questions get five draws under a daily cap. Nothing here
calls a model or reaches a network: the bot runs on the tests' fakes
(support.py, imported first, blocks the network), and each fake call reports
the cost below for its kind. scripts/parity_dry_run.py prints the table.

Inputs, each labelled in the table:
- (m) From a spend log (forecasts/spend.jsonl), forecast runs only, over the
  7 complete UTC days before the day modelled: the mean reported cost of each
  kind of today's calls, and the mean tokens of today's forecast call. The
  bot's own reading of the same log (parity.read_history) gives the
  single-call price and the busiest of the 14 days.
- (c) A draw's cost: the parity model's listed price (spend.MODEL_PRICES,
  from OpenRouter's public list) times today's forecast call's mean tokens.
- (e) A draw at its reasoning effort (parity.DRAW_EFFORT) writes as many
  tokens as today's forecast call does. The second scenario takes the draw's
  output limit instead (main.PARITY_DRAW_MAX_TOKENS), its worst case. Every question of the day is binary, from
  MiniBench, at full value (GLASS_EARTH_MINIBENCH_FULL_VALUE, as live). So every question is high value by the
  bot's own test, and its per-question cap is the high-value one (GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD; Alex's
  answer 6 of 21 Dec 2026, evening).
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
from parity_fakes import ParityTestCase, binary
from spend import FORECAST_RUN_MODES, ZERO, money_text, price_for

# Today's calls by spend-log purpose, and the fakes' name for each kind.
KINDS = {"researcher": "research", "summarizer": "summary", "forecaster": "forecast", "parser": "parser"}
LEVELS = (parity.LEVEL_FULL, parity.LEVEL_FIVE, parity.LEVEL_THREE, parity.LEVEL_SINGLE)
SCENARIOS = ("today's tokens", "output limit")
# The row of a run with the switch off: today's bot, for comparison.
OFF = "parity off"


@dataclass(frozen=True)
class Inputs:
    """What the dry run takes from the spend log."""

    day: str
    first_day: str
    last_day: str
    calls_read: int
    # Kind of call: its mean reported cost (m) and the model most used for it.
    cost: dict[str, Decimal]
    model: dict[str, str]
    # Today's forecast call: mean prompt and completion tokens (m).
    forecast_tokens: tuple[int, int]
    history: parity.History


def _amount(line: dict[str, Any]) -> Decimal | None:
    for name in ("cost_usd", "cap_basis_usd"):
        try:
            value = Decimal(str(line.get(name)))
        except Exception:
            continue
        if value.is_finite():
            return value
    return None


def measure(spend_path: Path, day: str | None = None) -> Inputs:
    """
    The inputs from a spend log. `day` is the day modelled; unset, it is the
    day after the last day in the log, so the 7 days are the log's last 7.
    """
    rows = []
    with open(spend_path, encoding="utf-8") as handle:
        for text in handle:
            try:
                line = json.loads(text)
            except ValueError:
                continue
            if (
                isinstance(line, dict)
                and line.get("event") == "model_call"
                and not line.get("dry_run")
                and line.get("run_mode") in FORECAST_RUN_MODES
                and isinstance(line.get("utc_day"), str)
            ):
                rows.append(line)
    if not rows:
        raise ValueError(f"{spend_path} has no model calls of forecast runs")
    if day is None:
        day = (date.fromisoformat(max(r["utc_day"] for r in rows)) + timedelta(days=1)).isoformat()
    first = (date.fromisoformat(day) - timedelta(days=parity.PRICE_DAYS)).isoformat()
    window = [r for r in rows if first <= r["utc_day"] < day and r.get("outcome") == "ok"]
    cost: dict[str, Decimal] = {}
    model: dict[str, str] = {}
    for purpose, kind in KINDS.items():
        part = [r for r in window if r.get("purpose") == purpose]
        amounts = [a for a in (_amount(r) for r in part) if a is not None]
        cost[kind] = sum(amounts, ZERO) / len(amounts) if amounts else ZERO
        model[kind] = Counter(str(r.get("model")) for r in part).most_common(1)[0][0] if part else "none"
    forecasts = [
        r for r in window
        if r.get("purpose") == "forecaster"
        and isinstance(r.get("prompt_tokens"), int)
        and isinstance(r.get("completion_tokens"), int)
    ]
    tokens = (
        (round(statistics.fmean(r["prompt_tokens"] for r in forecasts)),
         round(statistics.fmean(r["completion_tokens"] for r in forecasts)))
        if forecasts
        else (0, 0)
    )
    return Inputs(
        day=day,
        first_day=first,
        last_day=(date.fromisoformat(day) - timedelta(days=1)).isoformat(),
        calls_read=len(window),
        cost=cost,
        model=model,
        forecast_tokens=tokens,
        history=parity.read_history([spend_path], day),
    )


def call_cost(model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
    """One call at the model's listed price (spend.MODEL_PRICES)."""
    per_prompt, per_completion = price_for(model).per_token(prompt_tokens)
    return per_prompt * prompt_tokens + per_completion * completion_tokens


def draw_cost(inputs: Inputs, model: str, scenario: str) -> Decimal:
    """A draw's cost (c): today's forecast call's mean tokens, or its output limit."""
    from main import PARITY_DRAW_MAX_TOKENS

    prompt, completion = inputs.forecast_tokens
    if scenario == SCENARIOS[1]:
        completion = PARITY_DRAW_MAX_TOKENS
    return call_cost(model, prompt, completion)


class _Harness(ParityTestCase):
    """The tests' parity harness driven by hand: a temporary folder, fake models, a virtual clock."""

    day = "2026-12-21"

    def runTest(self) -> None:  # unittest needs a method to name
        pass

    def now(self) -> datetime:
        start = datetime.fromisoformat(self.day).replace(hour=9, tzinfo=timezone.utc)
        return start + timedelta(seconds=self.loop.time())


@dataclass
class DayResult:
    cap: str
    at_once: int
    scenario: str
    questions: int
    levels: Counter
    five_draws: int
    spent: Decimal
    skipped: int
    failed: int
    # Level: (mean calls by purpose, mean cost) of its questions.
    per_level: dict[str, tuple[Counter, Decimal]]


def run_day(
    inputs: Inputs,
    *,
    spend_path: Path,
    cap: str,
    questions: int = 60,
    at_once: int = 1,
    scenario: str = SCENARIOS[0],
    model: str = parity.DEFAULT_MODEL,
    max_usd: str | None = None,
    on: bool = True,
    high_value_max_usd: str | None = None,
) -> DayResult:
    """
    The bot on fakes for one day of `questions` binary MiniBench questions
    under a daily cap. With `on` false it is today's bot, parity off.
    """
    spend_path = Path(spend_path).resolve()
    harness = _Harness()
    harness.day = inputs.day
    harness.setUp()
    try:
        # The log's history, as the bot reads it; nothing in it is on the day modelled.
        log = Path("forecasts/spend.jsonl")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(spend_path.read_bytes())
        harness.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
        harness.fakes.costs = {kind: str(inputs.cost[kind]) for kind in KINDS.values()}
        harness.fakes.costs["draw"] = str(draw_cost(inputs, "openrouter/" + model, scenario))
        bot = harness.parity_bot(
            cap=cap, reserve="2.00", at_once=at_once, model=model, max_usd=max_usd, on=on,
            high_value_max_usd=high_value_max_usd,
        )
        reports = harness.forecast(bot, [binary(n) for n in range(1, questions + 1)])
        notes = harness.notes()
        lines = [line for line in harness.read_jsonl(log) if line.get("dry_run")]
        calls: dict[int, Counter] = {}
        cost: dict[int, Decimal] = {}
        for line in lines:
            if line.get("event") != "model_call" or line.get("question_id") not in notes:
                continue
            question = line["question_id"]
            calls.setdefault(question, Counter())[line["purpose"]] += 1
            cost[question] = cost.get(question, ZERO) + Decimal(line["cap_basis_usd"])
        per_level: dict[str, tuple[Counter, Decimal]] = {}
        for level in LEVELS:
            ids = [q for q, note in notes.items() if note["level"] == level]
            if ids:
                total: Counter = Counter()
                for q in ids:
                    total.update(calls.get(q, Counter()))
                mean_calls = Counter({purpose: n / len(ids) for purpose, n in total.items()})
                per_level[level] = (mean_calls, sum((cost.get(q, ZERO) for q in ids), ZERO) / len(ids))
        return DayResult(
            cap=cap,
            at_once=at_once,
            scenario=scenario if on else OFF,
            questions=questions,
            levels=Counter(note["level"] for note in notes.values()),
            five_draws=sum(1 for note in notes.values() if note["draws_read"] == parity.DRAWS),
            spent=bot.meter.spent_this_run,
            skipped=len(bot.meter.skips),
            failed=sum(1 for report in reports if isinstance(report, BaseException)),
            per_level=per_level,
        )
    finally:
        harness.tearDown()
        harness.doCleanups()


def _calls_text(calls: Counter) -> str:
    order = ["researcher", "summarizer", parity.FORECASTER_PURPOSE, "forecaster", parity.OLD_FORECAST_PURPOSE, "parser"]
    names = sorted(calls, key=lambda name: (order.index(name) if name in order else len(order), name))
    return ", ".join(f"{name} {calls[name]:g}" for name in names)


def table(
    inputs: Inputs,
    spend_path: Path,
    days: list[DayResult],
    *,
    questions: int,
    max_usd: Decimal,
    high_value_max_usd: Decimal = parity.DEFAULT_HIGH_VALUE_MAX_USD,
) -> str:
    """The dry run's table, as text."""
    history = inputs.history
    prompt, completion = inputs.forecast_tokens
    out = [
        f"Parity dry run on fakes: no model call, no network. Spend log {spend_path} (m): "
        f"{inputs.calls_read} ok model calls of forecast runs, {inputs.first_day} to {inputs.last_day}, "
        f"the 7 complete UTC days before {inputs.day}, the day modelled.",
        f"Reserve inputs (parity.read_history): single-call price US${money_text(history.single_call_price_usd)} "
        f"(the 7-day mean over {history.priced_questions} questions, at least US${parity.SINGLE_CALL_FLOOR_USD} (rule)); "
        f"busiest of the 14 days: {history.busiest_day} questions (m).",
        "",
        "Per call:",
    ]
    for kind, label in (("research", "research"), ("summary", "summary"), ("forecast", "today's forecast"),
                        ("parser", "parsing")):
        out.append(f"  {label:<18} {inputs.model[kind]:<34} US${inputs.cost[kind]:.4f} (m, 7-day mean)")
    from main import PARITY_DRAW_MAX_TOKENS

    for model in parity.DRAW_EFFORT:
        price = price_for(model)
        draws = [draw_cost(inputs, "openrouter/" + model, scenario) for scenario in SCENARIOS]
        out.append(
            f"  draw               {model + ' ' + parity.DRAW_EFFORT[model]:<34} US${draws[0]:.4f} (c) at today's "
            f"{prompt} in, {completion} out (e); US${draws[1]:.4f} (c) at {PARITY_DRAW_MAX_TOKENS} out. "
            f"Listed US${(price.prompt * 1000000).normalize():f} / US${(price.completion * 1000000).normalize():f} "
            "per million tokens in / out (m)."
        )
    model = parity.DEFAULT_MODEL
    # Each level from the first run of today's tokens that has it.
    found: dict[str, tuple[Counter, Decimal]] = {}
    for day in days:
        if day.scenario == SCENARIOS[0]:
            for level, values in day.per_level.items():
                found.setdefault(level, values)
    out += ["", f"Per question, by level of the plan ({model}, draws at today's tokens; mean calls, cost (c)):"]
    for level in LEVELS:
        if level in found:
            calls, cost = found[level]
            out.append(f"  {level:<13} {sum(calls.values()):5.1f} calls, US${cost:.4f}: {_calls_text(calls)}")
    out += ["", f"A {questions}-question MiniBench day, every question at one level (c):"]
    for level in LEVELS:
        if level in found:
            out.append(f"  {level:<13} US${found[level][1] * questions:.2f}")
    if parity.LEVEL_FULL in found:
        # The same calls with another parity model: only the draws' price differs.
        full = found[parity.LEVEL_FULL][1]
        ours = draw_cost(inputs, "openrouter/" + model, SCENARIOS[0])
        out += ["", f"{parity.LEVEL_FULL} with each parity model, draws at today's tokens (c):"]
        for other in parity.DRAW_EFFORT:
            cost = full + parity.DRAWS * (draw_cost(inputs, "openrouter/" + other, SCENARIOS[0]) - ours)
            out.append(f"  {other:<28} US${cost:.4f} a question, US${cost * questions:.2f} a {questions}-question day")
    out += [
        "",
        f"The day under the daily cap, with the reserve, per-question cap US${money_text(max_usd)}, "
        f"US${money_text(high_value_max_usd)} for a high-value question, which every question here is "
        f"(dry run of {questions} questions, {model}):",
        "  cap       at once  draw cost        five draws  levels (five_and_old/five/three/single)  spent (c)  skipped  failed",
    ]
    for day in days:
        levels = "/".join(str(day.levels.get(level, 0)) for level in LEVELS)
        out.append(
            f"  US${day.cap:<6} {day.at_once:^7}  {day.scenario:<15} {day.five_draws:>4} of {day.questions:<4} "
            f"{levels:<40} US${day.spent:.2f}  {day.skipped:>5}  {day.failed:>5}"
        )
    return "\n".join(out)
