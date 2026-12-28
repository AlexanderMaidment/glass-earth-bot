"""
Parity with the public bot template (GLASS_EARTH_PARITY, off by default).

The public Metaculus bot template makes five forecasts from one research
text and combines them: the median for a yes/no question, the mean for a
multiple choice one. Today's bot makes one forecast. With the switch on, a
binary or multiple choice question on the usual route gets five separate
forecasts ("draws") from the same research text, each from the parity model
(GLASS_EARTH_PARITY_MODEL) at reasoning effort high, writing at most 16,000
tokens (ruling 4 of 21 Dec 2026, below):

- Binary: the median of the draws that were read, held between 1% and 99%.
- Multiple choice: the mean of the draws' option vectors, rescaled to sum to
  1, with no option under 1% (the multiple choice guardrail's floor).
- A draw that fails or cannot be read is dropped. So is a draw whose reply
  ends at its token limit, whatever it wrote, and one whose reply has no
  answer text: reasoning text is never read as an answer (ruling 5 of 21
  Dec 2026, below). With at least 3 of the 5
  read, those are aggregated. With fewer, one more round makes only the
  draws still missing to reach 3. With fewer than 3 after that round, the
  question gets today's single call. Parity never skips a question.
- When a money limit stops the draws, the draws already read are aggregated
  (reading 3 below).
- Numeric and discrete questions keep today's path unless a second switch,
  GLASS_EARTH_PARITY_NUMERIC, is on as well (NUMERIC below). Date and
  conditional questions always keep it (takes_parity is the switch point).

The paired record: with parity on, today's single forecast is made as well,
never posted, and sealed in the ledger line of the posted forecast together
with every draw, the plan, the costs and the times (the "parity" field).

Money. Every call of a draw is booked in the spend log under
parity_forecaster and every call of the unposted single forecast under
parity_old_shadow, and the daily cap counts them like any other call. Two
more limits apply, both on worst cases:

- GLASS_EARTH_PARITY_MAX_USD (default 0.80) caps what one question may book
  in all. A draw starts only if the question's bookings so far, the worst
  cases of its draws still running and this draw's worst case fit under it.
  When it stops further draws, the draws already made are aggregated. A
  draw at its worst case (opus-5.5 writing its 16,000-token limit, with its
  parsing) is counted at about US$0.39 (c), so under the default cap the
  draws run one at a time, and draws that write that much stop at two
  (scripts/parity_dry_run.py).
  A draw's model call has one try, also with GLASS_EARTH_CONNECTION_RETRY
  on. Not yet held: the unposted single forecast and every parsing call
  keep today's models with their own second try (and the connection retry
  when it is on), and the gate's worst cases do not count those extra
  tries, so a call that fails can take the question past the cap by its
  worst case for each extra try.
- GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD (default 1.60) is that cap for a
  question the bot calls high value (routing.is_high_value; answer 6 of 21
  Dec 2026, evening, below), whatever model its calls use. Under it a
  question whose draws cost what 20 Dec's measured mean did (US$0.1482 a
  draw (m)) makes the pair and runs draws 4 and 5; if each draw booked its
  whole worst case above, it would hold three draws, and the pair only
  while its single forecast is Opus's: the high-value model's does not fit
  then (c). Where the room cannot hold a level under it, the low-value cap
  is tried for that level (choose_plan). Every other limit holds for it as
  for any question.
- The reserve. Before a question, today's single-call price (the mean cost
  of a question over the 7 UTC days before today, at least US$0.15) is held
  back for every question still to come today: those waiting in this batch
  (with those taken up and waiting for room, which hold no money yet: ruling
  35), plus the busiest of the 14 UTC days before today minus the questions done
  today. Those two counts take in every run and every tournament in the
  spend log (ruling 11, read_history). Extra draws are paid only from what
  is left above that reserve.
  A low-value question also leaves the high-value reserve alone
  (GLASS_EARTH_HIGH_VALUE_RESERVE_USD): both are held back, their sum
  (ruling 14, room_after_reserves).
  When it runs short the plan drops the unposted single forecast first, then
  makes 3 draws, then today's single call (choose_plan). The plan is made
  when the question starts, from money and counts only: arrival order
  decides, never the question's content.

TWO SETTINGS OF 28 DEC 2026, each read only while GLASS_EARTH_PARITY is on.
Unset, both leave everything in this file as it is written here.

- GLASS_EARTH_PARITY_DRAWS (5 or 3, unset: 5): how many draws a question's
  plan asks for. With 3 there is no spare draw: one that fails sends the
  question to the one more round, as in the three-draw plan above.
- GLASS_EARTH_PARITY_OLD_FORECAST (true or false, unset: true): false makes no
  unposted single forecast beside the draws, so no question has a pair and no
  room is held for one. Today's single call is still made, and posted, when
  the draws do not stand: no question is skipped.

NUMERIC (GLASS_EARTH_PARITY_NUMERIC, off by default; it acts only while
GLASS_EARTH_PARITY is on). A numeric or discrete question whose range P2 can
use (p2_numeric.bounds_for) gets the same five draws, on P2's path
(p2_numeric.ask_member: its prompt, its reading, its one re-ask) from the
parity model at the draws' settings. Their CDFs before the floors are
averaged point by point, then P2's floors are put on once and its check is
run (p2_numeric.pooled). GLASS_EARTH_P2_NUMERIC need not be on: with it unset
nothing of P2's own path runs. Everything above holds, with these
differences:

- At least 3 of the 5 draws must read, whatever stopped the others, a money
  limit included (DrawRun.needs_three). With fewer, today's path is posted.
- A draw reads its own answer, so its worst case has no parsing. Its re-ask
  is not in that worst case: it is made only when its own worst case fits
  the question's cap, the plan's extra (Gate.start_reask) and the failed
  draws' quarter (DrawRoom.widen) at that moment, beside every call then
  running, and its own messages cost no more at worst than was counted. Put in the draw's worst case from the start, the two together
  would pass the US$0.80 cap (c), and no draw could ever start.
- When the draws cannot be pooled, or an error parity did not plan for comes
  after the unposted single forecast was made, that forecast is the one
  posted: a question never gets two different ones.
- With GLASS_EARTH_P2_NUMERIC on as well, that posted single forecast is still
  the one of today's six percentiles, though today's path would ask P2 first.

Readings of cases the rule leaves open, each the one that spends less and
never skips a question (tests/test_parity.py names a test for each):

1. "One retry" is one more round of only the missing draws, not a retry of
   every failed draw.
2. The per-question cap counts everything booked for the question, its
   research and summary included, and is checked on worst cases.
3. When a money limit stops the draws (the per-question cap, the plan's
   extra, the daily cap, or the quarter of the cap for failed draws), the
   draws already read are aggregated, even 1 or 2, and no other draw is
   made: the rule's words for the cap are that it "aggregates the draws
   already made", and this spends less than a single call on top. With no
   draw read the question gets today's single call. The 3 of 5 rule and its
   retry round are for draws that were made and could not be read.
   (Since ruling 6 of 21 Dec 2026, below, the unposted single forecast is
   still made beside those draws when the question's own limits have room
   for it.)
4. A draw's parsing calls are booked under parity_forecaster too.
5. The reserve counts the questions waiting in this batch and, on top, the
   busiest day's count minus those done today (the literal sum).
6. The 7 and 14 days are complete UTC days before today.
7. With more than 50 options a 1% floor would take over half of the
   probability, so the multiple choice guardrail's floor for such a
   question (half the probability shared equally) stands.
8. The question's cheaper path (degrade before skip) keeps today's path.
9. With no spend history the price is the floor and the busiest day is 0.
10. The fall-back single call is today's call and is always made, also when
    the question's bookings are at the per-question cap: never skipping a
    question comes first. The question's hold on the daily cap covers it.
11. A draw is read by today's parsing, unchanged, so a multiple choice
    draw's options are floored at 1% as each is read, before the mean, and
    the mean is floored again.
12. A plan that cannot be made (the spend log cannot be read, say) leaves
    the question on today's path, with no draws and no paired record, and
    the run goes on (main.py, _forecast_one).

Alex's rulings of 20 Dec 2026, by the numbers of the lead's report (each
has tests named for it in tests/test_parity_rulings.py):

11. The allowance (the busiest day minus those done today) counts every
    run and every tournament in the spend log (read_history).
14. A low-value question holds back both reserves, their sum
    (room_after_reserves).
15. Checked: text length and prize value reach a plan only as money, the
    worst cases and the high-value reserve. For each question that gets
    fewer than five draws the run logs its IDs and why (draws_line,
    why_fewer_draws), in the public console of a live run too.
17. Parity on beside an ensemble above one no longer stops the run: parity
    is off for it, every question takes today's path, and a setting_ignored
    alert says why (fit_to_ensemble): a warning, at most once a UTC day
    (alerts.ONCE_A_DAY, ruling 9 of 21 Dec 2026).
33. The draws are kept apart (spend.RESTED_APART): a failed draw never
    pauses today's single call to the same model, however much failed
    draws have booked, nor a failed single call the draws. (The draws' own
    rest of this ruling gave way to ruling 8 of 21 Dec 2026, below.)
35. A question taken up and waiting for room holds no money yet, so the
    reserve counts it with those waiting (main.py, _forecast_one).
36. Any error parity did not plan for, after the plan is made, leaves the
    question to today's single call with no paired record: every question
    gets a forecast (main.py, _parity_predictions).

Alex's rulings of 21 Dec 2026, by their numbers in his answers of that day
(research/bot/MONDAY_RULINGS_2026-12-21.md in the desk; each has tests named
for it in tests/test_parity_rulings_dec21.py):

4. The draws ask for reasoning effort high and may write 16,000 tokens
   (DRAW_EFFORT, main.PARITY_DRAW_MAX_TOKENS). Only the draws change:
   today's single call keeps its 10,000 tokens and asks for no reasoning
   effort. Every worst case of a draw follows from the 16,000.
5. A draw whose reply ends at the limit (its finish reason is "length", or
   its output tokens reached the limit) is dropped: no value from it is
   used anywhere, and it is never sent to the parsing. A reply with no
   answer text is a failed draw too: forecasting-tools would answer from
   its reasoning text, and for the draws that is blocked
   (metered_llm.MeteredLlm, whole_answers_only). The call's money stays
   booked. A dropped draw counts as a failed draw for the 3 of 5 rule, and
   the run's line names it by its error type only (CutOffAtLimit,
   NoAnswerText). Since answer 4 of that evening, below, the unposted
   single forecast is held to this rule too, and since 24 Dec 2026 so is
   today's single call when it is the posted forecast: such a reply is a
   failed try there, and the next one is made (metered_llm.py).
6. The per-question cap stays 0.80, and room is always made in it for the
   unposted single forecast before draws 4 and 5: before either starts,
   the gate holds back that forecast's worst case as well, until it has
   been made (Gate.held_for_old). Draws 1 to 3, and the retry round's
   draws, are checked as before. When only that room is in the way of draw
   4 or 5: with three draws read the forecast is made right then, booked at
   what it cost, and the draws go on if the cap still has room (run_draws);
   otherwise the draws stop and the forecast is made from the room kept.
   Why it was never made at 20 Dec's costs (finding 6 of
   research/bot/PARITY_MEASURE_2026-12-20.md in the desk): it was dropped
   outright whenever a limit stopped the draws, and when all five draws
   ran it was checked only after them, against a cap they had used up.
   Now a limit of the question's own (its cap, its plan) stops draws only,
   and the forecast is tried under the gate; only the day's cap leaves it
   out (LIMITS_THAT_DROP_OLD).
8. The daily cap stays one hard total for everything. Inside it, failed
   draws may book at most a quarter of the cap (spend.FAILED_DRAW_SHARE):
   a draw starts only if what failed draws have booked today, the worst
   cases of the draws now running and its own worst case fit in that
   quarter (DrawRoom, run_draws). A draw that fits only once others have
   ended waits for one of them. Once a draw would not fit even with none
   running, parity stops for the rest of the UTC day: the question at hand
   goes on with the draws it has (none read: today's single call), and
   every later question that day gets today's single call, posted as today
   (stopped_plan; main.py, _parity_plan_for). The run's line says so for
   each. A failed draw is one that gave no forecast: an error, a timeout,
   a reply dropped under ruling 5, an answer that could not be read. All
   it booked counts, its parsing included. This takes the place of the
   draws' own rest (ruling 33): a draw's model is never rested, and a
   failed draw still never pauses today's single call.
9. The alert of ruling 17 is a warning raised at most once a UTC day
   (alerts.ONCE_A_DAY).
10. The per-question lines stay in a live run's public console (draws_line,
    run_log.note), and they never show a probability or a draw's value:
    IDs, money, counts, limit names and exception types only. The same
    holds for every line the parity path logs. A draw's text ends in its
    value, so for a draw, and for the unposted single forecast, the two
    lines today's forecast code logs (the text, then the value) say only
    that one was read (main.py, _ParityLogFilter). The
    template's report of a posted forecast is today's and still lists the
    forecasts it was made from, in the run's log file and never in a live
    run's console.

Alex's answers of the evening of 21 Dec 2026, by their numbers in his list
of 10 (the same file in the desk, under "Monday 21 Dec, evening"):

3. (rule) "As built: post from the 1 or 2 read draws, with the single
   forecast made in the room kept for it." (reading 3 and ruling 6 above)
4. (rule) "Yes: drop a cut-off reply for the unposted single forecast too.
   That question then has no pair." Its reply is held to ruling 5: one that
   ended at its token limit, or that holds no answer text, is dropped. No
   value from it is used, it never reaches the parsing, its money stays
   booked, it is not tried again, and the sealed note's "old" holds no
   forecast, only why, by the error's type (DROPPED_OLD), as when a limit
   left it out. The run's line says so by that type (why_no_pair). The
   posted forecast is not touched (main.py, _parity_old_forecast;
   metered_llm.py, whole_answers_from).
5. (rule) "As built: parity stays stopped until the next UTC day." (ruling 8
   above; raising the daily cap the same day does not start it again)
6. (rule) "A higher cap for high-value questions only: 1.60 USD, so the pair
   is made and draws 4 and 5 can run. The daily cap and its reserve still
   apply." A question the bot calls high value (routing.is_high_value of
   routing.prize_value_usd, the test that also lets it leave the high-value
   reserve alone) has GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD (unset: 1.60) as
   its per-question cap in place of GLASS_EARTH_PARITY_MAX_USD, whatever
   model its calls use (ParitySettings.question_cap; main.py,
   _parity_plan_for). That cap is the plan's, so the gate, the room kept for
   the unposted single forecast and the sealed note use it. Nothing else
   moves: the daily cap is one hard total, the reserve for questions still
   to come is held back as before, and failed draws keep their quarter of
   the daily cap. Each cap is used as set. While MiniBench counts at full
   value (GLASS_EARTH_MINIBENCH_FULL_VALUE), its questions are high value by
   this test. A level the room cannot hold under the higher cap is tried
   under the low-value cap, when that is the smaller, before a lower level,
   so the higher cap never leaves a question fewer draws, or no pair, than
   the low-value cap would (choose_plan, low_value_cap; the PAR4 checker's
   finding 1, 21 Dec 2026).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence

from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    PredictedOptionList,
)

import p2_numeric
from guardrails import P2NumericDistribution, binary_bounds, guard_option_list, multiple_choice_floor
from metered_llm import DROPPED_REPLIES
from spend import (
    FORECAST_RUN_MODES,
    SHADOW_RUN_MODE,
    ZERO,
    amount_setting,
    current_draw,
    money_display,
    money_text,
)

logger = logging.getLogger(__name__)

PARITY_ENV = "GLASS_EARTH_PARITY"
MODEL_ENV = "GLASS_EARTH_PARITY_MODEL"
MAX_USD_ENV = "GLASS_EARTH_PARITY_MAX_USD"
HIGH_VALUE_MAX_USD_ENV = "GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD"
NUMERIC_ENV = "GLASS_EARTH_PARITY_NUMERIC"
DRAWS_ENV = "GLASS_EARTH_PARITY_DRAWS"
OLD_FORECAST_ENV = "GLASS_EARTH_PARITY_OLD_FORECAST"

# The draws a question gets, unless GLASS_EARTH_PARITY_DRAWS says 3.
DRAWS = 5
MIN_DRAWS = 3
# How the spend log names the calls parity adds.
FORECASTER_PURPOSE = "parity_forecaster"
# P2's calls (main.py), read only to count the questions a day held (read_history).
P2_FORECASTER_PURPOSE = "p2_forecaster"
OLD_FORECAST_PURPOSE = "parity_old_shadow"
# (rule) The median of a binary question's draws is held between these.
BINARY_LOW = 0.01
BINARY_HIGH = 0.99
# (rule) The per-question cap, unless set.
DEFAULT_MAX_USD = Decimal("0.80")
# (rule) The per-question cap of a high-value question, unless set. Alex's
# answer 6 of 21 Dec 2026, evening: "A higher cap for high-value questions
# only: 1.60 USD, so the pair is made and draws 4 and 5 can run. The daily
# cap and its reserve still apply." High value is the bot's own test
# (routing.is_high_value of routing.prize_value_usd), whatever model the
# question's calls use. Each cap is used as set: neither is held to the
# other, so a low-value cap set above this one leaves high-value questions
# the lower cap.
DEFAULT_HIGH_VALUE_MAX_USD = Decimal("1.60")
# (rule) The reserve: the single-call price is at least this, from the mean
# of this many complete UTC days, for the busiest of this many.
SINGLE_CALL_FLOOR_USD = Decimal("0.15")
PRICE_DAYS = 7
BUSIEST_DAYS = 14

# The models the setting may name, each with the reasoning effort its draws
# ask for. (rule) Alex's ruling 4 of 21 Dec 2026: "Lower the draws' effort to
# high (what the template's evidence used) and set max_tokens to 16,000."
# The token limit is main.PARITY_DRAW_MAX_TOKENS. The models are as
# OpenRouter's public model list gives them (GET
# https://openrouter.ai/api/v1/models, no key), read 2026-12-19T21:44:49Z
# (m). All three list reasoning efforts max, xhigh, high, medium, low. Their
# prices are in spend.MODEL_PRICES. gpt-6.3-astra is the strongest OpenAI
# model on that list with high reasoning (its flagship, created 2026-12-11).
# Before the ruling each model was asked for max: on 20 Dec 2026 every one
# of 5 paid draws on one question then ended at the 10,000-token limit the
# draws had (m, research/bot/PARITY_MEASURE_2026-12-20.md in the desk).
DRAW_EFFORT: dict[str, str] = {
    "anthropic/claude-opus-5.5": "high",
    # Read from the same list on 2026-12-21T20:47Z (m): the same efforts, and
    # a default of medium where opus-5.5's is high, so high is always sent.
    "anthropic/claude-opus-5.6": "high",
    "anthropic/claude-fable-5.2": "high",
    "openai/gpt-6.3-astra": "high",
}
DEFAULT_MODEL = "anthropic/claude-opus-5.5"

LEVEL_FULL = "five_and_old"
LEVEL_THREE_AND_OLD = "three_and_old"  # only with GLASS_EARTH_PARITY_DRAWS at 3
LEVEL_FIVE = "five"
LEVEL_THREE = "three"
LEVEL_SINGLE = "single"
# What the posted forecast is, in the sealed note.
SOURCE_DRAWS = "draws"
SOURCE_SINGLE = "single call"
# The sealed note's version. 2 since Alex's rulings of 21 Dec 2026: a draw
# that ended at its limit is "failed" (ruling 5), the plan names the single
# forecast's worst case, and the note says what was kept for that forecast
# and whether it was made before draw 4 or 5 (ruling 6).
NOTE_VERSION = 2

# The limit's name when the quarter of the cap for failed draws stops a
# question's draws (ruling 8 of 21 Dec 2026; spend.FAILED_DRAW_SHARE).
LIMIT_FAILED_DRAWS = "failed-draw quarter"
# The longest a draw waits for another draw to end when only running draws
# stand between it and the failed draws' quarter. A draw's own call times
# out after 300 s, so no wait should come near this: past it the question
# goes on with the draws it has.
DRAW_WAIT_SECONDS = 1800.0

# Limits of the day's money that stop the draws and leave the unposted single
# forecast out as well. The question's own limits (its cap, its plan) and the
# failed draws' quarter stop draws only: that forecast is still tried.
LIMITS_THAT_DROP_OLD = frozenset({"daily cap", "model rest"})

# A draw's yes/no answer is held between these as it is read (start_draw),
# the template's bounds, not today's 2% and 98%.
DRAW_BOUNDS = (BINARY_LOW, BINARY_HIGH)


class ParitySettingError(ValueError):
    """A parity setting the bot cannot use, so the run stops before anything is fetched or spent."""


class DrawNotUsed(RuntimeError):
    """A numeric draw whose answer, re-ask included, could not be used. Its message holds no number."""


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class ParitySettings:
    on: bool = False
    # The model as litellm names it, and the reasoning effort of its draws.
    model: str = "openrouter/" + DEFAULT_MODEL
    effort: str = DRAW_EFFORT[DEFAULT_MODEL]
    max_usd: Decimal = DEFAULT_MAX_USD
    high_value_max_usd: Decimal = DEFAULT_HIGH_VALUE_MAX_USD
    # GLASS_EARTH_PARITY_NUMERIC as set. It acts only while `on` (takes_numeric).
    numeric: bool = False
    # GLASS_EARTH_PARITY_DRAWS: DRAWS or MIN_DRAWS.
    draws: int = DRAWS
    # GLASS_EARTH_PARITY_OLD_FORECAST: whether today's single forecast is made unposted beside the draws.
    old_forecast: bool = True

    @property
    def takes_numeric(self) -> bool:
        return self.on and self.numeric

    @property
    def model_label(self) -> str:
        return self.model.removeprefix("openrouter/")

    def question_cap(self, high_value: bool) -> Decimal:
        """The per-question cap of a question: the high-value one's when it is high value (answer 6)."""
        return self.high_value_max_usd if high_value else self.max_usd

    def describe(self) -> str:
        """One line for the run log. It holds settings only."""
        old = (
            ", plus today's single forecast, unposted."
            if self.old_forecast
            else f". Today's single forecast is not made beside them ({OLD_FORECAST_ENV})."
        )
        return (
            f"Parity: on ({PARITY_ENV}). A binary or multiple choice question gets {self.draws} forecasts from "
            f"{self.model_label} at reasoning effort {self.effort} ({MODEL_ENV}), at most "
            f"US${money_text(self.max_usd)} a question ({MAX_USD_ENV}) and US${money_text(self.high_value_max_usd)} "
            f"a high-value one ({HIGH_VALUE_MAX_USD_ENV}){old}"
        )

    def describe_numeric(self) -> str | None:
        """The run log's line for GLASS_EARTH_PARITY_NUMERIC, or None while it is off or unset."""
        if not self.numeric:
            return None
        if not self.on:
            return f"Parity numeric: {NUMERIC_ENV} is on, but parity is off ({PARITY_ENV}), so it does nothing."
        return (
            f"Parity numeric: on ({NUMERIC_ENV}). A numeric or discrete question gets {self.draws} forecasts on P2's path "
            f"under the same limits; at least {MIN_DRAWS} must be read, else it keeps today's path."
        )


def _unset(raw: str | None) -> bool:
    # GitHub passes an unset repository variable as an empty string.
    return raw is None or raw.strip() == ""


def _switch_from_env(environ: Mapping[str, str] | None, name: str) -> bool:
    """A switch: true or false, any case; off when unset."""
    raw = (os.environ if environ is None else environ).get(name)
    if _unset(raw):
        return False
    assert raw is not None
    text = raw.strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise ParitySettingError(f"{name} must be true or false, but it is {raw!r}. Leave it unset for off.")


def parity_on_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """GLASS_EARTH_PARITY: true or false, any case; off when unset."""
    return _switch_from_env(environ, PARITY_ENV)


def parity_numeric_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """GLASS_EARTH_PARITY_NUMERIC: true or false, any case; off when unset."""
    return _switch_from_env(environ, NUMERIC_ENV)


def parity_model_from_env(environ: Mapping[str, str] | None = None) -> str:
    """GLASS_EARTH_PARITY_MODEL: one of DRAW_EFFORT's models, with or without "openrouter/"; unset is the default."""
    raw = (os.environ if environ is None else environ).get(MODEL_ENV)
    if _unset(raw):
        return DEFAULT_MODEL
    assert raw is not None
    name = raw.strip().removeprefix("openrouter/")
    if name not in DRAW_EFFORT:
        raise ParitySettingError(
            f"{MODEL_ENV} must be one of {', '.join(sorted(DRAW_EFFORT))}, but it is {raw!r}. "
            f"Leave it unset for {DEFAULT_MODEL}."
        )
    return name


def parity_draws_from_env(environ: Mapping[str, str] | None = None) -> int:
    """GLASS_EARTH_PARITY_DRAWS: 5 or 3; unset is 5."""
    raw = (os.environ if environ is None else environ).get(DRAWS_ENV)
    if _unset(raw):
        return DRAWS
    assert raw is not None
    for draws in (DRAWS, MIN_DRAWS):
        if raw.strip() == str(draws):
            return draws
    raise ParitySettingError(f"{DRAWS_ENV} must be {DRAWS} or {MIN_DRAWS}, but it is {raw!r}. Leave it unset for {DRAWS}.")


def parity_old_forecast_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """GLASS_EARTH_PARITY_OLD_FORECAST: true or false, any case; true when unset."""
    raw = (os.environ if environ is None else environ).get(OLD_FORECAST_ENV)
    if _unset(raw):
        return True
    assert raw is not None
    text = raw.strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise ParitySettingError(f"{OLD_FORECAST_ENV} must be true or false, but it is {raw!r}. Leave it unset for true.")


def _cap_from_env(environ: Mapping[str, str] | None, name: str, default: Decimal) -> Decimal:
    """A per-question cap setting: an amount above zero; unset is the default."""
    raw = (os.environ if environ is None else environ).get(name)
    if _unset(raw):
        return default
    assert raw is not None
    try:
        amount = amount_setting(raw, name)
    except ValueError as error:
        raise ParitySettingError(str(error)) from error
    if amount <= ZERO:
        raise ParitySettingError(f"{name} must be above zero, but it is {raw!r}.")
    return amount


def parity_max_usd_from_env(environ: Mapping[str, str] | None = None) -> Decimal:
    """GLASS_EARTH_PARITY_MAX_USD: an amount above zero; unset is US$0.80."""
    return _cap_from_env(environ, MAX_USD_ENV, DEFAULT_MAX_USD)


def parity_high_value_max_usd_from_env(environ: Mapping[str, str] | None = None) -> Decimal:
    """GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD: an amount above zero; unset is US$1.60 (answer 6)."""
    return _cap_from_env(environ, HIGH_VALUE_MAX_USD_ENV, DEFAULT_HIGH_VALUE_MAX_USD)


def settings_from_env(environ: Mapping[str, str] | None = None) -> ParitySettings:
    """
    The parity settings. With the switch off the others are not read, so a
    value left in them cannot stop a run that does not use them. The numeric
    switch is read either way: the run says it when it does nothing.
    """
    numeric = parity_numeric_from_env(environ)
    if not parity_on_from_env(environ):
        return ParitySettings(numeric=numeric)
    model = parity_model_from_env(environ)
    return ParitySettings(
        on=True,
        model="openrouter/" + model,
        effort=DRAW_EFFORT[model],
        max_usd=parity_max_usd_from_env(environ),
        high_value_max_usd=parity_high_value_max_usd_from_env(environ),
        numeric=numeric,
        draws=parity_draws_from_env(environ),
        old_forecast=parity_old_forecast_from_env(environ),
    )


def fit_to_ensemble(
    settings: ParitySettings, ensemble_size: int, ensemble_env: str
) -> tuple[ParitySettings, str | None]:
    """
    Parity is five draws beside today's single forecast, so it needs an
    ensemble of one. With parity on and another ensemble size, parity is
    off for the run and every question takes today's path; the second value
    says so, for the run's alert (setting_ignored). (rule) Alex's ruling 17
    of 20 Dec 2026: fall back to today's path and raise an alert. (rule) His
    ruling 9 of 21 Dec 2026 on that alert: "Once a day, as a warning."
    (alerts.ONCE_A_DAY; every run still says the line on its console).
    Otherwise the settings come back as given, with None.
    """
    if not settings.on or ensemble_size == 1:
        return settings, None
    return replace(settings, on=False), (
        f"{PARITY_ENV} is on, but {ensemble_env} is {ensemble_size}, not 1: parity is off in this run, "
        "and every question takes today's path"
    )


def reasoning_request(effort: str) -> dict[str, Any]:
    """
    The request fields that ask OpenRouter for this reasoning effort. They go
    in extra_body, which litellm sends as it is, so the effort asked for is
    the effort sent (litellm 1.105.1 rewrites its own reasoning_effort for
    OpenRouter: "max" becomes "xhigh").
    """
    return {"extra_body": {"reasoning": {"effort": effort}}}


def takes_parity(question: MetaculusQuestion, numeric: bool = False) -> bool:
    """
    The switch point: the questions parity forecasts. With `numeric`
    (ParitySettings.takes_numeric), a numeric or discrete question whose range
    P2 can use is one, unless it is part of a conditional question. Every
    other question keeps the path it takes with parity off (for numeric and
    discrete questions, P2's while GLASS_EARTH_P2_NUMERIC is on).
    """
    if isinstance(question, (BinaryQuestion, MultipleChoiceQuestion)):
        return True
    if not numeric or getattr(question, "conditional_type", None) is not None:
        return False
    # None for a date question too, and for a range P2 has no bounds for.
    bounds, _ = p2_numeric.bounds_for(question)
    return bounds is not None


# ------------------------------------------------------------------ aggregation


def start_draw() -> None:
    """
    Called first in a draw's own task. From then on, in that task only, the
    guardrail on a yes/no answer as it is read (guardrails.guard_binary)
    holds it between 1% and 99%. Every other forecast keeps today's bounds.
    """
    binary_bounds.set(DRAW_BOUNDS)


def median_clipped(probabilities: Sequence[float]) -> float:
    """
    The median of the draws, held between 1% and 99%, to four decimal places
    (the comment shows a percent to two, so it states what is submitted).
    """
    if not probabilities:
        raise ValueError("The median needs at least one draw")
    median = statistics.median(float(p) for p in probabilities)
    return round(min(BINARY_HIGH, max(BINARY_LOW, median)), 4)


def mean_of_option_lists(predictions: Sequence[PredictedOptionList]) -> PredictedOptionList:
    """
    Each option's mean across the draws, rescaled to sum to 1 with no option
    under the multiple choice floor (guardrails.guard_option_list: 1%, or
    with more than 50 options the share that guardrail gives; reading 7).
    """
    if not predictions:
        raise ValueError("The mean needs at least one draw")
    names = [option.option_name for option in predictions[0].predicted_options]
    means = []
    for prediction in predictions:
        if [option.option_name for option in prediction.predicted_options] != names:
            raise ValueError("All draws must give the same options in the same order")
    for index in range(len(names)):
        means.append(statistics.fmean(p.predicted_options[index].probability for p in predictions))
    return guard_option_list(names, means)


def aggregate(question: MetaculusQuestion, predictions: Sequence[Any]) -> Any:
    """The posted forecast from the draws that were read."""
    if isinstance(question, BinaryQuestion):
        return median_clipped(predictions)
    if isinstance(question, MultipleChoiceQuestion):
        return mean_of_option_lists(predictions)
    raise ValueError(f"Parity does not aggregate a {type(question).__name__}")


def forecast_values(prediction: Any) -> Any:
    """
    A forecast for the sealed note, with no question text: a yes/no
    probability, the option probabilities as a list in the question's option
    order, or a numeric forecast's CDF at each point of the question's grid.
    """
    if isinstance(prediction, PredictedOptionList):
        return {"probabilities": [option.probability for option in prediction.predicted_options]}
    if isinstance(prediction, (int, float)) and not isinstance(prediction, bool):
        return {"probability_yes": float(prediction)}
    if isinstance(prediction, NumericDistribution):
        return {"cdf": [float(point.percentile) for point in prediction.get_cdf()]}
    return None


def draw_values(prediction: Any) -> Any:
    """forecast_values of one draw: a numeric draw's heights before P2's floors, which are what is pooled."""
    if isinstance(prediction, P2NumericDistribution):
        return {"heights": prediction.member_heights}
    return forecast_values(prediction)


def draws_source(settings: ParitySettings, read: int, made: int) -> str:
    """Where the posted forecast came from, for combination_rule and main.py's numeric rule text."""
    return (
        f"{read} of {made} forecasts from {settings.model_label} at reasoning effort {settings.effort} "
        f"on the same research ({PARITY_ENV})"
    )


def combination_rule(question: MetaculusQuestion, settings: ParitySettings, read: int, made: int) -> str:
    """How the posted forecast was made, for the comment and the ledger."""
    source = draws_source(settings, read, made)
    if isinstance(question, MultipleChoiceQuestion):
        floor = multiple_choice_floor(len(question.options))
        return (
            f"the mean of each option's probability across {source}, rescaled to sum to 100%, "
            f"with every option at least {round(floor * 100, 2):g}%."
        )
    return f"the median of {source}, held between {BINARY_LOW:.0%} and {BINARY_HIGH:.0%}."


def draw_label(model_label: str, number: int) -> str:
    return f"{model_label} (parity draw {number})"


# ------------------------------------------------------------------ the reserve

# A question counts as done on a day when the spend log has one of these
# calls for it (P2's own forecasts count too: the question was forecast), and
# its single-call cost is everything booked for it but its draws (their calls
# are the extra that parity adds).
_SINGLE_FORECAST_PURPOSES = frozenset({"forecaster", "forecaster_fallback", OLD_FORECAST_PURPOSE})
_QUESTION_PURPOSES = _SINGLE_FORECAST_PURPOSES | {FORECASTER_PURPOSE, P2_FORECASTER_PURPOSE}


@dataclass(frozen=True)
class History:
    """What the spend log says about the days before `day`, and about `day` so far."""

    day: str
    single_call_price_usd: Decimal = SINGLE_CALL_FLOOR_USD
    # The questions the mean was taken over (0: no history, so the floor).
    priced_questions: int = 0
    busiest_day: int = 0
    done_today: frozenset[int] = frozenset()


def _amount(line: Mapping[str, Any]) -> Decimal:
    for name in ("cap_basis_usd", "cost_usd"):
        try:
            amount = Decimal(str(line.get(name)))
        except (InvalidOperation, ValueError):
            continue
        if amount.is_finite():
            return amount
    return ZERO


def read_history(paths: Iterable[Path], day: str) -> History:
    """
    The single-call price and the allowance from the spend log. The price
    is the mean cost of a question in the forecast runs over the PRICE_DAYS
    complete UTC days before `day`, at least the floor. The allowance's two
    counts, the most questions forecast on one of the BUSIEST_DAYS days
    before it and those done on it, take in every run and every tournament
    in the log (ruling 11): the tournament runs, the Metaculus Cup and the
    test area alike. Dry runs and the shadow post nothing and stay out. A
    line that cannot be read is left out: this only sizes a reserve. Bytes
    that are not UTF-8 spoil their own line only, as the meter reads them.
    """
    today = date.fromisoformat(day)
    first_priced = (today - timedelta(days=PRICE_DAYS)).isoformat()
    first_counted = (today - timedelta(days=BUSIEST_DAYS)).isoformat()
    cost: dict[tuple[str, int], Decimal] = {}
    forecast: set[tuple[str, int]] = set()
    single: set[tuple[str, int]] = set()
    seen: set[Path] = set()
    for path in paths:
        path = Path(path)
        if path in seen or not path.exists():
            continue
        seen.add(path)
        with path.open(encoding="utf-8", errors="replace") as lines:
            for text in lines:
                try:
                    line = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(line, dict) or line.get("event") != "model_call" or line.get("dry_run"):
                    continue
                line_day, question_id = line.get("utc_day"), line.get("question_id")
                run_mode = line.get("run_mode")
                if run_mode == SHADOW_RUN_MODE or not isinstance(line_day, str):
                    continue
                if isinstance(question_id, bool) or not isinstance(question_id, int):
                    continue
                if not first_counted <= line_day <= day:
                    continue
                key, purpose = (line_day, question_id), line.get("purpose")
                if purpose in _QUESTION_PURPOSES:
                    forecast.add(key)
                if run_mode not in FORECAST_RUN_MODES:
                    continue
                if purpose in _SINGLE_FORECAST_PURPOSES:
                    single.add(key)
                if purpose != FORECASTER_PURPOSE:
                    cost[key] = cost.get(key, ZERO) + _amount(line)
    per_day: dict[str, int] = {}
    for line_day, _ in forecast:
        per_day[line_day] = per_day.get(line_day, 0) + 1
    priced = [cost[key] for key in single if first_priced <= key[0] < day and key in cost]
    price = SINGLE_CALL_FLOOR_USD
    if priced:
        price = max(SINGLE_CALL_FLOOR_USD, sum(priced, ZERO) / len(priced))
    return History(
        day=day,
        single_call_price_usd=price,
        priced_questions=len(priced),
        busiest_day=max((count for line_day, count in per_day.items() if line_day < day), default=0),
        done_today=frozenset(question_id for line_day, question_id in forecast if line_day == day),
    )


def questions_to_come(open_now: int, busiest_day: int, done_today: int) -> int:
    """(rule) Those open now plus the 14-day busiest day minus those done today (reading 5)."""
    return max(0, open_now) + max(0, busiest_day - done_today)


def room_after_reserves(
    *, cap: Decimal, committed: Decimal, worst_case: Decimal, reserve: Decimal, kept: Decimal
) -> Decimal:
    """
    What a question's extra draws may use: the daily cap less everything
    committed, this question on today's path at its worst case, the reserve
    for the questions still to come today, and what is kept for high-value
    questions (zero for a high-value question). (rule) Both reserves are
    held back, their sum, not the larger (ruling 14 of 20 Dec 2026).
    """
    return cap - committed - worst_case - reserve - kept


# ------------------------------------------------------------------ the plan


@dataclass(frozen=True)
class Plan:
    """What one question gets, decided when it starts from money and counts only."""

    level: str
    draws: int
    old_forecast: bool
    # What the plan may add to the question's bookings, at worst. The
    # question holds this much more of the daily cap while it runs.
    extra_usd: Decimal
    why: str
    draw_worst_usd: Decimal = ZERO
    old_worst_usd: Decimal = ZERO
    max_usd: Decimal = DEFAULT_MAX_USD
    room_usd: Decimal | None = None
    reserve_usd: Decimal | None = None
    to_come: int | None = None
    single_call_price_usd: Decimal | None = None
    # What was kept for high-value questions besides the reserve (ruling 14).
    kept_usd: Decimal | None = None
    # A numeric draw's re-ask at its worst case, apart from the draw's own (NUMERIC,
    # at the top of this file). None for a yes/no or multiple choice question.
    reask_worst_usd: Decimal | None = None

    def as_note(self) -> dict[str, Any]:
        def text(amount: Decimal | None) -> str | None:
            return money_text(amount) if amount is not None else None

        reask = {} if self.reask_worst_usd is None else {"reask_worst_case_usd": text(self.reask_worst_usd)}
        return {
            **reask,
            "draws": self.draws,
            "old_forecast": self.old_forecast,
            "extra_usd": text(self.extra_usd),
            "question_cap_usd": text(self.max_usd),
            "draw_worst_case_usd": text(self.draw_worst_usd),
            "old_worst_case_usd": text(self.old_worst_usd),
            "room_usd": text(self.room_usd),
            "reserve_usd": text(self.reserve_usd),
            "high_value_reserve_usd": text(self.kept_usd),
            "questions_to_come": self.to_come,
            "single_call_price_usd": text(self.single_call_price_usd),
        }


def single_plan(why: str, **record: Any) -> Plan:
    return Plan(level=LEVEL_SINGLE, draws=0, old_forecast=False, extra_usd=ZERO, why=why, **record)


def stopped_plan(*, failed: Decimal, allowance: Decimal, draw_worst: Decimal, max_usd: Decimal) -> Plan:
    """
    Today's single call for a question that comes after parity stopped for
    the day (ruling 8 of 21 Dec 2026; spend.FAILED_DRAW_SHARE). Its reason
    holds money only.
    """
    return single_plan(
        f"parity is stopped for the day: failed draws have booked US${money_display(failed)} of the "
        f"US${money_display(allowance)} they may, a quarter of the day's cap, and a draw's worst case here is "
        f"US${money_display(draw_worst)}",
        draw_worst_usd=draw_worst,
        max_usd=max_usd,
    )


def choose_plan(
    *,
    room: Decimal,
    draw_worst: Decimal,
    old_worst: Decimal,
    max_usd: Decimal,
    reserve: Decimal | None = None,
    to_come: int | None = None,
    single_call_price: Decimal | None = None,
    kept: Decimal | None = None,
    low_value_cap: Decimal | None = None,
    draws_wanted: int = DRAWS,
    old_wanted: bool = True,
) -> Plan:
    """
    The most the money allows, in this order: five draws and the unposted
    single forecast, five draws, three draws, today's single call. With
    `draws_wanted` at 3 (GLASS_EARTH_PARITY_DRAWS) the levels of five are three
    draws and that forecast, then three draws; without `old_wanted`
    (GLASS_EARTH_PARITY_OLD_FORECAST) there is no level with it. `room` is
    what is left of the daily cap after everything committed, this question
    on today's path at its worst case, and both reserves
    (room_after_reserves). A level's extra is its calls at their worst
    case, and never more than the per-question cap, which stops its draws
    before they could pass it.

    For a high-value question `max_usd` is its own cap and `low_value_cap`
    the low-value one (answer 6 of 21 Dec 2026, evening, "so the pair is
    made and draws 4 and 5 can run"). A level the room cannot hold under
    the question's own cap is tried under the low-value cap when that cap is
    the smaller, before a lower level: so the higher cap never leaves a
    question fewer draws, or no pair, where the low-value cap would have
    given them. The question then holds the low-value cap, and its gate
    stops its draws there.
    """
    record = dict(
        draw_worst_usd=draw_worst,
        old_worst_usd=old_worst,
        max_usd=max_usd,
        room_usd=room,
        reserve_usd=reserve,
        to_come=to_come,
        single_call_price_usd=single_call_price,
        kept_usd=kept,
    )
    caps = [max_usd]
    if low_value_cap is not None and low_value_cap < max_usd:
        caps.append(low_value_cap)
    levels: list[tuple[str, int, bool, Decimal]] = []
    if old_wanted:
        with_old = LEVEL_FULL if draws_wanted == DRAWS else LEVEL_THREE_AND_OLD
        levels.append((with_old, draws_wanted, True, draws_wanted * draw_worst + old_worst))
    if draws_wanted == DRAWS:
        levels.append((LEVEL_FIVE, DRAWS, False, DRAWS * draw_worst))
    levels.append((LEVEL_THREE, MIN_DRAWS, False, MIN_DRAWS * draw_worst))
    for level, draws, old_forecast, worst in levels:
        for cap in caps:
            extra = min(worst, cap)
            if extra <= room:
                why = "room above the reserve" if level == levels[0][0] else "the reserve left room for this much"
                if cap != max_usd:
                    why += (
                        f", under the low-value cap: the room held less than the US${money_display(min(worst, max_usd))} "
                        "this level holds under the question's own cap"
                    )
                return Plan(
                    level=level,
                    draws=draws,
                    old_forecast=old_forecast,
                    extra_usd=extra,
                    why=why,
                    **{**record, "max_usd": cap},
                )
    return single_plan("the reserve left no room for extra draws", **record)


# ------------------------------------------------------------------ the draws


@dataclass
class DrawResult:
    number: int
    # "ok": read. "failed": the call failed, its reply ended at the token
    # limit or held no answer text (ruling 5 of 21 Dec 2026), or its answer
    # could not be read. "not started": a limit left no room for it.
    outcome: str
    # A failure's exception type or the limit's name only: a message can hold model output.
    error: str | None = None
    prediction: Any = None
    started_s: float | None = None
    seconds: float | None = None
    # Set when the meter refused the draw: the limit's name. It ends the draws.
    stop: str | None = None

    def as_note(self) -> dict[str, Any]:
        note: dict[str, Any] = {"n": self.number, "outcome": self.outcome}
        if self.error is not None:
            note["error"] = self.error
        if self.prediction is not None:
            note["forecast"] = draw_values(self.prediction.prediction_value)
        if self.started_s is not None:
            note["started_s"] = round(self.started_s, 1)
        if self.seconds is not None:
            note["seconds"] = round(self.seconds, 1)
        return note


@dataclass
class DrawRun:
    draws: list[DrawResult] = field(default_factory=list)
    retried: bool = False
    # The money limit that stopped the draws, if one did: "question cap",
    # "plan", "daily cap" or LIMIT_FAILED_DRAWS ("model rest" until ruling 8
    # of 21 Dec 2026 took the draws' rest away).
    limited: str | None = None
    # Ruling 6 of 21 Dec 2026. What was kept for today's single forecast
    # when only that stood between the limit and one more draw (zero
    # otherwise), and that forecast's own record when it was made between
    # the draws (Gate.held_for_old, run_draws).
    held_usd: Decimal = ZERO
    old: dict[str, Any] | None = None
    # A numeric or discrete question: MIN_DRAWS must read, a money limit included.
    needs_three: bool = False

    @property
    def read(self) -> list[DrawResult]:
        return sorted((draw for draw in self.draws if draw.outcome == "ok"), key=lambda draw: draw.number)

    @property
    def made(self) -> int:
        return sum(1 for draw in self.draws if draw.outcome != "not started")

    @property
    def stands(self) -> bool:
        """
        Whether the draws read are the question's forecast: at least
        MIN_DRAWS of them, or any at all when a money limit stopped the
        draws (reading 3) of a yes/no or multiple choice question.
        """
        read = len(self.read)
        return read >= MIN_DRAWS or (self.limited is not None and read >= 1 and not self.needs_three)


class DrawRoom:
    """
    The quarter of the day's cap that failed draws may book, as the draws
    meet it (ruling 8 of 21 Dec 2026; spend.FAILED_DRAW_SHARE): the meter's
    check before a draw starts, its count when a draw ends, and a wait for
    a running draw to end. One for the bot, shared by its questions side by
    side, so a draw of one question can wait for a draw of another.
    """

    def __init__(self, meter: Any) -> None:
        self.meter = meter
        self._waiting: list[asyncio.Future] = []

    def open(self, worst: Decimal) -> Any | None:
        """A slot for a draw that may start, or None (spend.SpendMeter.open_draw)."""
        return self.meter.open_draw(worst)

    @property
    def stopped(self) -> bool:
        """Whether parity is stopped for the rest of the day."""
        return self.meter.parity_stopped()

    def widen(self, slot: Any, next_worst: Decimal) -> bool:
        """Whether a running draw may make one more call of this worst case (spend.SpendMeter.widen_draw)."""
        return self.meter.widen_draw(slot, next_worst)

    def close(self, slot: Any, *, failed: bool, number: int, error_type: str | None = None) -> None:
        """The draw has ended: count it, and let every draw that waits check again."""
        self.meter.close_draw(slot, failed=failed, number=number, error_type=error_type)
        waiting, self._waiting = self._waiting, []
        for future in waiting:
            if not future.done():
                future.set_result(None)

    async def a_draw_ended(self) -> bool:
        """Waits until a draw ends, of any question. False when none ended within DRAW_WAIT_SECONDS."""
        future = asyncio.get_running_loop().create_future()
        self._waiting.append(future)
        try:
            await asyncio.wait_for(future, timeout=DRAW_WAIT_SECONDS)
        except asyncio.TimeoutError:
            return False
        finally:
            if future in self._waiting:
                self._waiting.remove(future)
        return True


class Gate:
    """
    Whether one more call of this question may start: the per-question cap
    and the plan's extra, both on worst cases (reading 2). `booked` gives
    what the question has booked against the daily cap so far.

    (rule) Alex's ruling 6 of 21 Dec 2026: "Keep the 0.80 cap, but always
    make room in it for the sealed single forecast before draws 4 and 5. It
    is the other half of every round 2 pair." So before draw 4 or draw 5
    starts, the worst case of today's single forecast is held back as well
    (held_for_old), until that forecast has been made or left out
    (old_settled). Draws 1 to 3, and the draws of the retry round, which
    are made to reach three, hold nothing back.
    """

    def __init__(self, plan: Plan, booked: Callable[[], Decimal]) -> None:
        self.plan = plan
        self.booked = booked
        self.base = booked()
        # Set once today's single forecast, kept unposted, has had its
        # tries: it is booked, or it is not going to be made.
        self.old_settled = False
        # The draws now running (run_draws), and what the re-asks among them
        # may book beyond a draw's worst case, by the draw's number.
        self.running = 0
        self.reasks: dict[int, Decimal] = {}

    @property
    def in_flight(self) -> Decimal:
        """The worst cases of the draws now running, their re-asks included."""
        return self.running * self.plan.draw_worst_usd + sum(self.reasks.values(), ZERO)

    def start_reask(self, number: int, widen: Callable[[Decimal], bool]) -> bool:
        """
        Whether the running numeric draw `number` may ask once more: the
        re-ask's own worst case must fit the question's cap and the plan's
        extra beside every other draw now running, with the room for today's
        single forecast kept for draws 4 and 5 as before their first ask; then
        the failed draws' quarter (`widen`, DrawRoom.widen). The first answer
        is already booked. A re-ask that may start is counted until its draw
        ends, so no other call can take the same room.
        """
        reask = self.plan.reask_worst_usd
        if reask is None:
            return False
        others = self.in_flight - self.plan.draw_worst_usd
        if self.refusal(reask, others, self.held_for_old(number, retry=number > self.plan.draws)) is not None:
            return False
        if not widen(reask):
            return False
        self.reasks[number] = max(ZERO, reask - self.plan.draw_worst_usd)
        return True

    def draw_ended(self, number: int) -> None:
        self.running -= 1
        self.reasks.pop(number, None)

    def held_for_old(self, number: int, retry: bool = False) -> Decimal:
        """What is kept for today's single forecast before this draw starts (ruling 6)."""
        if retry or number <= MIN_DRAWS or not self.plan.old_forecast or self.old_settled:
            return ZERO
        return self.plan.old_worst_usd

    def refusal(self, job_worst: Decimal, in_flight_worst: Decimal = ZERO, held: Decimal = ZERO) -> str | None:
        """None when the call may start, or the name of the limit in its way."""
        booked = self.booked()
        if booked + in_flight_worst + job_worst + held > self.plan.max_usd:
            return "question cap"
        if (booked - self.base) + in_flight_worst + job_worst + held > self.plan.extra_usd:
            return "plan"
        return None


async def run_draws(
    *,
    plan: Plan,
    gate: Gate,
    make_draw: Callable[[int], Awaitable[Any]],
    refusal_of: Callable[[BaseException], str | None],
    timer: Callable[[], float],
    make_old: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    room: DrawRoom | None = None,
    needs_three: bool = False,
) -> DrawRun:
    """
    The plan's draws, in order, as many at once as the limits allow on worst
    cases, then one more round of only the draws missing to reach MIN_DRAWS
    (reading 1). A draw that raises is dropped. `refusal_of` names the limit
    when the meter refused a draw (the daily cap, or its rest for a failing
    model). A money limit ends the draws: nothing is retried after it, and
    the run says which limit it was (DrawRun.limited).

    Ruling 6 of 21 Dec 2026: draws 4 and 5 start only with room left for
    today's single forecast at its worst case (Gate.held_for_old). When
    that room alone is in the way, the draws stop there (DrawRun.held_usd
    says what was kept), and the caller makes that forecast from the room.
    One case goes further, to the same end: with no draw running, at least
    MIN_DRAWS draws read (so the draws stand whatever comes) and room for
    that forecast now, `make_old` makes it then and there (DrawRun.old). It
    is then booked at what it cost, nothing more is held for it, and draws
    4 and 5 go on if the limits still have room for them.

    Ruling 8 of 21 Dec 2026: with a `room`, each draw also needs its place
    in the quarter of the day's cap that failed draws may book, on worst
    cases (DrawRoom, spend.FAILED_DRAW_SHARE). When only draws now running
    are in the way, the draw waits for one to end: one of this question's
    first, else one of another question's. When it could not start even
    with none running, parity has stopped for the day, and the draws end
    with LIMIT_FAILED_DRAWS. A draw that fails is counted there with all it
    booked.

    `needs_three`: a numeric or discrete question's draws (DrawRun.stands).
    """
    run = DrawRun(needs_three=needs_three)
    began = timer()

    async def one(number: int, slot: Any = None) -> DrawResult:
        started = timer()
        failed, error_type = True, None
        if slot is not None:
            # In this draw's own task: every call it makes is counted to its slot.
            current_draw.set(slot)
        try:
            try:
                prediction = await make_draw(number)
            except Exception as error:
                error_type = type(error).__name__
                logger.warning(f"Parity draw {number} dropped: {error_type}")
                return DrawResult(
                    number, "failed", error_type, None, started - began, timer() - started,
                    stop=refusal_of(error),
                )
            failed = False
            return DrawResult(number, "ok", None, prediction, started - began, timer() - started)
        except BaseException as error:
            # Cancelled: what it booked counts as a failed draw's.
            error_type = type(error).__name__
            raise
        finally:
            gate.draw_ended(number)
            if room is not None and slot is not None:
                room.close(slot, failed=failed, number=number, error_type=error_type)

    async def a_round(numbers: list[int], retry: bool = False) -> None:
        pending = list(numbers)
        running: dict[asyncio.Task, int] = {}
        slots: dict[asyncio.Task, Any] = {}
        try:
            while pending or running:
                while pending and run.limited is None:
                    in_flight = len(running) * plan.draw_worst_usd + sum(gate.reasks.values(), ZERO)
                    held = gate.held_for_old(pending[0], retry)
                    refusal = gate.refusal(plan.draw_worst_usd, in_flight, held)
                    if refusal is not None:
                        # With draws still running, what they book may leave room: wait for one.
                        if running:
                            break
                        if held > ZERO and gate.refusal(plan.draw_worst_usd) is None:
                            # Only the room kept for today's single forecast is in the way (ruling 6).
                            if (
                                make_old is not None
                                and len(run.read) >= MIN_DRAWS
                                and gate.refusal(plan.old_worst_usd) is None
                            ):
                                run.old = {**(await make_old()), "before_draw": pending[0]}
                                gate.old_settled = True
                                continue
                            run.held_usd = held
                        run.limited = refusal
                        break
                    slot = None
                    if room is not None:
                        slot = room.open(plan.draw_worst_usd)
                        if slot is None:
                            # No place in the failed draws' quarter (ruling 8).
                            if room.stopped:
                                run.limited = LIMIT_FAILED_DRAWS
                                break
                            # Only draws now running are in the way: wait for one of this
                            # question's (below), else for one of another question's.
                            if running:
                                break
                            if await room.a_draw_ended():
                                continue
                            run.limited = LIMIT_FAILED_DRAWS
                            break
                    number = pending.pop(0)
                    gate.running += 1
                    task = asyncio.ensure_future(one(number, slot))
                    running[task] = number
                    slots[task] = slot
                if not running:
                    break
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in sorted(done, key=lambda task: running[task]):
                    del running[task]
                    result = task.result()
                    run.draws.append(result)
                    if result.stop is not None and run.limited is None:
                        run.limited = result.stop
        except BaseException:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            if room is not None:
                # A draw cancelled before its task ran never closed its slot.
                for task, number in running.items():
                    if slots.get(task) is not None:
                        room.close(slots[task], failed=True, number=number, error_type="CancelledError")
            raise
        run.draws.extend(DrawResult(number, "not started", run.limited) for number in pending)

    await a_round(list(range(1, plan.draws + 1)))
    missing = MIN_DRAWS - len(run.read)
    if 0 < missing and run.limited is None and plan.draws > 0:
        run.retried = True
        await a_round(list(range(plan.draws + 1, plan.draws + 1 + missing)), retry=True)
    return run


# ------------------------------------------------------------------ the run's line


def draws_line(question_id: Any, post_id: Any, text: str) -> str:
    """
    The run's line for a question that got fewer draws read than its setting asks
    (ruling 15): its IDs, then why. The text holds money, counts, limit
    names and exception types only, never anything of the question or of an
    answer: run_log.note() shows it in a live run's public console. (rule)
    Alex's ruling 10 of 21 Dec 2026: "Keep them in the console, as long as
    they never show a probability or a draw's value."
    """
    return f"Parity: question {question_id} (post {post_id}): {text}"


# The reasons, in the sealed note, of an unposted single forecast whose reply
# was dropped whole (answer 4 of 21 Dec 2026, evening; main.py,
# _parity_old_forecast): its error types.
DROPPED_OLD = frozenset(kind.__name__ for kind in DROPPED_REPLIES)


def why_no_pair(old: Mapping[str, Any] | None) -> str | None:
    """
    The run's line, after the IDs, for a question whose unposted single
    forecast was dropped whole: by its error type only, so the question has
    no pair. None otherwise.
    """
    if not old or old.get("made") or old.get("why") not in DROPPED_OLD:
        return None
    return f"the unposted single forecast was dropped ({old['why']}): this question has no pair"


def why_fewer_draws(plan: Plan, run: DrawRun | None, wanted: int = DRAWS) -> str | None:
    """
    How many draws were read and why fewer than `wanted` (ParitySettings.draws),
    from the question's plan and draws; None when that many were read. Text length and prize
    value reach a plan only as money (worst cases and the high-value
    reserve), so the money that set the plan is the reason given for it.
    """
    read = len(run.read) if run is not None else 0
    if read >= wanted:
        return None
    reasons: list[str] = []
    if plan.draws < wanted:
        reasons.append(f"the plan gave {plan.draws or 'none'}: {plan.why}{_money_behind(plan)}")
    if run is not None:
        failed = Counter(draw.error or "unknown" for draw in run.draws if draw.outcome == "failed")
        if failed:
            kinds = ", ".join(f"{count} {kind}" for kind, count in sorted(failed.items()))
            reasons.append(f"{sum(failed.values())} failed ({kinds})")
        if run.retried:
            reasons.append("its one retry round was made")
        if run.limited is not None:
            kept = (
                f", with US${money_display(run.held_usd)} of it kept for today's single forecast"
                if run.held_usd > ZERO
                else ""
            )
            reasons.append(f"the {run.limited} stopped the draws{kept}")
    posted = "the draws' aggregate" if run is not None and run.stands else "today's single call"
    return f"{read} of {wanted} draws read: {'; '.join(reasons) or 'no reason recorded'}; posted: {posted}"


def _money_behind(plan: Plan) -> str:
    """The money that set a plan, for its line; empty for a plan not made from money."""
    if plan.room_usd is None:
        return ""
    room = f"room US${money_display(plan.room_usd)}"
    if plan.reserve_usd is not None:
        room += f" after a reserve of US${money_display(plan.reserve_usd)} for {plan.to_come} question(s) still to come"
    if plan.kept_usd is not None:
        room += f" and US${money_display(plan.kept_usd)} kept for high-value questions"
    if plan.draw_worst_usd is None:
        return f" ({room})"
    return f" ({room}; a draw's worst case US${money_display(plan.draw_worst_usd)})"


# ------------------------------------------------------------------ the sealed note


def note(
    *,
    settings: ParitySettings,
    plan: Plan,
    run: DrawRun | None,
    source: str,
    old: dict[str, Any] | None,
    cost_usd: Mapping[str, Decimal],
    seconds: float | None,
) -> dict[str, Any]:
    """
    The paired record of one question, sealed in its ledger line as the
    "parity" field. It holds numbers and fixed words only: no question
    text, no option names (a multiple choice forecast is a list in option
    order), no model output.
    """
    read = len(run.read) if run is not None else 0
    return {
        "version": NOTE_VERSION,
        "level": plan.level,
        "why": plan.why,
        "model": settings.model_label,
        "effort": settings.effort,
        "plan": plan.as_note(),
        "draws": [draw.as_note() for draw in sorted(run.draws, key=lambda d: d.number)] if run is not None else [],
        "draws_read": read,
        "retried": bool(run.retried) if run is not None else False,
        # The money limit that stopped the draws, if one did.
        "stopped_by": run.limited if run is not None else None,
        # What that limit kept for today's single forecast when only that was
        # in the way of draw 4 or 5 (ruling 6 of 21 Dec 2026).
        "kept_for_old_usd": money_text(run.held_usd) if run is not None and run.held_usd > ZERO else None,
        # The posted forecast: its values are added when it is aggregated.
        "posted": {"source": source, "forecast": None},
        # Today's single forecast, never posted: made, or why not.
        "old": old,
        "cost_usd": {name: money_text(amount) for name, amount in cost_usd.items()},
        "seconds": round(seconds, 1) if seconds is not None else None,
    }
