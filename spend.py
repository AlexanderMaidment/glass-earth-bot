"""
Spending controls for glass-earth-bot.

Every model call is metered: its cost is recorded against the question it was
made for, and a hard daily cap stops the bot before a call could take the
day's spending over the cap. The one exception is a question already started:
it may finish past the cap by up to its calculated worst case minus its
reservation (SpendMeter.question_running). All money here is Decimal, in US
dollars.

How a cost is known, in order of preference:
- "openrouter_reported": the cost OpenRouter returns with the response
  (litellm asks for it on every OpenRouter call).
- "calculated_from_tokens": the token counts in the response times the prices
  in MODEL_PRICES, when OpenRouter reports no cost. Not used for web-search
  calls, whose number of searches is not in the response.
- "unknown": the call failed, or its cost could not be worked out. An unknown
  cost is never treated as zero: the cap counts it at its worst case.

The day is the UTC day, because GitHub runs the schedules in UTC (10:00 in
Brisbane). Spending is read back from forecasts/spend.jsonl, which the
GitHub workflows commit after each run, so the cap holds across runs. Runs on
your own computer write to forecasts/dry_run/spend.jsonl (ignored by git) and
count both files.

Two kinds of run can be going at once on GitHub: a forecast run (the
tournament workflow, in its own concurrency group) and a side run (the
learning loop, the test bot, the Cup, in the other group). Neither can see
what the other is spending while both run, so the cap is split in two parts,
one for each kind (see SIDE_ALLOWANCE_ENV). Each part holds by itself, so the
two together cannot pass the cap, whatever the timing.

P2's shadow (GLASS_EARTH_P2_NUMERIC=shadow, main.py) is paid from an
allowance of its own (ShadowAllowance, SHADOW_ALLOWANCE_ENV), never from the
daily cap: its spend lines have the event SHADOW_CALL_EVENT, and the daily
cap's meter leaves them out. With the switch at shadow, a UTC day may spend
up to what the daily cap allows plus that allowance.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

logger = logging.getLogger(__name__)

SPEND_LOG_PATH = Path("forecasts/spend.jsonl")
LOCAL_SPEND_LOG_PATH = Path("forecasts/dry_run/spend.jsonl")
SPEND_VERSION = 1

# Defaults, both changeable without editing code (see
# daily_cap_setting_from_env). US$2.00 fits a batch of 10 high-value
# questions at the measured cost of one question, about US$0.13 (see
# MEASURED_QUESTION_COST_USD below and GLASS_EARTH.md).
DEFAULT_DAILY_CAP_USD = Decimal("2.00")
# Low-value questions (for example MiniBench) may not spend into the last part
# of the cap, so that a high-value question later in the day can still run.
# Unless set, the reserve is US$2.00 or 40% of the cap, whichever is less, so
# a smaller cap still leaves room for low-value questions. At the default cap
# it is US$0.80.
DEFAULT_HIGH_VALUE_RESERVE_USD = Decimal("2.00")
DEFAULT_RESERVE_SHARE = Decimal("0.4")

CAP_ENV = "GLASS_EARTH_DAILY_CAP_USD"
# The last UTC day (YYYY-MM-DD) the cap in CAP_ENV applies. From the next day
# the cap is DEFAULT_DAILY_CAP_USD again. Unset means no end date.
CAP_UNTIL_ENV = "GLASS_EARTH_DAILY_CAP_UNTIL_UTC"
RESERVE_ENV = "GLASS_EARTH_HIGH_VALUE_RESERVE_USD"
QUESTION_RESERVATION_ENV = "GLASS_EARTH_QUESTION_RESERVATION_USD"

# The cap's two parts. A forecast run and a side run can be going at the same
# time (their workflows are in two concurrency groups), and each reads the
# spend log once, at its start, so neither sees what the other spends while
# both run. With one total they could pass the cap between them by whatever
# the other spends in the overlap. So each kind of run has its own part of the
# cap: side runs may book at most the side allowance a UTC day, forecast runs
# at most the cap less the side allowance. Runs of one kind never overlap (one
# concurrency group) and each sees the committed lines of the runs of its kind
# before it, so each part holds by itself and the two cannot pass the cap
# together. No lock, no call to GitHub, no waiting.
# What it costs: forecast runs cannot use the side allowance on a day no side
# run happens. Raise the cap by the allowance to keep their room.
# The setting is an amount in US dollars (0 gives side runs nothing), or "off"
# for one total as before the split. Unset, it is DEFAULT_SIDE_ALLOWANCE_USD:
# room for one question of the test bot, and for the learning loop's three
# short calls many times over.
SIDE_ALLOWANCE_ENV = "GLASS_EARTH_SIDE_ALLOWANCE_USD"
DEFAULT_SIDE_ALLOWANCE_USD = Decimal("0.30")
SIDE_ALLOWANCE_OFF = "off"
# The run modes of forecast runs: the modes run by the workflow in the
# concurrency group glass-earth-forecast (run_bot_on_tournament.yaml). Every
# other run mode is a side run, and its workflow must be in the group
# glass-earth-model-spend (tests/test_cap_split.py checks both).
FORECAST_RUN_MODES = frozenset({"tournament"})
FORECAST_PART = "forecast runs"
SIDE_PART = "side runs"

# P2's shadow book (ShadowAllowance). With GLASS_EARTH_P2_NUMERIC at shadow,
# P2 is asked after the run's last live forecast and its calls are paid from
# an allowance of their own, in US dollars a UTC day (SHADOW_ALLOWANCE_ENV,
# read by p2_numeric.py), never from the daily cap or either of its parts.
# Each such call is one spend line with this event. The daily cap's meter
# reads its day, so a line that cannot be read beside it is still placed, and
# then leaves it out of every total, part, rest and failed share
# (SpendMeter._read_spent_today). So with the switch at shadow, the most a
# UTC day may spend is what the daily cap allows plus the allowance.
SHADOW_CALL_EVENT = "p2_shadow_call"
SHADOW_ALLOWANCE_ENV = "GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD"

# The measured cost of one real question (observed): OpenRouter reported
# US$0.13286552 used on the bot's key after the 3 November 2026 dry run of one
# bot-testing-area question (question 46451, one Opus forecast). The bot's own
# record of that run's five calls (forecasts/dry_run/ledger.jsonl, kept on the
# computer that ran it) gives the same total: research US$0.0875395, summary
# US$0.0002966, forecast US$0.044644, two parsing calls US$0.00038542.
MEASURED_QUESTION_COST_USD = Decimal("0.13286552")
# What a question with one Opus forecast needs left of the cap before it
# starts: twice the measured cost, rounded up to the cent (calculated:
# US$0.27). main.py multiplies it by the forecasts a question takes. A
# question can cost more than its reservation; once it has started,
# SpendMeter.question_running lets it finish.
QUESTION_RESERVATION_USD = (2 * MEASURED_QUESTION_COST_USD).quantize(
    Decimal("0.01"), rounding=ROUND_CEILING
)

# A conservative token estimate for text the bot sends: about 4 characters
# make a token in English, so counting 3 overestimates.
CHARS_PER_TOKEN_ESTIMATE = 3

UNKNOWN = "Unknown"
ZERO = Decimal("0")


class SpendCapReached(RuntimeError):
    """A model call was refused because it could take spending over the cap."""


class SpendRecordUnreadable(RuntimeError):
    """A spend log could not be read at all, so today's spending is unknown."""


class ModelRested(RuntimeError):
    """A call was refused before it was made: its model keeps failing (see FAILED_CALL_SHARE)."""


# What calls that fail may take from a day's cap. A call that fails reports no
# cost and may still have been charged, so it is booked at its worst case: the
# cap never counts less than was spent. Left at that, an outage books the whole
# cap away on calls that most likely cost nothing, and every question after it
# is skipped. So a model that keeps failing is held back, in two steps:
# - once failed calls have booked FAILED_CALL_SHARE of the day's cap, a model
#   whose last call today failed is rested: a call to it is refused before it
#   is made and books nothing (ModelRested). It gets one call again
#   REST_MINUTES after its last failed call, so an outage that ends is found;
# - once they have booked FAILED_CALL_LIMIT_SHARE, it is rested until the
#   next UTC day.
# A model that is answering is never rested. So the most failed calls can book
# in a day is FAILED_CALL_LIMIT_SHARE of the cap plus one more failed call for
# each model. Parity's draws are not rested this way: what failed draws may
# book has its own limit (FAILED_DRAW_SHARE below).
FAILED_CALL_SHARE = Decimal("0.25")
FAILED_CALL_LIMIT_SHARE = Decimal("0.50")
REST_MINUTES = 60
# The two ways a model is rested (SpendMeter.rest_state).
RESTED_FOR_NOW = "for now"
RESTED_FOR_THE_DAY = "for the day"
# Purposes whose calls are kept apart from every other call to the same
# model (rest_key): parity's draws (parity.FORECASTER_PURPOSE), with the
# parsing calls booked as a draw. Each such purpose is a rest group of its
# own, and every other call is the other group (rest_group). The other
# group's models are rested by their own last calls and by what that group's
# failed calls have booked today against the two shares above, never by a
# draw's. So a failed draw never pauses today's single forecast call to the
# same model, however much failed draws have booked, and a failed single call
# never stops the draws (Alex's ruling 33 of 20 Dec 2026: "a failed draw
# never pauses the live single call"). failed_today still counts every
# failed call. Since his ruling 8 of 21 Dec 2026 a draw's own model is never
# rested (SpendMeter.rest_state): FAILED_DRAW_SHARE is the draws' limit.
RESTED_APART = frozenset({"parity_forecaster"})
# What failed parity draws may book of a day's cap. (rule) Alex's ruling 8 of
# 21 Dec 2026: "The daily cap stays one hard total for everything. Inside it,
# failed draws may book at most a quarter of the cap; past that, parity stops
# for the day and questions get today's single call."
# - A failed draw is one that gave no forecast: its call failed or timed out,
#   its reply ended at the token limit or held no answer text, or its answer
#   could not be read. Everything it booked counts, its parsing included,
#   whether its calls were booked as failed (at their worst case) or as
#   answered (at their cost).
# - It is checked on worst cases before each draw starts
#   (SpendMeter.open_draw): a draw starts only if what failed draws have
#   booked today, the worst cases of the draws now running (in this run, for
#   any question) and its own worst case fit in the quarter. So failed draws
#   never book more than the quarter, as far as a draw's worst case holds
#   (parity.py says where it does not: a parsing call's second try).
# - A draw that fits only once others have ended waits for one of them
#   (parity.run_draws). When a draw would not fit even with none running,
#   parity is stopped for the rest of the UTC day
#   (SpendMeter.parity_stopped): every later question, in this run and in
#   later ones, takes today's single call.
# - The spend log keeps a line for each failed draw (DRAW_FAILED_EVENT) and
#   one for the stop (PARITY_STOPPED_EVENT), each with cap_basis_usd 0: the
#   calls' own lines hold the money. A run reads them back as it reads the
#   day's spending, so the quarter holds across runs as the cap does.
FAILED_DRAW_SHARE = Decimal("0.25")
DRAW_FAILED_EVENT = "parity_draw_failed"
PARITY_STOPPED_EVENT = "parity_stopped"


# The least one unreadable line of a spend log counts as against today's cap
# when it could be today's: one question's reservation. A line records one
# call, and the most a call books is its worst case (a failed call is booked
# at it). So a lost line counts as the dearest worst case of any call the logs
# still show, on any day, and as this when they show none dearer
# (SpendMeter.unreadable_line_counts_as). It is the dearest call on record,
# not a proof: a call dearer than any the logs have seen could still be lost.
UNREADABLE_LINE_COUNTS_AS_USD = QUESTION_RESERVATION_USD
# The lines that record one call each, made or refused, with its worst case.
_CALL_EVENTS = ("model_call", "call_refused", "call_rested")


@dataclass(frozen=True)
class UnreadableLine:
    """One line of a spend log that was skipped because it could not be read."""

    path: str
    line: int
    # Whether it could be today's, and so was counted against today's cap.
    counted: bool


class OverlappingBatchRefused(RuntimeError):
    """A second batch of questions tried to run alongside one already running."""


@dataclass(frozen=True)
class ModelPrice:
    """US dollars per token, as OpenRouter's model list states them."""

    prompt: Decimal
    completion: Decimal
    cache_read: Decimal
    web_search: Decimal
    # Some models charge more per token once a prompt reaches this size.
    long_prompt_from_tokens: int | None = None
    long_prompt: Decimal | None = None
    long_completion: Decimal | None = None

    def per_token(self, prompt_tokens: int) -> tuple[Decimal, Decimal]:
        if (
            self.long_prompt_from_tokens is not None
            and prompt_tokens >= self.long_prompt_from_tokens
            and self.long_prompt is not None
            and self.long_completion is not None
        ):
            return self.long_prompt, self.long_completion
        return self.prompt, self.completion


# Observed on OpenRouter's public model list, GET
# https://openrouter.ai/api/v1/models (no key needed), retrieved
# 2026-11-03T04:29:51Z, 451 models listed. Strings are copied as listed.
PRICES_RETRIEVED_AT_UTC = "2026-11-03T04:29:51Z"
MODEL_PRICES: dict[str, ModelPrice] = {
    # US$4 per million input tokens, US$20 per million output tokens.
    "anthropic/claude-opus-5.5": ModelPrice(
        prompt=Decimal("0.000004"),
        completion=Decimal("0.00002"),
        cache_read=Decimal("0.0000002"),
        web_search=Decimal("0.01"),
    ),
    # For parity (parity.DRAW_EFFORT), read from the same public list on
    # 2026-12-21T20:47Z, later than PRICES_RETRIEVED_AT_UTC above, which
    # still dates the rest: the same four prices as opus-5.5.
    # US$4 per million input tokens, US$20 per million output tokens.
    "anthropic/claude-opus-5.6": ModelPrice(
        prompt=Decimal("0.000004"),
        completion=Decimal("0.00002"),
        cache_read=Decimal("0.0000002"),
        web_search=Decimal("0.01"),
    ),
    # US$10 per million input tokens, US$50 per million output tokens.
    "anthropic/claude-fable-5.1": ModelPrice(
        prompt=Decimal("0.00001"),
        completion=Decimal("0.00005"),
        cache_read=Decimal("0.00000025"),
        web_search=Decimal("0.01"),
    ),
    # The two models below are for parity (parity.DRAW_EFFORT) and were
    # read from the same public list on 2026-12-19T21:44:49Z, 479 models
    # listed, later than PRICES_RETRIEVED_AT_UTC above, which still dates the
    # rest. anthropic/claude-opus-5.5 listed 0.000004 and 0.00002 then too.
    # US$8 per million input tokens, US$40 per million output tokens.
    "anthropic/claude-fable-5.2": ModelPrice(
        prompt=Decimal("0.000008"),
        completion=Decimal("0.00004"),
        cache_read=Decimal("0.0000002"),
        web_search=Decimal("0.01"),
    ),
    # US$8 / US$40 per million, US$16 / US$60 from 272,000 prompt tokens.
    "openai/gpt-6.3-astra": ModelPrice(
        prompt=Decimal("0.000008"),
        completion=Decimal("0.00004"),
        cache_read=Decimal("0.0000004"),
        web_search=Decimal("0.01"),
        long_prompt_from_tokens=272000,
        long_prompt=Decimal("0.000016"),
        long_completion=Decimal("0.00006"),
    ),
    # US$1 / US$5 per million, doubled from 272,000 prompt tokens.
    "openai/gpt-6.1-terra": ModelPrice(
        prompt=Decimal("0.000001"),
        completion=Decimal("0.000005"),
        cache_read=Decimal("0.00000005"),
        web_search=Decimal("0.01"),
        long_prompt_from_tokens=272000,
        long_prompt=Decimal("0.000002"),
        long_completion=Decimal("0.0000075"),
    ),
    # L4's second lab. Not from the list above: from the models sheet of the
    # edge job (Anthropic's model page, read in Dec 2026). US$2 / US$10 per
    # million; the cache price is an estimate (a tenth of the prompt price).
    "anthropic/claude-sonnet-5.5": ModelPrice(
        prompt=Decimal("0.000002"),
        completion=Decimal("0.00001"),
        cache_read=Decimal("0.0000002"),
        web_search=Decimal("0.01"),
    ),
    # US$0.10 / US$0.50 per million; dearer from 100,000 prompt tokens, priced
    # here at double (an estimate: the sheet does not give the long price).
    "anthropic/claude-haiku-5.5": ModelPrice(
        prompt=Decimal("0.0000001"),
        completion=Decimal("0.0000005"),
        cache_read=Decimal("0.00000001"),
        web_search=Decimal("0.01"),
        long_prompt_from_tokens=100000,
        long_prompt=Decimal("0.0000002"),
        long_completion=Decimal("0.000001"),
    ),
    # US$0.10 / US$0.50 per million, doubled from 272,000 prompt tokens.
    "openai/gpt-6-luna": ModelPrice(
        prompt=Decimal("0.0000001"),
        completion=Decimal("0.0000005"),
        cache_read=Decimal("0.00000001"),
        web_search=Decimal("0.01"),
        long_prompt_from_tokens=272000,
        long_prompt=Decimal("0.0000002"),
        long_completion=Decimal("0.00000075"),
    ),
}


def price_key(model: str) -> str:
    """The MODEL_PRICES key for a litellm model name."""
    key = model.removeprefix("openrouter/")
    return key.split(":", 1)[0]


def price_for(model: str) -> ModelPrice:
    key = price_key(model)
    if key not in MODEL_PRICES:
        raise KeyError(
            f"No price recorded for {key}. Add it to MODEL_PRICES from OpenRouter's model list first."
        )
    return MODEL_PRICES[key]


def is_web_search_model(model: str) -> bool:
    return model.endswith(":online")


def rest_key(model: str, purpose: object = None) -> str:
    """
    What a model is rested as (FAILED_CALL_SHARE): its price key, and apart
    from it the same model with web search, whose calls can fail on their own.
    A call for a purpose in RESTED_APART is rested apart again, as the same
    key with its purpose added.
    """
    key = price_key(model)
    return _rest_name(f"{key}:online" if is_web_search_model(model) else key, purpose)


def rest_group(purpose: object = None) -> str | None:
    """
    The rest group of a call (RESTED_APART): its purpose when that purpose
    rests apart, or None, the group of every other call.
    """
    return purpose if isinstance(purpose, str) and purpose in RESTED_APART else None


def _rest_name(key: str, purpose: object) -> str:
    """A rest key with the purpose added when it rests apart (RESTED_APART)."""
    group = rest_group(purpose)
    return key if group is None else f"{key} ({group})"


def _failed_calls_text(purpose: object) -> str:
    """Whose failed calls rest a call for this purpose, in words (SpendMeter.failed_today_in)."""
    group = rest_group(purpose)
    if group is not None:
        return f"failed {group} calls"
    return "failed calls" + (f" other than {', '.join(sorted(RESTED_APART))}" if RESTED_APART else "")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE) + 50


def to_decimal(value: Any) -> Decimal:
    """Money from a string, int or Decimal. Floats are refused."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("Money must not be a float; pass a string or Decimal")
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError(f"Not an amount of money: {value!r}") from e


def _amount_or_zero(value: Any) -> Decimal:
    """An amount above zero from a record, or zero when it is not one (never raises)."""
    try:
        amount = to_decimal(value)
    except (TypeError, ValueError, ArithmeticError):
        return ZERO
    return amount if amount.is_finite() and amount > ZERO else ZERO


def _moment_or(value: Any, default: datetime) -> datetime:
    """The UTC time a record was written at, or the default when it is not one."""
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return default


def money_text(amount: Decimal | str) -> str:
    """An exact amount as plain text, for records that must add up."""
    if isinstance(amount, str):
        return amount
    return format(amount, "f")


def money_display(amount: Decimal) -> str:
    """An amount rounded to a hundredth of a cent, for log lines."""
    return f"{amount.quantize(Decimal('0.0001'))}"


def worst_case_call_cost(
    model: str,
    prompt_tokens: int,
    max_output_tokens: int,
    max_searches: int = 0,
) -> Decimal:
    """The most one call can cost: every output token used, every search made."""
    price = price_for(model)
    prompt_price, completion_price = price.per_token(prompt_tokens)
    cost = Decimal(prompt_tokens) * prompt_price + Decimal(max_output_tokens) * completion_price
    if max_searches:
        cost += Decimal(max_searches) * price.web_search
    return cost


@dataclass
class CallUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_prompt_tokens: int | None
    reported_cost: Decimal | None


def usage_from_response(response: Any) -> CallUsage:
    """Read the token counts and OpenRouter's reported cost from a litellm response."""
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = (
        getattr(usage, "completion_tokens", None) if usage is not None else None
    )
    cached = None
    details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
    reported = None
    hidden = getattr(response, "_hidden_params", None) or {}
    headers = hidden.get("additional_headers") or {}
    raw_cost = headers.get("llm_provider-x-litellm-response-cost")
    if raw_cost is not None:
        try:
            # litellm stores OpenRouter's number as a float; go through its
            # shortest text form so no binary rounding is carried over.
            reported = Decimal(repr(raw_cost)) if isinstance(raw_cost, float) else to_decimal(raw_cost)
        except (ValueError, TypeError):
            reported = None
    return CallUsage(
        prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
        completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
        cached_prompt_tokens=cached if isinstance(cached, int) else None,
        reported_cost=reported,
    )


def cost_of_call(model: str, usage: CallUsage) -> tuple[Decimal | None, str]:
    """(cost, source). Cost is None when it cannot be known."""
    if usage.reported_cost is not None:
        return usage.reported_cost, "openrouter_reported"
    if is_web_search_model(model):
        # The number of searches is not in the response.
        return None, "unknown"
    if usage.prompt_tokens is None or usage.completion_tokens is None:
        return None, "unknown"
    price = price_for(model)
    prompt_price, completion_price = price.per_token(usage.prompt_tokens)
    cached = usage.cached_prompt_tokens or 0
    uncached = max(usage.prompt_tokens - cached, 0)
    cost = (
        Decimal(uncached) * prompt_price
        + Decimal(cached) * price.cache_read
        + Decimal(usage.completion_tokens) * completion_price
    )
    return cost, "calculated_from_tokens"


@dataclass
class QuestionTag:
    """Which question the current model calls are for."""

    question_id: int | None
    post_id: int | None
    url: str | None


current_question: ContextVar[QuestionTag | None] = ContextVar(
    "current_question", default=None
)


@dataclass
class DrawSlot:
    """One parity draw, from the check before it starts until it ends (SpendMeter.open_draw, close_draw)."""

    worst_case: Decimal
    tag: QuestionTag | None
    # What its calls have booked against the cap so far, its parsing included.
    booked: Decimal = ZERO
    closed: bool = False


# The parity draw the current task is making, so that each call it makes is
# counted to it (SpendMeter.reserve_call). Set in the draw's own task
# (parity.run_draws); None everywhere else.
current_draw: ContextVar[DrawSlot | None] = ContextVar("current_draw", default=None)


def _tag_key(tag: QuestionTag) -> tuple[str, int]:
    # A tag is not hashable; while its question runs, the tag object itself
    # is in the question's context, so its identity names the hold.
    return ("question", id(tag))


def utc_day(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d")


def _now() -> datetime:
    return datetime.now(timezone.utc)


_UTC_DAY_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _as_date(day: str) -> date:
    return date.fromisoformat(day)


def utc_day_setting(raw: str | None, name: str = CAP_UNTIL_ENV) -> str | None:
    """A UTC day written YYYY-MM-DD, or None when unset. Anything else stops the run."""
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return None
    text = raw.strip()
    if _UTC_DAY_TEXT.fullmatch(text):
        try:
            return _as_date(text).isoformat()
        except ValueError:
            pass
    raise ValueError(
        f"{name} must be a date written YYYY-MM-DD (the last UTC day the cap in {CAP_ENV} "
        f"applies), but it is {raw!r}. Leave it unset for a cap with no end date."
    )


def amount_setting(raw: str, name: str) -> Decimal:
    """An amount in US dollars from a setting. Anything else stops the run."""
    try:
        amount: Decimal | None = to_decimal(raw.strip())
    except (TypeError, ValueError):
        amount = None
    if amount is None or not amount.is_finite():
        raise ValueError(f"{name} must be an amount in US dollars, such as 2.00, but it is {raw!r}.")
    return amount


@dataclass(frozen=True)
class DailyCapSetting:
    """
    The daily cap as it was set. `cap` applies through the UTC day
    `until_utc_day` (YYYY-MM-DD; None means no end date) and
    DEFAULT_DAILY_CAP_USD after it. `reserve` is the high-value reserve as
    set, or None for the default rule, which follows whichever cap applies.
    """

    cap: Decimal
    reserve: Decimal | None = None
    until_utc_day: str | None = None

    def __post_init__(self) -> None:
        for amount in (self.cap, self.reserve):
            if amount is None:
                continue
            if not isinstance(amount, Decimal):
                raise TypeError("The cap and reserve must be Decimal")
            if not amount.is_finite():
                raise ValueError("The cap and reserve must be finite amounts")
        if self.cap < ZERO:
            raise ValueError("The daily cap cannot be negative")
        if self.reserve is not None and self.reserve < ZERO:
            raise ValueError("The high-value reserve cannot be negative")
        if self.until_utc_day is not None:
            object.__setattr__(self, "until_utc_day", utc_day_setting(self.until_utc_day))

    def applies_on(self, day: str) -> bool:
        """Whether `cap` (rather than the default) is the cap on this UTC day."""
        return self.until_utc_day is None or _as_date(day) <= _as_date(self.until_utc_day)

    def for_day(self, day: str) -> tuple[Decimal, Decimal]:
        """(cap, reserve) in force on a UTC day written YYYY-MM-DD."""
        cap = self.cap if self.applies_on(day) else DEFAULT_DAILY_CAP_USD
        if self.reserve is None:
            reserve = min(DEFAULT_HIGH_VALUE_RESERVE_USD, cap * DEFAULT_RESERVE_SHARE)
        else:
            reserve = self.reserve
        return cap, min(reserve, cap)

    def describe(self, day: str) -> str:
        """The cap in force on a UTC day, in one line for the run log."""
        cap, reserve = self.for_day(day)
        text = f"Daily cap: US${money_display(cap)} a UTC day"
        if self.until_utc_day is not None:
            if self.applies_on(day):
                text += (
                    f" until the end of {self.until_utc_day}, then "
                    f"US${money_display(DEFAULT_DAILY_CAP_USD)} ({CAP_UNTIL_ENV})"
                )
            else:
                text += (
                    f" (the default again: the US${money_display(self.cap)} cap ended "
                    f"with {self.until_utc_day}, {CAP_UNTIL_ENV})"
                )
        return text + f"; US${money_display(reserve)} of it is kept for high-value questions."


def daily_cap_setting_from_env(
    override: str | None = None,
    reserve_override: str | None = None,
    until_override: str | None = None,
) -> DailyCapSetting:
    """
    The cap and reserve from the command line, the environment, or the
    defaults. The end date (GLASS_EARTH_DAILY_CAP_UNTIL_UTC) applies to the
    cap from the environment. A cap given on the command line is for that run
    only and has no end date, though a malformed end date still stops the run.
    """
    from_command_line = override is not None
    raw_cap = override if from_command_line else os.getenv(CAP_ENV)
    cap_name = "--daily-cap-usd" if from_command_line else CAP_ENV
    cap = (
        DEFAULT_DAILY_CAP_USD
        if raw_cap is None or raw_cap.strip() == ""
        else amount_setting(raw_cap, cap_name)
    )
    raw_reserve = reserve_override if reserve_override is not None else os.getenv(RESERVE_ENV)
    reserve_name = "--high-value-reserve-usd" if reserve_override is not None else RESERVE_ENV
    reserve = (
        None
        if raw_reserve is None or raw_reserve.strip() == ""
        else amount_setting(raw_reserve, reserve_name)
    )
    until = utc_day_setting(
        until_override if until_override is not None else os.getenv(CAP_UNTIL_ENV)
    )
    if cap < ZERO:
        raise ValueError(f"The daily cap cannot be negative ({cap_name} is {raw_cap!r})")
    if reserve is not None and reserve < ZERO:
        raise ValueError(
            f"The high-value reserve cannot be negative ({reserve_name} is {raw_reserve!r})"
        )
    return DailyCapSetting(
        cap=cap, reserve=reserve, until_utc_day=None if from_command_line else until
    )


def daily_cap_from_env(
    override: str | None = None,
    reserve_override: str | None = None,
    *,
    today: str | None = None,
) -> tuple[Decimal, Decimal]:
    """(cap, reserve) in force today, or on the UTC day given, from the settings."""
    setting = daily_cap_setting_from_env(override, reserve_override)
    return setting.for_day(today if today is not None else utc_day(_now()))


def question_reservation_from_env(override: str | None = None) -> Decimal:
    """
    What one Opus forecast of a question needs left of the cap before the
    question starts: GLASS_EARTH_QUESTION_RESERVATION_USD, or
    QUESTION_RESERVATION_USD (twice the measured cost of one question).
    """
    raw = override if override is not None else os.getenv(QUESTION_RESERVATION_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return QUESTION_RESERVATION_USD
    amount = amount_setting(raw, QUESTION_RESERVATION_ENV)
    if amount <= ZERO:
        raise ValueError(
            f"{QUESTION_RESERVATION_ENV} must be more than zero, but it is {raw!r}. Leave it "
            f"unset for US${money_text(QUESTION_RESERVATION_USD)}, twice the measured cost of one question."
        )
    return amount


def is_side_run(run_mode: Any) -> bool:
    """Whether a run in this mode spends from the side runs' part of the cap."""
    return run_mode not in FORECAST_RUN_MODES


def side_allowance_from_env() -> Decimal | None:
    """
    What side runs may book of the cap in a UTC day
    (GLASS_EARTH_SIDE_ALLOWANCE_USD), or None when the split is switched off
    ("off": one total for every run). Unset means
    DEFAULT_SIDE_ALLOWANCE_USD. Anything else stops the run.
    """
    raw = os.getenv(SIDE_ALLOWANCE_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return DEFAULT_SIDE_ALLOWANCE_USD
    if raw.strip().lower() == SIDE_ALLOWANCE_OFF:
        return None
    try:
        amount = amount_setting(raw, SIDE_ALLOWANCE_ENV)
    except ValueError as error:
        raise ValueError(f'{error} Or "{SIDE_ALLOWANCE_OFF}" for one total for every run.') from error
    if amount < ZERO:
        raise ValueError(f"{SIDE_ALLOWANCE_ENV} cannot be negative, but it is {raw!r}.")
    return amount


@dataclass
class Reservation:
    amount: Decimal
    model: str
    purpose: str
    tag: QuestionTag | None
    # Above zero when the call fitted only under the allowance of the
    # question it was made for (see SpendMeter.question_running).
    over_cap_allowance: Decimal = ZERO
    # The running question whose hold this call draws on, or None.
    hold_key: Any = None
    # The parity draw this call is part of, or None (current_draw).
    draw: DrawSlot | None = None


@dataclass
class QuestionHold:
    """
    What one running question holds of the cap (SpendMeter.question_running):
    its reservation and allowance past the cap (for its own calls), its
    calculated worst case (what every other question counts it at), and what
    its calls have booked and have in flight since it started.
    """

    reservation: Decimal
    allowance: Decimal
    worst_case: Decimal
    booked: Decimal = ZERO
    in_flight: Decimal = ZERO

    @property
    def outstanding(self) -> Decimal:
        """The part of its reservation not yet booked or in flight."""
        return max(ZERO, self.reservation - self.booked - self.in_flight)

    @property
    def blocks(self) -> Decimal:
        """What other questions count it at: its worst case not yet booked or in flight."""
        return max(ZERO, self.worst_case - self.booked - self.in_flight)


@dataclass
class QuestionCost:
    known: Decimal = ZERO
    unknown_calls: int = 0
    cap_basis: Decimal = ZERO
    by_model: dict[str, Decimal] = field(default_factory=dict)
    calls: int = 0

    def as_text(self) -> str:
        if self.unknown_calls:
            return UNKNOWN
        return money_text(self.known)


class SpendMeter:
    """
    Keeps today's spending, refuses calls that could take it over the cap,
    and records every call in the spend log.
    """

    def __init__(
        self,
        *,
        cap: Decimal | None = None,
        reserve: Decimal | None = None,
        cap_setting: DailyCapSetting | None = None,
        log_path: Path,
        read_paths: Iterable[Path],
        run_mode: str,
        dry_run: bool,
        clock: Callable[[], datetime] = _now,
        side_allowance: Decimal | None = None,
    ) -> None:
        # Either a cap and reserve for every day, or a setting that can change
        # the cap from one UTC day to the next (an end date).
        if cap_setting is None:
            if not isinstance(cap, Decimal) or not isinstance(reserve, Decimal):
                raise TypeError("The cap and reserve must be Decimal")
            cap_setting = DailyCapSetting(cap=cap, reserve=reserve)
        elif cap is not None or reserve is not None:
            raise TypeError("Give the meter a cap and reserve, or a cap setting, not both")
        # What side runs may book of the cap in a day (SIDE_ALLOWANCE_ENV), or
        # None for one total for every run.
        if side_allowance is not None:
            if not isinstance(side_allowance, Decimal):
                raise TypeError("The side allowance must be Decimal")
            if not side_allowance.is_finite() or side_allowance < ZERO:
                raise ValueError("The side allowance must be a finite amount, zero or more")
        self.side_allowance = side_allowance
        self.cap_setting = cap_setting
        self.log_path = log_path
        self.read_paths = list(dict.fromkeys([*read_paths, log_path]))
        self.run_mode = run_mode
        self.is_side_run = is_side_run(run_mode)
        self.dry_run = dry_run
        self.clock = clock
        self.day = utc_day(clock())
        self._set_day_limits()
        # Models refused in this run because they are rested (ModelRested),
        # and how (RESTED_FOR_NOW or RESTED_FOR_THE_DAY), for the run to
        # alert on (main.py).
        self.rested: dict[str, str] = {}
        # Calls now being made, by model: a rested model's one call after
        # its rest must end before it gets another.
        self._calls_in_flight: dict[str, int] = {}
        # For FAILED_DRAW_SHARE: the worst cases of the parity draws now
        # running, what failed draws have booked in this run, and whether
        # this run stopped parity for the day.
        self._draws_open = ZERO
        self.failed_draws_this_run = ZERO
        self._parity_stopped_this_run = False
        self.spent_before_run = self._read_spent_today()
        self.spent_this_run = ZERO
        # What failed calls have booked in this run (see FAILED_CALL_SHARE),
        # in all and by rest group (rest_group).
        self.failed_this_run = ZERO
        self._failed_this_run_by_group: dict[str | None, Decimal] = {}
        self.in_flight = ZERO
        self.by_question: dict[int | None, QuestionCost] = {}
        self.skips: list[dict[str, Any]] = []
        self._batch_running = False
        # The questions now running, each with what it holds of the cap
        # (QuestionHold). One at a time unless max_questions_at_once is set
        # higher (main.py, GLASS_EARTH_PARALLEL_QUESTIONS); with one, every
        # check is the one it always was.
        self.max_questions_at_once = 1
        self._holds: dict[Any, QuestionHold] = {}
        # Checks and bookings happen under this lock, so a reservation is
        # never decided on a total another call is changing.
        self._lock = threading.RLock()

    def _set_day_limits(self) -> None:
        """
        The cap and reserve in force on self.day, and the cap's two parts
        when it is split (SIDE_ALLOWANCE_ENV). self.kept_for_other_runs is
        the part of the cap this run may not book: the side allowance for a
        forecast run, the rest of the cap for a side run, zero with no split.
        """
        self.cap, self.reserve = self.cap_setting.for_day(self.day)
        if self.side_allowance is None:
            self.kept_for_other_runs = ZERO
            return
        side_part = min(self.side_allowance, self.cap)
        if self.is_side_run:
            self.kept_for_other_runs = self.cap - side_part
            # The reserve keeps room for high-value questions, which forecast
            # runs take from their own part: a side run keeps none.
            self.reserve = ZERO
        else:
            self.kept_for_other_runs = side_part
            self.reserve = min(self.reserve, self.cap - side_part)

    # ------------------------------------------------------------ reading

    def _read_spent_today(self) -> Decimal:
        """
        Today's spending in the spend logs. One line that cannot be read no
        longer stops the run: it is skipped and noted in
        self.unreadable_lines, for the run to alert on (main.py). The logs
        are appended in time order, so the readable lines around it say
        whether it could be today's. If it could, it is counted as the
        dearest call the logs show (self.unreadable_line_counts_as, at least
        UNREADABLE_LINE_COUNTS_AS_USD), so the cap errs towards spending
        less; if it sits between lines of earlier days it is not counted.
        A file that cannot be read at all still stops the run: then today's
        spending is unknown.

        It also notes what today's failed calls have booked, and for each
        model whose last call today failed, when that was (see
        FAILED_CALL_SHARE); and what runs of this run's kind have booked
        today (self.part_before_run, see SIDE_ALLOWANCE_ENV). A lost line
        that is counted is counted in both parts, and so is a line whose run
        mode cannot be read. And what today's failed parity draws have
        booked, and whether parity was stopped today (FAILED_DRAW_SHARE).

        A line of P2's shadow (SHADOW_CALL_EVENT) is paid from its own
        allowance (ShadowAllowance): it is read for its day only, so the
        lines that cannot be read around it are still placed, and then left
        out of the total, both parts, the failed share, the rests and the
        dearest call. What P2's shadow booked today is kept apart, for the
        run's lines only, counted as its book counts it: its lines, plus
        each counted lost line as the dearest shadow call on record, at
        least UNREADABLE_LINE_COUNTS_AS_USD (self.shadow_booked_today). How
        many of today's lines are its own is kept too
        (self.shadow_lines_today): a lost line alone says nothing of P2.
        """
        total = ZERO
        in_part = ZERO
        shadow = ZERO
        shadow_lines = 0
        dearest_shadow = ZERO
        self.unreadable_lines = []
        # The dearest worst case of one call on record, on any day.
        dearest_call = ZERO
        self.failed_before_run = ZERO
        # The same by rest group (rest_group): what rests a group's models.
        self._failed_before_run_by_group: dict[str | None, Decimal] = {}
        # What failed parity draws booked today before this run, and whether
        # an earlier run stopped parity today (FAILED_DRAW_SHARE).
        self.failed_draws_before_run = ZERO
        self._parity_stopped_before_run = False
        # Per model: (when its last call today was recorded, whether it failed).
        last_call: dict[str, tuple[datetime, bool]] = {}
        started = self.clock()
        for path in self.read_paths:
            if not path.exists():
                continue
            try:
                # Bytes that are not UTF-8 spoil their own line only.
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as e:
                raise SpendRecordUnreadable(
                    f"{path} cannot be read, so today's spending is unknown. "
                    "Nothing more will be spent until it is fixed."
                ) from e
            # Per line that has a day or cannot be read: (line number, its day or None).
            days: list[tuple[int, str | None]] = []
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    day = record.get("utc_day")
                    booked = (
                        to_decimal(record.get("cap_basis_usd", "0")) if day == self.day else ZERO
                    )
                    event = record.get("event")
                    is_call = event == "model_call"
                    model = record.get("model")
                    web_search = record.get("web_search") is True
                    purpose = record.get("purpose")
                    failed = str(record.get("outcome") or "").startswith("failed")
                    worst_case = record.get("worst_case_usd")
                    recorded_at = record.get("recorded_at_utc")
                    mode = record.get("run_mode")
                    failed_draw = (
                        to_decimal(record.get("failed_draw_usd", "0"))
                        if day == self.day and event == DRAW_FAILED_EVENT
                        else ZERO
                    )
                    if not failed_draw.is_finite() or failed_draw < ZERO:
                        raise ValueError("A failed draw's money must be an amount, zero or more")
                except (json.JSONDecodeError, ValueError, TypeError, AttributeError, ArithmeticError):
                    days.append((line_number, None))
                    continue
                if event == SHADOW_CALL_EVENT:
                    # P2's shadow, on its own allowance: its day only.
                    shadow += booked
                    dearest_shadow = max(dearest_shadow, _amount_or_zero(worst_case))
                    if day == self.day:
                        shadow_lines += 1
                    if isinstance(day, str):
                        days.append((line_number, day))
                    continue
                total += booked
                self.failed_draws_before_run += failed_draw
                if day == self.day and event == PARITY_STOPPED_EVENT:
                    self._parity_stopped_before_run = True
                if not isinstance(mode, str) or is_side_run(mode) == self.is_side_run:
                    in_part += booked
                if isinstance(event, str) and event in _CALL_EVENTS:
                    dearest_call = max(dearest_call, _amount_or_zero(worst_case))
                if day == self.day and is_call:
                    if failed:
                        self.failed_before_run += booked
                        group = rest_group(purpose)
                        self._failed_before_run_by_group[group] = (
                            self._failed_before_run_by_group.get(group, ZERO) + booked
                        )
                    if isinstance(model, str):
                        key = _rest_name(f"{model}:online" if web_search else model, purpose)
                        # A time that cannot be read counts as now: the rest then lasts its whole length.
                        moment = _moment_or(recorded_at, started)
                        if key not in last_call or moment >= last_call[key][0]:
                            last_call[key] = (moment, failed)
                if isinstance(day, str):
                    days.append((line_number, day))
            for index, (line_number, day) in enumerate(days):
                if day is not None:
                    continue
                before = next((d for _, d in reversed(days[:index]) if d is not None), None)
                after = next((d for _, d in days[index + 1 :] if d is not None), None)
                could_be_today = (after is None or after >= self.day) and (
                    before is None or before <= self.day
                )
                self.unreadable_lines.append(
                    UnreadableLine(path=path.as_posix(), line=line_number, counted=could_be_today)
                )
        # The models whose last call today failed, and when (FAILED_CALL_SHARE).
        self._last_failed_at: dict[str, datetime] = {
            key: moment for key, (moment, failed) in last_call.items() if failed
        }
        # Known only now, with every log read: what each counted line counts as.
        self.unreadable_line_counts_as = max(UNREADABLE_LINE_COUNTS_AS_USD, dearest_call)
        counted = sum(1 for bad in self.unreadable_lines if bad.counted)
        lost = counted * self.unreadable_line_counts_as
        # What runs of this run's kind had booked today before this run.
        self.part_before_run = in_part + lost
        # P2's shadow today, on its own allowance: never counted above. Its
        # book counts each counted lost line too, at its own dearest call.
        self.shadow_lines_today = shadow_lines
        self.shadow_booked_today = shadow + counted * max(UNREADABLE_LINE_COUNTS_AS_USD, dearest_shadow)
        return total + lost

    def refresh_day(self) -> None:
        today = utc_day(self.clock())
        if today != self.day:
            self.day = today
            # A run still going at midnight takes the new day's cap, which an
            # end date (GLASS_EARTH_DAILY_CAP_UNTIL_UTC) can make different.
            self._set_day_limits()
            self.spent_before_run = self._read_spent_today()
            self.spent_this_run = ZERO
            self.failed_this_run = ZERO
            self._failed_this_run_by_group = {}
            # The quarter for failed draws is the new day's, and so is the stop.
            self.failed_draws_this_run = ZERO
            self._parity_stopped_this_run = False

    # ------------------------------------------------------------ totals

    @property
    def spent_today(self) -> Decimal:
        return self.spent_before_run + self.spent_this_run

    @property
    def part_spent_today(self) -> Decimal:
        """What runs of this run's kind have booked today (everything, with no split)."""
        return self.part_before_run + self.spent_this_run

    @property
    def part_cap(self) -> Decimal:
        """The most runs of this run's kind may book today (the cap, with no split)."""
        return self.cap - self.kept_for_other_runs

    @property
    def part_name(self) -> str:
        return SIDE_PART if self.is_side_run else FORECAST_PART

    @property
    def counted_today(self) -> Decimal:
        """
        What counts against today's cap for this run, and what every cap
        check uses: everything spent today or, when it is more, what runs of
        this run's kind have spent plus the whole of the part kept for the
        other kind, spent or not (SIDE_ALLOWANCE_ENV). So a call must fit in
        what is left of this run's part and in what is left of the cap. With
        no split it is spent_today.
        """
        return max(self.spent_today, self.part_spent_today + self.kept_for_other_runs)

    @property
    def failed_today(self) -> Decimal:
        """What failed calls have booked against today's cap."""
        return self.failed_before_run + self.failed_this_run

    def failed_today_in(self, purpose: str | None = None) -> Decimal:
        """
        What the failed calls of this purpose's rest group (rest_group) have
        booked against today's cap: for a purpose in RESTED_APART its own
        failed calls, for any other purpose every failed call outside
        RESTED_APART. This is what rests the group's models (rest_state).
        """
        group = rest_group(purpose)
        return self._failed_before_run_by_group.get(group, ZERO) + self._failed_this_run_by_group.get(group, ZERO)

    @property
    def failed_call_allowance(self) -> Decimal:
        """What failed calls may book of today's cap before a failing model is rested (FAILED_CALL_SHARE)."""
        return self.cap * FAILED_CALL_SHARE

    @property
    def failed_call_limit(self) -> Decimal:
        """What failed calls may book of today's cap before a failing model is rested for the day."""
        return self.cap * FAILED_CALL_LIMIT_SHARE

    def is_failing(self, model: str, purpose: str | None = None) -> bool:
        """Whether this model's last call today failed (for a purpose that rests apart: its last such call)."""
        return rest_key(model, purpose) in self._last_failed_at

    def rest_state(self, model: str, purpose: str | None = None) -> str | None:
        """
        None when this model may be called. RESTED_FOR_NOW when a call to it
        would be refused and it gets one call again REST_MINUTES after its
        last failed call; RESTED_FOR_THE_DAY when it is refused until the
        next UTC day (see FAILED_CALL_SHARE). A call goes by the calls
        outside RESTED_APART and by what their failed calls have booked
        (failed_today_in).

        A call for a purpose in RESTED_APART (a parity draw, its parsing
        included) is never rested: what failed draws may book is held to
        its own quarter of the cap before each draw starts, and past it
        parity stops for the day (FAILED_DRAW_SHARE, Alex's ruling 8 of 21
        Dec 2026, in place of the draws' own rest of his ruling 33).
        """
        if rest_group(purpose) is not None:
            return None
        return self.rest_state_by_share(model, purpose)

    def rest_state_by_share(self, model: str, purpose: str | None = None) -> str | None:
        """
        rest_state by the two shares alone (FAILED_CALL_SHARE), for a call
        of any purpose: a purpose in RESTED_APART goes by its own calls to
        the model and by what its own failed calls have booked. The bot's
        own meter asks this for calls outside RESTED_APART only. The parity
        measurement asks it for its draws as well, as its stop for a model
        that is down (scripts/parity_measure.py).
        """
        key = rest_key(model, purpose)
        failed_at = self._last_failed_at.get(key)
        failed = self.failed_today_in(purpose)
        if failed_at is None or failed < self.failed_call_allowance:
            return None
        if failed >= self.failed_call_limit:
            return RESTED_FOR_THE_DAY
        rested_long_enough = self.clock() - failed_at >= timedelta(minutes=REST_MINUTES)
        if rested_long_enough and not self._calls_in_flight.get(key):
            return None
        return RESTED_FOR_NOW

    def is_rested(self, model: str, purpose: str | None = None) -> bool:
        """Whether a call to this model (for this purpose) would be refused as rested."""
        return self.rest_state(model, purpose) is not None

    # ------------------------------------------------------------ parity's failed draws

    @property
    def failed_draws_today(self) -> Decimal:
        """What failed parity draws have booked against today's cap, their parsing included (FAILED_DRAW_SHARE)."""
        with self._lock:
            # A run still going at midnight UTC counts the new day's.
            self.refresh_day()
            return self.failed_draws_before_run + self.failed_draws_this_run

    @property
    def failed_draw_allowance(self) -> Decimal:
        """What failed parity draws may book of today's cap: a quarter of it (FAILED_DRAW_SHARE)."""
        return self.cap * FAILED_DRAW_SHARE

    @property
    def draws_running(self) -> Decimal:
        """The worst cases of the parity draws now running in this run, summed."""
        return self._draws_open

    def parity_stopped(self, worst_case: Decimal | None = None, tag: QuestionTag | None = None) -> bool:
        """
        Whether parity is stopped for the rest of the UTC day
        (FAILED_DRAW_SHARE). Given a draw's worst case, that draw is checked
        first: when failed draws have booked so much today that it could
        not start even with no draw running, parity stops now, and the
        spend log gets the line that stops it for later runs too. `tag`
        names the question the draw was for, when the caller is not inside
        that question's own calls.
        """
        with self._lock:
            self.refresh_day()
            if self._parity_stopped_before_run or self._parity_stopped_this_run:
                return True
            if worst_case is None or self.failed_draws_today + worst_case <= self.failed_draw_allowance:
                return False
            self._parity_stopped_this_run = True
            tag = tag if tag is not None else current_question.get()
            self._append(
                {
                    "event": PARITY_STOPPED_EVENT,
                    "question_id": tag.question_id if tag else None,
                    "post_id": tag.post_id if tag else None,
                    # The draw that could not start, and what it was checked against.
                    "worst_case_usd": money_text(worst_case),
                    "failed_draws_usd": money_text(self.failed_draws_today),
                    "failed_draw_allowance_usd": money_text(self.failed_draw_allowance),
                    "cap_basis_usd": "0",
                }
            )
            return True

    def open_draw(self, worst_case: Decimal) -> DrawSlot | None:
        """
        The check before a parity draw starts (FAILED_DRAW_SHARE). A slot
        when what failed draws have booked today, the worst cases of the
        draws now running and this draw's worst case fit in the quarter of
        the cap; the draw then counts at its worst case until close_draw.
        Otherwise None: either parity is stopped for the day
        (parity_stopped() says so), or the draws now running are in the way
        and one that ends may leave room.
        """
        if not isinstance(worst_case, Decimal):
            raise TypeError("Money must be Decimal")
        with self._lock:
            if self.parity_stopped(worst_case):
                return None
            if self.failed_draws_today + self._draws_open + worst_case > self.failed_draw_allowance:
                return None
            self._draws_open += worst_case
            return DrawSlot(worst_case=worst_case, tag=current_question.get())

    def widen_draw(self, slot: DrawSlot, next_worst: Decimal) -> bool:
        """
        The check before a running draw makes one more call it had not counted
        (a numeric draw's re-ask, parity.Gate.start_reask): what the draw has
        booked and this call's worst case are its worst case from now on, when
        that still fits in the quarter of the cap (open_draw). False, and the
        slot is as it was, when it does not fit.
        """
        if not isinstance(next_worst, Decimal):
            raise TypeError("Money must be Decimal")
        with self._lock:
            if slot.closed or self.parity_stopped():
                return False
            more = max(ZERO, slot.booked + next_worst - slot.worst_case)
            if self.failed_draws_today + self._draws_open + more > self.failed_draw_allowance:
                return False
            slot.worst_case += more
            self._draws_open += more
            return True

    def close_draw(
        self, slot: DrawSlot, *, failed: bool, number: int | None = None, error_type: str | None = None
    ) -> None:
        """
        A parity draw has ended. A failed draw's bookings, its parsing
        included, count toward the quarter from now on (FAILED_DRAW_SHARE),
        and the spend log gets a line so that later runs count them too. A
        draw that booked nothing (refused before its call) leaves no line.
        Closing a slot again does nothing.
        """
        with self._lock:
            if slot.closed:
                return
            slot.closed = True
            self._draws_open = max(ZERO, self._draws_open - slot.worst_case)
            if not failed or slot.booked <= ZERO:
                return
            self.refresh_day()
            self.failed_draws_this_run += slot.booked
            self._append(
                {
                    "event": DRAW_FAILED_EVENT,
                    "question_id": slot.tag.question_id if slot.tag else None,
                    "post_id": slot.tag.post_id if slot.tag else None,
                    "draw": number,
                    # The exception's type only: its message can hold model output.
                    "error_type": error_type,
                    "failed_draw_usd": money_text(slot.booked),
                    "worst_case_usd": money_text(slot.worst_case),
                    "failed_draws_usd": money_text(self.failed_draws_today),
                    "failed_draw_allowance_usd": money_text(self.failed_draw_allowance),
                    "cap_basis_usd": "0",
                }
            )

    def remaining(self) -> Decimal:
        return self.cap - self.counted_today - self.in_flight

    @property
    def over_cap_allowance(self) -> Decimal:
        """
        How far past the cap a call made now may go: the allowance of the
        question it is made for (by its tag), or of the one question running.
        Zero when no question is running.
        """
        hold = self._holds.get(self._hold_key_for_call())
        return hold.allowance if hold is not None else ZERO

    @property
    def held(self) -> Decimal:
        """What running questions hold back from others: their worst cases not yet booked or sent."""
        return sum((hold.blocks for hold in self._holds.values()), ZERO)

    @property
    def committed(self) -> Decimal:
        """
        What the cap check before a question counts: what counts today, what
        is in flight, and what the questions already running hold. With no
        question running it is counted_today plus in_flight, as before.
        """
        return self.counted_today + self.in_flight + self.held

    def questions_running(self) -> int:
        return len(self._holds)

    def _hold_key_for_call(self) -> Any:
        """The hold a call draws on: its question's, or the only one running."""
        tag = current_question.get()
        if tag is not None and _tag_key(tag) in self._holds:
            return _tag_key(tag)
        if len(self._holds) == 1:
            return next(iter(self._holds))
        return None

    def can_afford(self, amount: Decimal, keep_free: Decimal = ZERO) -> bool:
        self.refresh_day()
        return self.counted_today + self.in_flight + amount + keep_free <= self.cap

    def _spent_text(self) -> str:
        """What is spent of what this run may spend today, for a refusal."""
        text = (
            f"US${money_display(self.spent_today)} of the "
            f"US${money_display(self.cap)} daily cap is already spent"
        )
        if self.side_allowance is None:
            return text
        return (
            f"{text}, and US${money_display(self.part_spent_today)} of the "
            f"US${money_display(self.part_cap)} of it that {self.part_name} may spend "
            f"({SIDE_ALLOWANCE_ENV})"
        )

    def question_cost(self, question_id: int | None) -> QuestionCost:
        return self.by_question.setdefault(question_id, QuestionCost())

    @contextmanager
    def one_batch_at_a_time(self) -> Iterator[None]:
        """
        Held while a batch of questions is forecast against this meter.

        The cap check before a question counts what is spent, in flight and
        held by the questions of this batch (one at a time, or side by side
        with each holding its worst case: question_running). This refuses a
        second batch that would run alongside one already running (from the
        same bot or another bot sharing this meter) before it spends anything.
        """
        if self._batch_running:
            raise OverlappingBatchRefused(
                "Another batch of questions is already being forecast against this daily cap. "
                "Questions run one at a time so that each cap check sees everything spent "
                "before it; start this batch after the other one has finished."
            )
        self._batch_running = True
        try:
            yield
        finally:
            self._batch_running = False

    @contextmanager
    def question_running(
        self, *, reservation: Decimal, worst_case: Decimal, whole: bool = False
    ) -> Iterator[Decimal]:
        """
        Held while a question that the route let start is forecast; yields
        the question's allowance.

        A question starts when its reservation fits in what is left of the
        cap, and the reservation can be less than the question's calculated
        worst case. A question started near the cap could then have a later
        call refused (its forecast, after its research is paid for). So while
        it runs, its calls may take the day's spending up to the cap plus
        max(0, worst_case - reservation). When it ends, the allowance is gone:
        a call outside a question is checked against the cap alone, and no
        new question can start once the cap is passed.

        With several questions at once (max_questions_at_once above 1), every
        other question counts a running one at its whole worst case. A
        question started whole (whole=True: its worst case fitted in what was
        left) holds that worst case and has no allowance; one started on its
        reservation alone runs with nothing beside it (main.py waits for
        that), so the most the day can reach is the cap plus one question's
        allowance, as with one at a time.
        """
        for amount in (reservation, worst_case):
            if not isinstance(amount, Decimal):
                raise TypeError("Money must be Decimal")
        with self._lock:
            if len(self._holds) >= self.max_questions_at_once:
                if self.max_questions_at_once == 1:
                    raise RuntimeError("Questions run one at a time against the daily cap")
                raise RuntimeError(f"At most {self.max_questions_at_once} questions run at once against the daily cap")
            # Keyed by the question's tag (main.py sets it first); a question
            # without one gets a key of its own.
            tag = current_question.get()
            key: Any = _tag_key(tag) if tag is not None and _tag_key(tag) not in self._holds else object()
            if whole and self.max_questions_at_once > 1:
                hold = QuestionHold(reservation=worst_case, allowance=ZERO, worst_case=worst_case)
            else:
                hold = QuestionHold(
                    reservation=reservation,
                    allowance=max(ZERO, worst_case - reservation),
                    worst_case=max(worst_case, reservation),
                )
            self._holds[key] = hold
        try:
            yield hold.allowance
        finally:
            with self._lock:
                self._holds.pop(key, None)

    # ------------------------------------------------------------ calls

    def ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> Decimal:
        """
        Refuses (SpendCapReached) a call whose worst case could take the day's
        spending past the cap or, while a question runs, past the cap plus
        that question's allowance. Returns the allowance a call needed: zero
        for a call that fits within the cap. A call to a rested model is
        refused first (ModelRested), whatever room the cap has.
        """
        with self._lock:
            return self._ensure_affordable(amount, model, purpose)

    def _ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> Decimal:
        self.refresh_day()
        rest = self.rest_state(model, purpose)
        if rest is not None:
            self._record_rest(amount, model, purpose, rest)
            until = (
                "until the next UTC day"
                if rest == RESTED_FOR_THE_DAY
                else f"until {REST_MINUTES} minutes after that call"
            )
            raise ModelRested(
                f"Refused a {purpose} call to {rest_key(model, purpose)}: its last call today failed, and "
                f"{_failed_calls_text(purpose)} have booked US${money_display(self.failed_today_in(purpose))} "
                f"of today's US${money_display(self.cap)} cap. It is rested {until}."
            )
        if self.max_questions_at_once <= 1:
            # One question at a time: the check as it always was.
            if self.can_afford(amount):
                return ZERO
            allowance = self.over_cap_allowance
            if allowance > ZERO and self.counted_today + self.in_flight + amount <= self.cap + allowance:
                return allowance
        else:
            # Several at once: the other running questions count at their
            # worst case, and a call first draws on its own question's hold.
            key = self._hold_key_for_call()
            own = self._holds.get(key)
            others = sum((h.blocks for k, h in self._holds.items() if k != key), ZERO)
            need = max(amount, own.outstanding) if own is not None else amount
            total = self.counted_today + self.in_flight + others + need
            if total <= self.cap:
                return ZERO
            allowance = own.allowance if own is not None else ZERO
            if allowance > ZERO and total <= self.cap + allowance:
                return allowance
        self._record_refusal(amount, model, purpose)
        past = (
            f" This question may go up to US${money_display(allowance)} past the cap, "
            "and this call could go further."
            if allowance > ZERO
            else ""
        )
        raise SpendCapReached(
            f"Refused a {purpose} call to {price_key(model)}: it could cost up to "
            f"US${money_display(amount)}, and {self._spent_text()}.{past}"
        )

    def reserve_call(self, amount: Decimal, model: str, purpose: str) -> Reservation:
        with self._lock:
            allowance = self._ensure_affordable(amount, model, purpose)
            self.in_flight += amount
            key = rest_key(model, purpose)
            self._calls_in_flight[key] = self._calls_in_flight.get(key, 0) + 1
            hold_key = self._hold_key_for_call()
            hold = self._holds.get(hold_key)
            if hold is not None:
                hold.in_flight += amount
            return Reservation(
                amount=amount,
                model=model,
                purpose=purpose,
                tag=current_question.get(),
                over_cap_allowance=allowance,
                hold_key=hold_key if hold is not None else None,
                draw=current_draw.get(),
            )

    def settle(self, reservation: Reservation, usage: CallUsage) -> Decimal | None:
        cost, source = cost_of_call(reservation.model, usage)
        self._finish(reservation, cost, source, outcome="ok", usage=usage)
        return cost

    def settle_failed(self, reservation: Reservation, error_type: str) -> None:
        self._finish(
            reservation,
            None,
            "unknown",
            outcome=f"failed ({error_type})",
            usage=CallUsage(None, None, None, None),
        )

    def settle_at_price(self, reservation: Reservation, cost: Decimal, *, outcome: str = "ok") -> None:
        """
        Books a call at a set price, not by tokens: an AskNews search
        (asknews_source.py). Its outcome is "ok" or "no result (...)", never
        "failed": a search that gives nothing is booked at its price and is no
        failed model call, so it never rests the source for later questions.
        """
        if not isinstance(cost, Decimal) or not cost.is_finite() or cost < ZERO:
            raise ValueError("A set price must be a Decimal amount, zero or more")
        if outcome.startswith("failed"):
            raise ValueError("A call booked at a set price is never booked as failed")
        self._finish(reservation, cost, "fixed_price", outcome=outcome, usage=CallUsage(None, None, None, None))

    def _finish(
        self,
        reservation: Reservation,
        cost: Decimal | None,
        source: str,
        *,
        outcome: str,
        usage: CallUsage,
    ) -> None:
        with self._lock:
            self._finish_locked(reservation, cost, source, outcome=outcome, usage=usage)

    def _finish_locked(
        self,
        reservation: Reservation,
        cost: Decimal | None,
        source: str,
        *,
        outcome: str,
        usage: CallUsage,
    ) -> None:
        self.in_flight -= reservation.amount
        cap_basis = cost if cost is not None else reservation.amount
        hold = self._holds.get(reservation.hold_key) if reservation.hold_key is not None else None
        if hold is not None:
            hold.in_flight -= reservation.amount
            hold.booked += cap_basis
        self.spent_this_run += cap_basis
        if reservation.draw is not None:
            # A parity draw's call: what the draw has booked (FAILED_DRAW_SHARE).
            reservation.draw.booked += cap_basis
        tag = reservation.tag
        question_id = tag.question_id if tag else None
        totals = self.question_cost(question_id)
        totals.calls += 1
        totals.cap_basis += cap_basis
        key = price_key(reservation.model)
        # For FAILED_CALL_SHARE: what failed calls have booked, in all and by
        # rest group, and whether this model's last call failed.
        rested_as = rest_key(reservation.model, reservation.purpose)
        self._calls_in_flight[rested_as] = max(0, self._calls_in_flight.get(rested_as, 0) - 1)
        if outcome.startswith("failed"):
            self.failed_this_run += cap_basis
            group = rest_group(reservation.purpose)
            self._failed_this_run_by_group[group] = self._failed_this_run_by_group.get(group, ZERO) + cap_basis
            self._last_failed_at[rested_as] = self.clock()
        else:
            self._last_failed_at.pop(rested_as, None)
        if cost is None:
            totals.unknown_calls += 1
        else:
            totals.known += cost
            totals.by_model[key] = totals.by_model.get(key, ZERO) + cost
        record: dict[str, Any] = {
            "event": "model_call",
            "question_id": question_id,
            "post_id": tag.post_id if tag else None,
            "purpose": reservation.purpose,
            "model": key,
            "web_search": is_web_search_model(reservation.model),
            "outcome": outcome,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_prompt_tokens": usage.cached_prompt_tokens,
            "cost_usd": money_text(cost) if cost is not None else UNKNOWN,
            "cost_source": source,
            "worst_case_usd": money_text(reservation.amount),
            "cap_basis_usd": money_text(cap_basis),
        }
        if reservation.over_cap_allowance > ZERO:
            # The call fitted only under its question's allowance past the cap.
            record["over_cap_allowance_usd"] = money_text(reservation.over_cap_allowance)
        self._append(record)

    def _record_refusal(self, amount: Decimal, model: str, purpose: str) -> None:
        tag = current_question.get()
        self._append(
            {
                "event": "call_refused",
                "question_id": tag.question_id if tag else None,
                "post_id": tag.post_id if tag else None,
                "purpose": purpose,
                "model": price_key(model),
                "worst_case_usd": money_text(amount),
                "cap_basis_usd": "0",
            }
        )

    def _record_rest(self, amount: Decimal, model: str, purpose: str, rest: str) -> None:
        tag = current_question.get()
        rested_as = rest_key(model, purpose)
        if self.rested.get(rested_as) != RESTED_FOR_THE_DAY:
            self.rested[rested_as] = rest
        self._append(
            {
                "event": "call_rested",
                "question_id": tag.question_id if tag else None,
                "post_id": tag.post_id if tag else None,
                "purpose": purpose,
                "model": price_key(model),
                "web_search": is_web_search_model(model),
                "rested": rest,
                "worst_case_usd": money_text(amount),
                "cap_basis_usd": "0",
            }
        )

    def record_skip(
        self, tag: QuestionTag, reason: str, reservation: Decimal, worst_case: Decimal
    ) -> None:
        record = {
            "event": "question_skipped",
            "question_id": tag.question_id,
            "post_id": tag.post_id,
            "url": tag.url,
            "reason": reason,
            # What the question needed left of the cap to start, which did not fit.
            "reservation_usd": money_text(reservation),
            # Its calculated worst case, for information.
            "worst_case_usd": money_text(worst_case),
            "cap_basis_usd": "0",
        }
        self.skips.append(record)
        self._append(record)

    def _append(self, fields: dict[str, Any]) -> None:
        run_url = github_run_url()
        moment = self.clock()
        record = {
            "spend_version": SPEND_VERSION,
            "recorded_at_utc": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "utc_day": utc_day(moment),
            "run_mode": self.run_mode,
            "dry_run": self.dry_run,
            **fields,
            "daily_cap_usd": money_text(self.cap),
            # With the cap split in two: the part runs of this kind may book.
            **({} if self.side_allowance is None else {"part_cap_usd": money_text(self.part_cap)}),
            "prices_retrieved_at_utc": PRICES_RETRIEVED_AT_UTC,
            "code_commit": os.getenv("GITHUB_SHA"),
            "run_url": run_url,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=True) + "\n")

    # ------------------------------------------------------------ summary

    def summary_line(self) -> str:
        text = (
            f"Spend (UTC day {self.day}): US${money_display(self.spent_today)} of the "
            f"US${money_display(self.cap)} daily cap, US${money_display(self.spent_this_run)} in this run; "
            f"{len(self.skips)} question(s) skipped by the cap."
        )
        if self.side_allowance is None:
            return text
        return (
            f"{text} Of the cap, {self.part_name} may spend US${money_display(self.part_cap)} a day "
            f"and have spent US${money_display(self.part_spent_today)}."
        )

    def part_note(self) -> str:
        """For a skip's reason: whose part of the cap ran out. Empty with no split."""
        if self.side_allowance is None:
            return ""
        return (
            f" (left of the US${money_display(self.part_cap)} a day that {self.part_name} "
            f"may spend, {SIDE_ALLOWANCE_ENV})"
        )

    def describe_split(self) -> str:
        """The cap's two parts, in one line for the run log."""
        if self.side_allowance is None:
            return f"The daily cap is one total for every run ({SIDE_ALLOWANCE_ENV} is off)."
        side_part = self.part_cap if self.is_side_run else self.kept_for_other_runs
        return (
            f"The daily cap is split so that runs going at the same time cannot pass it: "
            f"forecast runs may spend US${money_display(self.cap - side_part)} of it a UTC day, and "
            f"side runs (learning loop, test bot, Cup) US${money_display(side_part)} "
            f"({SIDE_ALLOWANCE_ENV}). This is one of the {self.part_name}."
            + (" A side run keeps no reserve for high-value questions." if self.is_side_run else "")
        )


class ShadowAllowanceReached(SpendCapReached):
    """A call of P2's shadow was refused before it was made: its allowance for the UTC day could not hold it."""


class ShadowAllowance:
    """
    P2's shadow book (main.py, GLASS_EARTH_P2_NUMERIC=shadow): an allowance of
    its own, in US dollars a UTC day (SHADOW_ALLOWANCE_ENV), apart from the
    daily cap. It never books on the daily cap or either of its parts, and
    the daily cap's meter never counts its calls: each is one spend line with
    the event SHADOW_CALL_EVENT.

    It keeps the daily cap's own rules for its own money. Today's shadow lines
    are read from the spend logs when it is made and when the UTC day turns,
    so earlier runs of the day count and yesterday's do not. Each call's
    worst case is reserved before it is made, under a lock, so calls made at
    the same time cannot pass the allowance together. A call that fails or is
    cut off is booked at its worst case, and a line that cannot be read and
    could be today's counts as the dearest shadow call on record, at least
    UNREADABLE_LINE_COUNTS_AS_USD (placed as SpendMeter places it). A call it
    refuses (ShadowAllowanceReached) writes no line and spends nothing. It
    rests no model and holds no question: those are the daily cap's.
    MeteredLlm uses it as it uses the meter (ensure_affordable, reserve_call,
    settle and settle_failed).

    If a log cannot be read when the UTC day turns during the run, the new
    day's spending is unknown (self.day_unknown): the book keeps the totals
    it has, which err high, refuses every later call, and never raises for
    it, so a call already made still writes its line and keeps its own
    answer or error, and the run's lines are still said.
    """

    def __init__(
        self,
        *,
        allowance: Decimal,
        log_path: Path,
        read_paths: Iterable[Path],
        run_mode: str,
        dry_run: bool,
        clock: Callable[[], datetime] = _now,
    ) -> None:
        if isinstance(allowance, bool) or not isinstance(allowance, Decimal):
            raise TypeError("The shadow allowance must be Decimal")
        if not allowance.is_finite() or allowance < ZERO:
            raise ValueError("The shadow allowance must be a finite amount, zero or more")
        self.allowance = allowance
        self.log_path = log_path
        self.read_paths = list(dict.fromkeys([*read_paths, log_path]))
        self.run_mode = run_mode
        self.dry_run = dry_run
        self.clock = clock
        self.day = utc_day(clock())
        self.in_flight = ZERO
        # What this run has booked on self.day, and in all (a run can cross midnight).
        self.spent_this_run = ZERO
        self.booked_this_run = ZERO
        # This run's calls: booked (made, failed or cut off) and refused.
        self.calls = 0
        self.refused = 0
        # Why today's spending is unknown (a log could not be read when the UTC day turned), or None.
        self.day_unknown: str | None = None
        self._lock = threading.RLock()
        self.spent_before_run = self._read_spent_today()

    # ------------------------------------------------------------ reading

    def _read_spent_today(self) -> Decimal:
        """
        What P2's shadow has booked today in the spend logs: its lines'
        cap_basis_usd, plus each line that cannot be read and could be
        today's, as the dearest shadow call on record (at least
        UNREADABLE_LINE_COUNTS_AS_USD). A line is read and placed exactly as
        SpendMeter._read_spent_today reads it, so the two count the same
        lines as unreadable. A file that cannot be read at all raises
        SpendRecordUnreadable.
        """
        total = ZERO
        dearest = ZERO
        self.unreadable_lines: list[UnreadableLine] = []
        for path in self.read_paths:
            if not path.exists():
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as e:
                raise SpendRecordUnreadable(
                    f"{path} cannot be read, so what P2's shadow spent today is unknown."
                ) from e
            days: list[tuple[int, str | None]] = []
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    day = record.get("utc_day")
                    booked = to_decimal(record.get("cap_basis_usd", "0")) if day == self.day else ZERO
                    event = record.get("event")
                    worst_case = record.get("worst_case_usd")
                except (json.JSONDecodeError, ValueError, TypeError, AttributeError, ArithmeticError):
                    days.append((line_number, None))
                    continue
                if event == SHADOW_CALL_EVENT:
                    total += booked
                    dearest = max(dearest, _amount_or_zero(worst_case))
                if isinstance(day, str):
                    days.append((line_number, day))
            for index, (line_number, day) in enumerate(days):
                if day is not None:
                    continue
                before = next((d for _, d in reversed(days[:index]) if d is not None), None)
                after = next((d for _, d in days[index + 1 :] if d is not None), None)
                could_be_today = (after is None or after >= self.day) and (
                    before is None or before <= self.day
                )
                self.unreadable_lines.append(
                    UnreadableLine(path=path.as_posix(), line=line_number, counted=could_be_today)
                )
        self.unreadable_line_counts_as = max(UNREADABLE_LINE_COUNTS_AS_USD, dearest)
        counted = sum(1 for bad in self.unreadable_lines if bad.counted)
        return total + counted * self.unreadable_line_counts_as

    def refresh_day(self) -> None:
        """
        At the UTC day's turn, the new day's shadow lines are read. If a log
        cannot be read then, the totals stay as they are (they err high),
        self.day_unknown says why, and every later call is refused; this
        never raises.
        """
        today = utc_day(self.clock())
        if today != self.day:
            self.day = today
            try:
                spent_before_run = self._read_spent_today()
            except SpendRecordUnreadable as error:
                self.day_unknown = str(error)
                logger.warning(f"P2 shadow: {error} It calls nothing more in this run.")
                return
            self.spent_before_run = spent_before_run
            self.spent_this_run = ZERO

    # ------------------------------------------------------------ totals

    @property
    def spent_today(self) -> Decimal:
        return self.spent_before_run + self.spent_this_run

    def remaining(self) -> Decimal:
        """What is left of today's allowance, after what is booked and what is in flight (none when unknown)."""
        with self._lock:
            self.refresh_day()
            if self.day_unknown is not None:
                return ZERO
            return self.allowance - self.spent_today - self.in_flight

    def can_hold(self, amount: Decimal) -> bool:
        """Whether today's allowance has room for this much more, now (nothing is reserved)."""
        return amount <= self.remaining()

    # ------------------------------------------------------------ calls

    def ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> Decimal:
        """Refuses (ShadowAllowanceReached) a call whose worst case today's allowance cannot hold."""
        with self._lock:
            self._ensure_affordable(amount, model, purpose)
            return ZERO

    def _ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> None:
        self.refresh_day()
        if self.day_unknown is not None:
            self.refused += 1
            raise ShadowAllowanceReached(
                f"Refused a {purpose} call to {price_key(model)}: {self.day_unknown} P2's shadow calls nothing "
                f"more in this run ({SHADOW_ALLOWANCE_ENV})."
            )
        if self.spent_today + self.in_flight + amount <= self.allowance:
            return
        self.refused += 1
        raise ShadowAllowanceReached(
            f"Refused a {purpose} call to {price_key(model)}: it could cost up to US${money_display(amount)}, "
            f"and US${money_display(self.spent_today)} of P2's shadow allowance of "
            f"US${money_display(self.allowance)} a UTC day is already spent, US${money_display(self.in_flight)} "
            f"more in flight ({SHADOW_ALLOWANCE_ENV})."
        )

    def reserve_call(self, amount: Decimal, model: str, purpose: str) -> Reservation:
        with self._lock:
            self._ensure_affordable(amount, model, purpose)
            self.in_flight += amount
            return Reservation(amount=amount, model=model, purpose=purpose, tag=current_question.get())

    def settle(self, reservation: Reservation, usage: CallUsage) -> Decimal | None:
        cost, source = cost_of_call(reservation.model, usage)
        self._finish(reservation, cost, source, outcome="ok", usage=usage)
        return cost

    def settle_failed(self, reservation: Reservation, error_type: str) -> None:
        self._finish(
            reservation,
            None,
            "unknown",
            outcome=f"failed ({error_type})",
            usage=CallUsage(None, None, None, None),
        )

    def _finish(
        self,
        reservation: Reservation,
        cost: Decimal | None,
        source: str,
        *,
        outcome: str,
        usage: CallUsage,
    ) -> None:
        with self._lock:
            # A call still going at midnight UTC books on the day it ends.
            self.refresh_day()
            self.in_flight -= reservation.amount
            cap_basis = cost if cost is not None else reservation.amount
            self.spent_this_run += cap_basis
            self.booked_this_run += cap_basis
            self.calls += 1
            tag = reservation.tag
            self._append(
                {
                    "event": SHADOW_CALL_EVENT,
                    "question_id": tag.question_id if tag else None,
                    "post_id": tag.post_id if tag else None,
                    "purpose": reservation.purpose,
                    "model": price_key(reservation.model),
                    "web_search": is_web_search_model(reservation.model),
                    "outcome": outcome,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "cached_prompt_tokens": usage.cached_prompt_tokens,
                    "cost_usd": money_text(cost) if cost is not None else UNKNOWN,
                    "cost_source": source,
                    "worst_case_usd": money_text(reservation.amount),
                    "cap_basis_usd": money_text(cap_basis),
                }
            )

    def _append(self, fields: dict[str, Any]) -> None:
        moment = self.clock()
        record = {
            "spend_version": SPEND_VERSION,
            "recorded_at_utc": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "utc_day": utc_day(moment),
            "run_mode": self.run_mode,
            "dry_run": self.dry_run,
            **fields,
            # Its own allowance, never the daily cap or a part of it.
            "p2_shadow_allowance_usd": money_text(self.allowance),
            "prices_retrieved_at_utc": PRICES_RETRIEVED_AT_UTC,
            "code_commit": os.getenv("GITHUB_SHA"),
            "run_url": github_run_url(),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=True) + "\n")

    # ------------------------------------------------------------ summary

    def day_line(self, *, before_pass: bool = False) -> str:
        """
        Today's shadow spending against its allowance, for the run log; before_pass when the run's shadow pass
        is still to come (main.run, at the end of the run's live work).
        """
        with self._lock:
            self.refresh_day()
            if self.day_unknown is not None:
                return f"P2 shadow ({SHADOW_ALLOWANCE_ENV}): {self.day_unknown} It calls nothing more in this run."
            return shadow_day_text(self.spent_today, self.allowance, before_pass=before_pass)


def shadow_day_text(spent: Decimal, allowance: Decimal | None = None, *, before_pass: bool = False) -> str:
    """
    P2's shadow part of a UTC day, said beside the daily cap's line: with its
    allowance when it is known (the switch at shadow), else what its lines
    booked today. before_pass: said before the run's shadow pass, whose own
    line gives the day's total after it.
    """
    if allowance is None:
        return (
            f"P2 shadow ({SHADOW_CALL_EVENT} lines): US${money_display(spent)} spent today on its own "
            f"allowance ({SHADOW_ALLOWANCE_ENV}), apart from the daily cap above."
        )
    when = " before this run's pass" if before_pass else ""
    return (
        f"P2 shadow ({SHADOW_ALLOWANCE_ENV}): US${money_display(spent)} of its US${money_display(allowance)} "
        f"allowance spent today{when}, apart from the daily cap above."
    )


def live_forecast_run_spent_between(paths: Iterable[Path], start: datetime, end: datetime) -> bool:
    """
    Whether a live forecast run (run mode "tournament", not a dry run) wrote a
    spend line from start up to just before end (its recorded_at_utc), P2's
    shadow lines (SHADOW_CALL_EVENT) left out: they are not live work. main.py
    skips P2's shadow pass after a run that spent just before this one began.
    A line that cannot be read is skipped; a file that cannot be read counts
    as such a line, so the pass is skipped.
    """
    for path in paths:
        try:
            if not path.exists():
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return True
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if record.get("event") == SHADOW_CALL_EVENT or record.get("run_mode") != "tournament":
                    continue
                if record.get("dry_run") is not False:
                    continue
                at = datetime.strptime(record["recorded_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except (json.JSONDecodeError, KeyError, ValueError, TypeError, AttributeError):
                continue
            if start <= at < end:
                return True
    return False


def github_run_url() -> str | None:
    """The page of the GitHub Actions run, when running there."""
    server = os.getenv("GITHUB_SERVER_URL")
    repository = os.getenv("GITHUB_REPOSITORY")
    run_id = os.getenv("GITHUB_RUN_ID")
    if server and repository and run_id:
        return f"{server}/{repository}/actions/runs/{run_id}"
    return None


def spend_log_paths(github_actions: bool | None = None) -> tuple[Path, list[Path]]:
    """(the log this run writes, the logs it reads)."""
    if github_actions is None:
        github_actions = os.getenv("GITHUB_ACTIONS") == "true"
    if github_actions:
        return SPEND_LOG_PATH, [SPEND_LOG_PATH]
    return LOCAL_SPEND_LOG_PATH, [SPEND_LOG_PATH, LOCAL_SPEND_LOG_PATH]


# ---------------------------------------------------------------- the shadow (A1)
#
# The research loop runs in shadow (agent_loop.py, shadow.py): after the live
# path has posted on a question, the loop forecasts it too and seals what it
# found. It posts nothing. It books against its own spend log and its own
# caps (ShadowSpendMeter below, and the shadow caps further down), never
# against forecasts/spend.jsonl or the live daily cap. Everything here is new
# and nothing above calls it.

# The shadow section's own imports, here so nothing above changes.
import functools  # noqa: E402
import unicodedata  # noqa: E402
from collections.abc import Sequence  # noqa: E402

# The run mode on every shadow spend line. It is not a forecast run mode, so
# a shadow line can never count as a live run's spending.
SHADOW_RUN_MODE = "shadow"
# (rule) A five-minute prompt-cache write costs 1.25 times the input price
# (Anthropic's pricing; OpenRouter passes it on). The shadow's worst case
# counts every prompt token at that price, so a call is covered whatever the
# cache does.
CACHE_WRITE_SHARE = Decimal("1.25")
# (rule) PT-A: the loop may spend at most US$1.50 on a question.
SHADOW_QUESTION_CAP_USD = Decimal("1.50")


class QuestionCapReached(SpendCapReached):
    """A shadow call was refused: no question was running, or it could take its question past the question cap."""


def worst_case_cached_call_cost(
    model: str,
    prompt_tokens: int,
    max_output_tokens: int,
    max_searches: int = 0,
) -> Decimal:
    """
    The most one call can cost when every prompt token may be a cache write:
    the prompt at CACHE_WRITE_SHARE times the input price, every output
    token, every search. Never less than worst_case_call_cost.
    """
    price = price_for(model)
    prompt_price, completion_price = price.per_token(prompt_tokens)
    cost = (
        Decimal(prompt_tokens) * prompt_price * CACHE_WRITE_SHARE
        + Decimal(max_output_tokens) * completion_price
    )
    if max_searches:
        cost += Decimal(max_searches) * price.web_search
    return cost


# ------------------------------------------------------------------ the shadow's input bound
#
# A true bound of the input tokens a shadow model call sends, for its
# reservation (only the results search_web reads stay an estimate, in
# web_tools.py). A text counts the UTF-8 bytes of its largest form, raw or in
# a Unicode normal form: a tokenizer that works on those bytes makes at most
# one token a byte (proven for byte-level BPE and SentencePiece; an estimate
# for the loop model's own tokenizer, which is not public). Each message adds
# a framing, and a tool list adds the provider's tool-use prompt. After a
# call, measured_input reads the input count the provider reported, and gives
# it only when the reported cost shows which tokens it holds.

# (e) The most input tokens one message's framing adds (its role and block markers), over its JSON.
MESSAGE_FRAMING_TOKENS = 20
# (e) The provider's tool-use system prompt: twice the largest figure Anthropic gives, 530 tokens (rule: its
# documentation).
TOOL_PROMPT_TOKENS = 1000
# (c) The most UTF-8 bytes one character takes, raw or in a normal form: U+FDFA in NFKD.
MAX_CHAR_BYTES = 33
# (c) 1 - 1/1.25 and 1/1.25: reading "iv"'s shares of the cached count and of the cost gap (measured_input).
UNREPORTED_CACHED_SHARE = Decimal("0.2")
UNREPORTED_GAP_SHARE = Decimal("0.8")
# (e) A count under one token for 8 bytes of the request is not a count of it (G3, measured_input). English
# runs about 4.34 bytes a token on the stand-in tokenizer (m).
BYTES_PER_TOKEN_FLOOR = 8
# The Unicode normal forms a text may reach a tokenizer in, besides its raw form.
FORMS = ("NFC", "NFD", "NFKC", "NFKD")


@functools.lru_cache(maxsize=65536)
def char_bound(character: str) -> int:
    """(c) The most UTF-8 bytes one character takes raw or in a normal form (33 at most, U+FDFA)."""
    sizes = [len(character.encode("utf-8", "surrogatepass"))]
    sizes += [len(unicodedata.normalize(form, character).encode("utf-8", "surrogatepass")) for form in FORMS]
    return max(sizes)


def max_form_bytes(text: str) -> int:
    """
    M(text): len(text) when text.isascii(), else the sum of char_bound over
    its characters. Composing characters never adds bytes (c: every
    canonical pair), so M is at least the UTF-8 bytes of the whole text raw
    and in each normal form, and so at least its tokens on a tokenizer that
    makes at most one token a byte.
    """
    if text.isascii():
        return len(text)
    return sum(char_bound(character) for character in text)


def message_bound(message: Mapping[str, Any]) -> int:
    """
    The most input tokens one message adds: M of its JSON
    (ensure_ascii=False, default=str), each tool call's function.arguments
    again as json.dumps(arguments, ensure_ascii=True), and
    MESSAGE_FRAMING_TOKENS. A provider may render the arguments escaped (c:
    6 bytes a CJK character against 3), so both renderings count.
    """
    escaped = 0
    for call in message.get("tool_calls") or ():
        function = call.get("function") if isinstance(call, Mapping) else getattr(call, "function", None)
        arguments = function.get("arguments") if isinstance(function, Mapping) else getattr(function, "arguments", None)
        if arguments is not None:
            # A JSON string in every call the loop sends; anything else counts too, which only adds.
            escaped += len(json.dumps(arguments, ensure_ascii=True, default=str))
    return max_form_bytes(json.dumps(message, ensure_ascii=False, default=str)) + escaped + MESSAGE_FRAMING_TOKENS


def tools_bound(schemas: Sequence[Mapping[str, Any]]) -> int:
    """
    The most input tokens a tool list adds: 0 with no schemas; else the
    larger of M(their JSON) and the length of their ASCII-escaped JSON,
    MESSAGE_FRAMING_TOKENS a tool and TOOL_PROMPT_TOKENS.
    """
    if not schemas:
        return 0
    raw = json.dumps(list(schemas), ensure_ascii=False, default=str)
    escaped = json.dumps(list(schemas), ensure_ascii=True, default=str)
    return max(max_form_bytes(raw), len(escaped)) + MESSAGE_FRAMING_TOKENS * len(schemas) + TOOL_PROMPT_TOKENS


def prompt_bound(prompt: Any) -> int:
    """
    The most input tokens a SendOnceLlm prompt (a string or a list of
    messages) holds: M of its JSON (ensure_ascii=False, default=str) and
    MESSAGE_FRAMING_TOKENS times max(2, n + 1), n the number of messages (1
    for a string, which goes out as one user message). Never through
    metered_llm._prompt_text: ASCII escapes shrink M (c: U+FDFA becomes 6
    bytes, not 33).
    """
    messages = len(prompt) if isinstance(prompt, (list, tuple)) else 1
    text = json.dumps(prompt, ensure_ascii=False, default=str)
    return max_form_bytes(text) + MESSAGE_FRAMING_TOKENS * max(2, messages + 1)


def g3_bytes(request: Sequence[Mapping[str, Any]]) -> int:
    """
    G3's measure: the UTF-8 bytes ("surrogatepass") of json.dumps of the
    request's non-assistant messages as sent, the system message and the
    cache marks included (ensure_ascii=False, default=str).
    """
    kept = [message for message in request if message.get("role") != "assistant"]
    return len(json.dumps(kept, ensure_ascii=False, default=str).encode("utf-8", "surrogatepass"))


def _whole(value: Any) -> bool:
    """A whole number from 0, not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def measured_input(
    response: Any, *, model: str, max_tokens: int, request_bytes: int
) -> tuple[int | None, int, str, int | None]:
    """
    (input tokens counted or None, reply tokens, reading, floor) for a call
    that sent max_tokens and whose request's non-assistant messages took
    request_bytes (g3_bytes). The floor is the count as the readings other
    than "iv" give it: the count itself for "i" and "ii"; for "iv", which
    pads, the largest other reading that fits the cost, else P, which is
    never over the true input; None with no count. A tripwire reads the
    floor, so the padding alone never trips it.

    P, c, w and C are the reported prompt, cached, cache-write and completion
    tokens. P may hold the cache reads and writes (OpenRouter's convention),
    neither, or one of them; the reported cost at list prices (OpenRouter
    bills list, m) shows which, to half an input token's price (rule):
    - "i": P holds both, and is the count;
    - "ii": P holds neither: P + c + w;
    - "iv": no write count (w 0) but a cached count: P, UNREPORTED_CACHED_SHARE
      of c, and UNREPORTED_GAP_SHARE of the cost gap in input tokens; at
      least the count however P holds the reads and writes, at any read
      price;
    - "none": no reading fits, or a count or the cost is missing or not a
      finite number, or P is 0 (what litellm makes of a missing P, m);
    - "g3": the count is under one token for BYTES_PER_TOKEN_FLOOR bytes of
      the request (G3).
    Each reading takes P to count every uncached token, and needs P to hold
    the reads and the writes or the cached count to be right: when P leaves
    either out and the cached count is under the truth too, a reading can
    count low. The reply tokens are C after a count, else max(C, max_tokens),
    or max_tokens without C: the most the reply can add when it is sent back.
    """
    usage = getattr(response, "usage", None)
    prompt, completion = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_field = getattr(details, "cached_tokens", None)
    written_field = getattr(details, "cache_write_tokens", None)
    cached = 0 if cached_field is None else cached_field
    written = 0 if written_field is None else written_field
    reported = usage_from_response(response).reported_cost
    fallback = max(completion, max_tokens) if _whole(completion) else max_tokens
    if not all(_whole(n) for n in (prompt, completion, cached, written)) or reported is None:
        return None, fallback, "none", None
    if not reported.is_finite():
        return None, fallback, "none", None  # a NaN or infinite cost: the sums below would raise on it
    if prompt < 1:
        # Every request has input tokens; litellm's Usage makes a missing prompt count 0 (m), which "iv" would read.
        return None, fallback, "none", None
    price = price_for(model)
    i, o = price.per_token(prompt + cached + written)
    half = i / 2  # (rule) the tolerance
    base = Decimal(written) * i * CACHE_WRITE_SHARE + Decimal(completion) * o
    reads = Decimal(cached) * price.cache_read
    g_in = reported - (Decimal(prompt - cached - written) * i + base)
    g_ex = reported - (Decimal(prompt) * i + base)
    inclusive_fits = prompt >= cached + written
    readings: list[tuple[int, str]] = []
    if inclusive_fits and abs(g_in - reads) <= half:
        readings.append((prompt, "i"))  # P holds the reads and writes
    if abs(g_ex - reads) <= half:
        readings.append((prompt + cached + written, "ii"))  # P holds neither
    # A third reading, "iii" (P + w when the gap from the list cost lies
    # between -i/2 and 0.5 c i + i/2, for a read price up to half the input
    # price), is left out: when P holds the reads but not the writes and the
    # write count is under the truth, it counts low by the writes missing,
    # with the cost at list and the cached count right (c: P 45,000, c 40,000
    # and w 1 against 5,000 written gives 45,001 against 50,000). Without it,
    # such a call gives no count and its next bound stays on bytes.
    if written == 0 and _whole(cached_field) and g_in >= -half:
        extra = UNREPORTED_CACHED_SHARE * cached + UNREPORTED_GAP_SHARE * max(g_in, ZERO) / i
        readings.append((prompt + math.ceil(extra), "iv"))  # writes not reported
    if not readings:
        return None, fallback, "none", None
    counted, name = max(readings)
    if counted * BYTES_PER_TOKEN_FLOOR < request_bytes:
        return None, fallback, "g3", None  # under one token for 8 bytes (e): not a count of this text
    # P is under the count however P holds the reads and writes, as each reading takes it to count every uncached
    # token; "i" and "ii" are the count when they fit the cost.
    floor = max([value for value, reading in readings if reading != "iv"], default=prompt)
    return counted, completion, name, floor


class ShadowSpendMeter(SpendMeter):
    """
    The shadow's meter. Its cap is the run budget (shadow.py works it out from
    the shadow's own daily and total caps), it reads and writes only its own
    log, and it adds the question cap: every call is made inside a running
    question (shadow_question), and a call whose worst case could take that
    question past the cap is refused before it is made (QuestionCapReached).
    A call outside a question is refused too.

    The run budget does not start again at midnight (refresh_day does
    nothing): a run is held to the budget it started with.

    The shadow never rests a model (rest_state gives None): a failed call
    is booked whole, and the question cap and the run budget are the limits
    on what failed calls can book.
    """

    def __init__(
        self,
        *,
        run_budget: Decimal,
        log_path: Path,
        question_cap: Decimal = SHADOW_QUESTION_CAP_USD,
        at_once: int = 1,
        clock: Callable[[], datetime] = _now,
        dry_run: bool = False,
    ) -> None:
        for amount in (run_budget, question_cap):
            if not isinstance(amount, Decimal) or not amount.is_finite() or amount < ZERO:
                raise ValueError("The run budget and the question cap must be Decimal amounts, zero or more")
        if isinstance(at_once, bool) or not isinstance(at_once, int) or at_once < 1:
            raise ValueError("at_once must be a whole number from 1")
        super().__init__(
            cap=run_budget,
            reserve=ZERO,
            log_path=log_path,
            read_paths=[log_path],
            run_mode=SHADOW_RUN_MODE,
            dry_run=dry_run,
            clock=clock,
            side_allowance=None,
        )
        self.question_cap = question_cap
        self.max_questions_at_once = at_once

    def refresh_day(self) -> None:
        """Nothing: the run budget is the run's, whatever the UTC day (the base class would start it again)."""
        return None

    def rest_state(self, model: str, purpose: str | None = None) -> str | None:
        """
        None, always. The live rule (FAILED_CALL_SHARE) rests a model once
        failed calls have booked a quarter of a day's cap. Here the cap is
        one run's budget, as little as one question's cap, and a quarter of
        that can be less than one failed call's worst case: one failed call
        would then refuse the question's next calls, its forecast included.
        """
        return None

    def _own_hold(self) -> QuestionHold | None:
        tag = current_question.get()
        if tag is None:
            return None
        return self._holds.get(_tag_key(tag))

    def _ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> Decimal:
        hold = self._own_hold()
        if hold is None:
            self._record_refusal(amount, model, purpose)
            raise QuestionCapReached(
                f"Refused a {purpose} call to {price_key(model)}: the shadow makes calls only inside a running question."
            )
        if hold.booked + hold.in_flight + amount > self.question_cap:
            self._record_refusal(amount, model, purpose)
            left = max(ZERO, self.question_cap - hold.booked - hold.in_flight)
            raise QuestionCapReached(
                f"Refused a {purpose} call to {price_key(model)}: it could cost up to "
                f"US${money_display(amount)}, and its question has US${money_display(left)} left of its "
                f"US${money_display(self.question_cap)} cap."
            )
        return super()._ensure_affordable(amount, model, purpose)

    @contextmanager
    def shadow_question(self, tag: QuestionTag) -> Iterator[None]:
        """
        Held while the loop works on one question. It starts only when the
        whole question cap fits in what is left of the run budget, after what
        is spent, in flight and held by the questions already running; the
        check and the registration happen together, under the lock.
        """
        with self._lock:
            if len(self._holds) >= self.max_questions_at_once:
                raise QuestionCapReached(
                    f"At most {self.max_questions_at_once} questions run at once in the shadow."
                )
            committed = self.counted_today + self.in_flight + self.held
            if committed + self.question_cap > self.cap:
                raise QuestionCapReached(
                    f"The shadow's run budget has US${money_display(max(ZERO, self.cap - committed))} left, "
                    f"under one question's US${money_display(self.question_cap)} cap."
                )
            token = current_question.set(tag)
            running = self.question_running(
                reservation=self.question_cap, worst_case=self.question_cap, whole=True
            )
            try:
                running.__enter__()
            except BaseException:
                current_question.reset(token)
                raise
        try:
            yield
        finally:
            try:
                running.__exit__(None, None, None)
            finally:
                current_question.reset(token)

    def question_room(self) -> Decimal:
        """What the current question may still spend: its cap less what it has booked and has in flight."""
        hold = self._own_hold()
        if hold is None:
            return ZERO
        return max(ZERO, self.question_cap - hold.booked - hold.in_flight)

    def held_worst_case(self) -> Decimal:
        """What the running questions may still spend at most: each one's cap not yet booked or in flight."""
        with self._lock:
            return self.held

    def unbilled_worst_case(self) -> Decimal:
        """
        What the running questions may still add to the provider's bill at most: each one's cap not yet
        booked, its calls in flight included. A call in flight is not billed yet, so a credit report
        does not show it.
        """
        with self._lock:
            return self.held + self.in_flight

    def settle(self, reservation: Reservation, usage: CallUsage) -> Decimal | None:
        """
        As the base meter books a call, except where the cost is no bound: a
        cost worked out from the tokens (no reported cost came back), which
        holds only when P counts the cache reads and writes, and a reported
        cost that is not a finite amount of zero or more. Such a call books
        as unknown, at its reservation (its worst case), so the question cap
        stays a bound whatever the cache did and however P is counted, and a
        NaN never reaches the totals.
        """
        cost, source = cost_of_call(reservation.model, usage)
        if source == "calculated_from_tokens" or (cost is not None and (not cost.is_finite() or cost < ZERO)):
            self._finish(reservation, None, "unknown", outcome="ok", usage=usage)
            return None
        self._finish(reservation, cost, source, outcome="ok", usage=usage)
        return cost

    def settle_fixed(self, reservation: Reservation, cost: Decimal, *, source: str = "fixed_price") -> None:
        """Books a call at a set price (a search priced by the call, not by tokens)."""
        if not isinstance(cost, Decimal) or not cost.is_finite() or cost < ZERO:
            raise ValueError("A fixed price must be a Decimal amount, zero or more")
        self._finish(reservation, cost, source, outcome="ok", usage=CallUsage(None, None, None, None))


# ------------------------------------------------------------------ the shadow's own caps
#
# Separate from the live daily cap (CAP_ENV), and read separately. The
# cards job (shadow.py) turns them into one run's budget, from the shadow's
# own spend log on the shadow-log branch, never forecasts/spend.jsonl.

SHADOW_DAILY_CAP_ENV = "GLASS_EARTH_SHADOW_DAILY_CAP_USD"
SHADOW_TOTAL_CAP_ENV = "GLASS_EARTH_SHADOW_TOTAL_CAP_USD"
SHADOW_UNTIL_ENV = "GLASS_EARTH_SHADOW_UNTIL_UTC"
# The shadow spend lines that book money: each model call, and what the
# record job books for a run whose loop job was lost (the rest of its budget).
SHADOW_SPEND_EVENTS = frozenset({"model_call", "run_lost"})


class ShadowCapSettingError(ValueError):
    """A shadow cap setting the shadow cannot use, so the job stops."""


@dataclass(frozen=True)
class ShadowCaps:
    """
    The shadow's caps: `daily` a UTC day and `total` over every shadow run,
    both only through the UTC day `until_utc_day`. Unset or 0.00 means
    nothing starts, and so does an end day that is unset or past.
    """

    daily: Decimal
    total: Decimal
    until_utc_day: str | None

    def for_day(self, day: str) -> tuple[Decimal, Decimal]:
        """(daily, total) on a UTC day written YYYY-MM-DD: (0, 0) when the end day is unset or past."""
        if self.until_utc_day is None or _as_date(day) > _as_date(self.until_utc_day):
            return ZERO, ZERO
        return self.daily, self.total


def _shadow_amount(raw: str | None, name: str) -> Decimal:
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return ZERO
    try:
        amount = amount_setting(raw, name)
    except ValueError as error:
        raise ShadowCapSettingError(str(error)) from None
    if amount < ZERO:
        raise ShadowCapSettingError(f"{name} cannot be negative, but it is {raw!r}.")
    return amount


def shadow_caps_from_env(environ: Mapping[str, str] | None = None) -> ShadowCaps:
    """The shadow's caps from the repository variables. Unset is 0.00; a bad value stops the job."""
    environ = os.environ if environ is None else environ
    daily = _shadow_amount(environ.get(SHADOW_DAILY_CAP_ENV), SHADOW_DAILY_CAP_ENV)
    total = _shadow_amount(environ.get(SHADOW_TOTAL_CAP_ENV), SHADOW_TOTAL_CAP_ENV)
    raw_until = environ.get(SHADOW_UNTIL_ENV)
    until: str | None = None
    if raw_until is not None and raw_until.strip() != "":
        text = raw_until.strip()
        try:
            if not _UTC_DAY_TEXT.fullmatch(text):
                raise ValueError(text)
            until = _as_date(text).isoformat()
        except ValueError:
            raise ShadowCapSettingError(
                f"{SHADOW_UNTIL_ENV} must be a date written YYYY-MM-DD (the last UTC day the shadow may "
                f"spend), but it is {raw_until!r}. Leave it unset to start nothing."
            ) from None
    return ShadowCaps(daily=daily, total=total, until_utc_day=until)


def shadow_spent(lines: Iterable[Any], *, day: str | None) -> Decimal:
    """
    What shadow spend lines book: the cap basis of each model_call and
    run_lost line, on the UTC day `day` (YYYY-MM-DD) or on every day (None).
    It errs high: an amount that cannot be read counts as one question's cap
    (SHADOW_QUESTION_CAP_USD), and a line whose day cannot be read counts on
    every day.
    """
    total = ZERO
    for line in lines:
        if not isinstance(line, Mapping) or line.get("event") not in SHADOW_SPEND_EVENTS:
            continue
        line_day = line.get("utc_day")
        readable_day = isinstance(line_day, str) and _UTC_DAY_TEXT.fullmatch(line_day) is not None
        if day is not None and readable_day and line_day != day:
            continue
        try:
            amount = to_decimal(line.get("cap_basis_usd"))
        except (TypeError, ValueError, ArithmeticError):
            amount = SHADOW_QUESTION_CAP_USD
        if not amount.is_finite() or amount < ZERO:
            amount = SHADOW_QUESTION_CAP_USD
        total += amount
    return total


def shadow_run_budget(
    caps: ShadowCaps,
    *,
    spent_today: Decimal,
    spent_total: Decimal,
    n_due: int,
    today: str,
    question_cap: Decimal = SHADOW_QUESTION_CAP_USD,
) -> Decimal:
    """
    One shadow run's budget: the least of what the daily cap and the total
    cap have left and the question cap for each due card. Under one question
    cap it is 0.00: a run that cannot finish one question starts none.
    """
    daily, total = caps.for_day(today)
    if n_due < 1:
        return ZERO
    budget = min(daily - spent_today, total - spent_total, Decimal(n_due) * question_cap)
    if budget < question_cap:
        return ZERO
    return budget
