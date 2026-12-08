"""
Which model forecasts a question, how many forecasts it gets, and whether a
question is forecast at all.

- Claude Opus 5.5 forecasts, once per question by default.
- Claude Fable 5.1 forecasts high-value questions only when that is switched
  on (GLASS_EARTH_HIGH_VALUE_MODEL=true), and then only while the daily cap
  still has room for a Fable question at its worst case plus one more default
  question's reservation after it.
- A low-value question is skipped rather than start in the reserve that is
  kept for high-value questions. While GLASS_EARTH_MINIBENCH_FULL_VALUE is
  true (season.py), a MiniBench question counts as high value (H1).
- A question is skipped when what it needs to start does not fit in what is
  left of the cap. For Opus that is its reservation, from the measured cost
  of a real question (QUESTION_RESERVATION_USD in spend.py); for Fable, its
  calculated worst case.

High value means a prize value per question of at least
HIGH_VALUE_THRESHOLD_USD: the tournament's prize pool divided by its planned
number of questions, times the question's weight. Questions in tournaments
without prizes for bots (the bot testing area, the Metaculus Cup) have no
prize value.

Both settings can be changed without editing code, through environment
variables that GitHub repository variables set (like the daily cap in
spend.py). A value the bot cannot use stops the run; it never falls back
silently.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from season import MINIBENCH_FULL_VALUE_ENV, Season, season_from_env
from spend import MODEL_PRICES, ZERO, is_web_search_model, money_display, price_key

DEFAULT_FORECASTER = "openrouter/anthropic/claude-opus-5.5"
HIGH_VALUE_FORECASTER = "openrouter/anthropic/claude-fable-5.1"

# How many independent forecasts each question gets from its model; the
# median is submitted. One by default, which keeps a typical question near
# US$0.12 with Opus (calculated from an assumption; see GLASS_EARTH.md).
ENSEMBLE_SIZE_ENV = "GLASS_EARTH_ENSEMBLE_SIZE"
DEFAULT_ENSEMBLE_SIZE = 1
MAX_ENSEMBLE_SIZE = 5
# "true" sends high-value questions to Fable while the cap has room; off by
# default.
HIGH_VALUE_MODEL_ENV = "GLASS_EARTH_HIGH_VALUE_MODEL"
DEFAULT_HIGH_VALUE_MODEL = False


# The forecaster that takes over when the question's own model gives no
# usable forecast after its tries: another lab's model, so an outage or a
# refusal at one lab does not leave the question without a forecast. "off"
# switches it off. Any other value must be an OpenRouter model whose price is
# recorded in spend.MODEL_PRICES, so that its calls can be metered.
FALLBACK_FORECASTER_ENV = "GLASS_EARTH_FALLBACK_FORECASTER"
DEFAULT_FALLBACK_FORECASTER = "openrouter/openai/gpt-6.1-terra"


# Degrade before skip: a question the daily cap has no room for at its usual
# cost is forecast on a cheaper path (cheaper research, the fallback
# forecaster) when that fits, and skipped only when even that does not.
# "false" switches it off, and so does a fallback forecaster that is off.
DEGRADE_ENV = "GLASS_EARTH_DEGRADE_BEFORE_SKIP"
DEFAULT_DEGRADE = True
# What a question on the cheaper path needs left of the cap to start, as a
# share of an Opus question's reservation. An estimate, not a measurement:
# the cheaper forecaster costs a quarter of Opus per token and the cheaper
# research a tenth per token plus the same search fees, which puts a typical
# question near US$0.04 against US$0.12 (calculated from the typical-token
# assumption in GLASS_EARTH.md). Measure it on the first live uses.
DEGRADED_RESERVATION_SHARE = Decimal("0.3")


class SettingError(ValueError):
    """A setting has a value the bot cannot use, so the run stops."""


def degrade_from_env(override: str | None = None) -> bool:
    """Whether a question the cap has no room for is forecast on the cheaper path (default: yes)."""
    raw = override if override is not None else os.getenv(DEGRADE_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_DEGRADE
    text = raw.strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise SettingError(f"{DEGRADE_ENV} must be true or false, but it is {raw!r}. Leave it unset for true.")


def check_fallback_forecaster(model: str | None) -> str | None:
    """A fallback forecaster the bot can meter, or None for no fallback."""
    if model is None:
        return None
    if not isinstance(model, str) or not model.startswith("openrouter/") or is_web_search_model(model):
        raise SettingError(
            f"The fallback forecaster must be an OpenRouter model such as {DEFAULT_FALLBACK_FORECASTER}, not {model!r}"
        )
    if price_key(model) not in MODEL_PRICES:
        raise SettingError(
            f"The fallback forecaster {model!r} has no price recorded in spend.MODEL_PRICES, "
            f"so its calls could not be metered. Priced models: {', '.join(sorted(MODEL_PRICES))}."
        )
    if model in (DEFAULT_FORECASTER, HIGH_VALUE_FORECASTER):
        raise SettingError(f"The fallback forecaster must differ from the main forecasters, but it is {model!r}")
    return model


def fallback_forecaster_from_env(override: str | None = None) -> str | None:
    """The fallback forecaster from the environment, the default, or None when it is "off"."""
    raw = override if override is not None else os.getenv(FALLBACK_FORECASTER_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_FALLBACK_FORECASTER
    text = raw.strip()
    if text.lower() == "off":
        return None
    try:
        return check_fallback_forecaster(text)
    except SettingError as error:
        raise SettingError(
            f"{FALLBACK_FORECASTER_ENV}: {error}. Leave it unset for the default, or set it to off."
        ) from None


def check_ensemble_size(size: object) -> int:
    if isinstance(size, bool) or not isinstance(size, int):
        raise SettingError(f"The ensemble size must be a whole number, not {size!r}")
    if not 1 <= size <= MAX_ENSEMBLE_SIZE:
        raise SettingError(
            f"The ensemble size must be from 1 to {MAX_ENSEMBLE_SIZE} forecasts per question, not {size}"
        )
    return size


def ensemble_size_from_env(override: str | None = None) -> int:
    """Forecasts per question, from the environment or the default (1)."""
    raw = override if override is not None else os.getenv(ENSEMBLE_SIZE_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return DEFAULT_ENSEMBLE_SIZE
    text = raw.strip()
    if not re.fullmatch(r"[0-9]+", text) or not 1 <= int(text) <= MAX_ENSEMBLE_SIZE:
        raise SettingError(
            f"{ENSEMBLE_SIZE_ENV} must be a whole number from 1 to {MAX_ENSEMBLE_SIZE} "
            f"(forecasts per question), but it is {raw!r}. Leave it unset for the "
            f"default of {DEFAULT_ENSEMBLE_SIZE}."
        )
    return int(text)


def high_value_model_from_env(override: str | None = None) -> bool:
    """Whether high-value questions may go to Fable (default: no)."""
    raw = override if override is not None else os.getenv(HIGH_VALUE_MODEL_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_HIGH_VALUE_MODEL
    text = raw.strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise SettingError(
        f"{HIGH_VALUE_MODEL_ENV} must be true or false, but it is {raw!r}. "
        "Leave it unset to keep Fable off."
    )

# The prize per question by tournament is a setting (season.py): the built-in
# table plus GLASS_EARTH_PRIZE_VALUES, so a new season needs no code change.
HIGH_VALUE_THRESHOLD_USD = Decimal(100)


def prize_value_usd(
    tournament_slugs: list[str], question_weight: float | None, season: Season | None = None
) -> Decimal:
    """
    The prize money a question carries, before anyone's share of it. A
    MiniBench question counts as high value, whatever its weight, while
    GLASS_EARTH_MINIBENCH_FULL_VALUE is true (H1).
    """
    season = season if season is not None else season_from_env()
    slugs = list(tournament_slugs)
    value = _prize_before_the_lift(slugs, question_weight, season)
    if season.minibench_full_value and season.is_minibench(slugs):
        return max(value, HIGH_VALUE_THRESHOLD_USD)
    return value


def _prize_before_the_lift(slugs: list[str], question_weight: float | None, season: Season) -> Decimal:
    value = season.prize_for(slugs)
    if question_weight is not None:
        # The weight comes from Metaculus as a float; its text form is exact enough.
        value = value * Decimal(repr(float(question_weight)))
    return value


def lifted_to_full_value(
    tournament_slugs: list[str], question_weight: float | None, season: Season | None = None
) -> bool:
    """
    Whether the question is high value only because MiniBench counts at
    full value (H1). The lift is there so that no such question is skipped
    while the cap has room: it keeps Opus, never Fable.
    """
    season = season if season is not None else season_from_env()
    slugs = list(tournament_slugs)
    if not (season.minibench_full_value and season.is_minibench(slugs)):
        return False
    return not is_high_value(_prize_before_the_lift(slugs, question_weight, season))


def is_high_value(value_usd: Decimal) -> bool:
    return value_usd >= HIGH_VALUE_THRESHOLD_USD


@dataclass(frozen=True)
class Route:
    action: Literal["forecast", "skip"]
    tier: Literal["high_value", "default"] | None
    model: str | None
    # What the question needs left of the cap to start with the chosen model
    # (for a skip, what an Opus question needed).
    reserved_usd: Decimal
    reason: str


def choose_route(
    *,
    value_usd: Decimal,
    default_question_usd: Decimal,
    high_value_question_usd: Decimal | None,
    spent_today_usd: Decimal,
    cap_usd: Decimal,
    reserve_usd: Decimal,
    use_high_value_model: bool,
    full_value_minibench: bool = False,
) -> Route:
    """
    Pick the model for one question from what is left of today's cap.
    default_question_usd and high_value_question_usd are what the question
    needs left of the cap to start with Opus and with Fable: main.py passes
    Opus's reservation (from measured cost) and Fable's calculated worst
    case. With use_high_value_model off, high-value questions go to Opus,
    and high_value_question_usd may be None. A MiniBench question lifted to
    full value (full_value_minibench, H1) is high value but keeps Opus.
    """
    amounts = [value_usd, default_question_usd, spent_today_usd, cap_usd, reserve_usd]
    if high_value_question_usd is not None:
        amounts.append(high_value_question_usd)
    for amount in amounts:
        if not isinstance(amount, Decimal):
            raise TypeError("Money must be Decimal")
    if use_high_value_model and high_value_question_usd is None:
        raise ValueError("Routing to Fable needs Fable's worst case for the question")
    left = cap_usd - spent_today_usd
    high = is_high_value(value_usd)
    value_text = (
        f"MiniBench at full value ({MINIBENCH_FULL_VALUE_ENV})"
        if full_value_minibench
        else f"prize value US${money_display(value_usd)} per question"
    )
    needs_text = (
        f"daily cap: US${money_display(left)} left; a question needs "
        f"US${money_display(default_question_usd)} to start"
    )
    if high:
        if use_high_value_model and not full_value_minibench:
            assert high_value_question_usd is not None
            if high_value_question_usd + default_question_usd <= left:
                return Route(
                    "forecast",
                    "high_value",
                    HIGH_VALUE_FORECASTER,
                    high_value_question_usd,
                    f"high value ({value_text}); the cap has room for Fable",
                )
            fallback = f"high value ({value_text}), but the cap has no room for Fable, so Opus"
        elif full_value_minibench:
            fallback = f"high value ({value_text}), with Opus"
        else:
            fallback = f"high value ({value_text}); Fable is off ({HIGH_VALUE_MODEL_ENV}), so Opus"
        if default_question_usd <= left:
            return Route(
                "forecast",
                "default",
                DEFAULT_FORECASTER,
                default_question_usd,
                fallback,
            )
        return Route("skip", None, None, default_question_usd, needs_text)
    if default_question_usd + reserve_usd <= left:
        return Route(
            "forecast",
            "default",
            DEFAULT_FORECASTER,
            default_question_usd,
            f"default ({value_text})",
        )
    reason = needs_text
    if reserve_usd > ZERO:
        reason += f", and US${money_display(reserve_usd)} is kept for high-value questions"
    return Route("skip", None, None, default_question_usd, reason)
