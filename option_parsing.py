"""
Reading a multiple choice forecast's option probabilities, as the parser
model returned them, into a valid PredictedOptionList.

forecasting-tools' PredictedOptionList refuses, in its validator, a list
whose probabilities sum outside 0.99 to 1.01, or that its 0.1% minimum would
move by more than 0.05. When the parser copies the forecaster's final lines
faithfully but they sum to, say, 98% or 102%, every parser try fails the
same way, the ValueError ends the question, and it gets no forecast at all
(Metaculus question 46579, 8 November 2026). So the parser is asked for the
unchecked list below, and the bot checks the names and the sum itself,
falling back to equal probabilities only when nothing usable was read.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from forecasting_tools import PredictedOptionList
from pydantic import BaseModel, Field

from guardrails import guard_option_list

logger = logging.getLogger(__name__)

# How far from 1 (or from 100, for percentages) the parsed probabilities may
# sum and still be rescaled. Further off, they are not a forecast the bot can
# trust, and the caller falls back to equal probabilities.
SUM_TOLERANCE = 0.10


class RawPredictedOption(BaseModel):
    option_name: str
    probability: float = Field(ge=0)


class RawPredictedOptionList(BaseModel):
    """The option probabilities as the parser read them, not yet checked."""

    predicted_options: list[RawPredictedOption]


def option_key(name: str) -> str:
    """An option name compared without case, spaces or punctuation."""
    return re.sub(r"[^0-9a-z]+", "", name.casefold())


def option_list_from_raw(
    options: Sequence[str], raw: RawPredictedOptionList
) -> PredictedOptionList:
    """
    The question's options, in its order, with the probabilities the parser
    read for them, floored and rescaled by the multiple choice guardrail.

    A parsed name matches an option exactly, or by option_key, so "blue",
    "Blue." and " BLUE " all name the option "Blue"; when two options share a
    key, only exact names match. A name given more than once keeps its last
    value, since the final answer comes last. Options the parser left out get
    0, which the guardrail raises to its floor. Values summing to about 100
    are percentages and are divided by 100.

    Raises ValueError when no parsed name is one of the options, or when the
    matched probabilities sum outside 1 +/- SUM_TOLERANCE.
    """
    exact = {option: option for option in options}
    keys = [option_key(option) for option in options]
    by_key = {
        key: option for key, option in zip(keys, options) if key and keys.count(key) == 1
    }
    values: dict[str, float] = {}
    unmatched: list[str] = []
    for item in raw.predicted_options:
        name = item.option_name.strip()
        option = exact.get(name)
        if option is None:
            option = by_key.get(option_key(name))
        if option is None:
            unmatched.append(item.option_name)
            continue
        values[option] = item.probability
    if unmatched:
        logger.warning(f"Parsed names that are not options, dropped: {unmatched}")
    if not values:
        raise ValueError("None of the parsed names is one of the question's options")
    total = sum(values.values())
    if abs(total - 100) <= 100 * SUM_TOLERANCE:
        values = {option: value / 100 for option, value in values.items()}
        total /= 100
    if abs(total - 1) > SUM_TOLERANCE:
        raise ValueError(
            f"The parsed probabilities sum to {total:.4f}, "
            f"more than {SUM_TOLERANCE} away from 1"
        )
    missing = [option for option in options if option not in values]
    if missing:
        logger.warning(f"Options the parser left out, given 0 before the floor: {missing}")
    return guard_option_list(options, [values.get(option, 0.0) for option in options])


def equal_option_list(options: Sequence[str]) -> PredictedOptionList:
    """Every option equally likely: the forecast when nothing usable was read."""
    return guard_option_list(options, [1.0] * len(options))
