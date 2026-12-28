"""
Reading a multiple choice forecast's option probabilities, as the parser
model returned them, into a valid PredictedOptionList.

forecasting-tools' PredictedOptionList refuses, in its validator, a list
whose probabilities sum outside 0.99 to 1.01, or that its 0.1% minimum would
move by more than 0.05. When the parser copies the forecaster's final lines
faithfully but they sum to, say, 98% or 102%, every parser try fails the
same way, the ValueError ends the question, and it gets no forecast at all
(Metaculus question 46579, 8 November 2026). So the parser is asked for the
unchecked list below, and the bot checks the names and the sum itself.

The parser reads each answer twice, as a check, and the bot compares the two
readings by the forecast each gives (agreed_reading), not as written: one
answer read once in percentages and once in fractions, or with an option name
written two ways, is one reading, not a failed try.

No default answer is built here (L3). A list that cannot be read is a
failed try: the question is asked again, then the fallback forecaster
answers, and with nothing usable after that the question gets no forecast
and an alert. An equal split (every option the same) is refused the same
way, whoever wrote it: a flat forecast scored -14.3 a multiple choice
question in T1 (measured), where a question with no forecast scores 0. A
yes/no answer of 50% is not refused: the bot never makes one up (it sends
nothing when no answer is read), and from a model it is often a real belief.
"""

from __future__ import annotations

import logging
import re
import string
from typing import Sequence

from forecasting_tools import PredictedOptionList
from pydantic import BaseModel, Field

from guardrails import guard_option_list

logger = logging.getLogger(__name__)

# How far from 1 (or from 100, for percentages) the parsed probabilities may
# sum and still be rescaled. Further off, they are not a forecast the bot can
# trust, and the try fails.
SUM_TOLERANCE = 0.10

# Probabilities closer than this count as the same, for the flat-answer check.
FLAT_TOLERANCE = 1e-6

# Forecasts closer than this, option by option, are the same forecast, for
# the parser's two readings of one answer. Read, a list in percentages and
# the same list in fractions differ by floating point rounding alone: 27.3 /
# 100 is 0.27299999999999996.
SAME_FORECAST_TOLERANCE = 1e-9


# A label in place of an option's name, in the three styles read: "Option_A",
# "Option A" and "A" (labels_as_options).
LABEL = re.compile(r"(Option_|Option |)([A-Z])")


class FlatAnswer(ValueError):
    """
    An equal split: every option of a multiple choice question with the same
    probability. It is what a forecast looks like when nothing was decided,
    so it is refused like an answer that cannot be read, and never posted (L3).
    """


class RawPredictedOption(BaseModel):
    option_name: str
    probability: float = Field(ge=0)


class RawPredictedOptionList(BaseModel):
    """The option probabilities as the parser read them, not yet checked."""

    predicted_options: list[RawPredictedOption]


def option_key(name: str) -> str:
    """An option name compared without case, spaces or punctuation."""
    return re.sub(r"[^0-9a-z]+", "", name.casefold())


def labels_as_options(
    options: Sequence[str], raw: RawPredictedOptionList
) -> RawPredictedOptionList | None:
    """
    The list with each label replaced by the option it stands for, or None
    when the names are not plainly labels.

    The prompt shows the options in order, then the form of the final lines:
    "Option_A: Probability_A", "Option_B: Probability_B". Some answers keep
    those labels in place of the options' names (10 of 100 multiple choice
    answers in the lab's test of 27 December 2026). The first label is then
    the first option shown, and so on.

    Read only when every name is a label of one style ("Option_A", "Option A"
    or "A"), and the labels are A, B, C and on, in that order, one for each
    option: so none is missing, extra, repeated or out of place. Not read when
    an option of the question is itself a label ("Option B", "A"): its name
    and its place could then mean two different options.
    """
    found = [LABEL.fullmatch(item.option_name.strip()) for item in raw.predicted_options]
    if not found or None in found or len({match.group(1) for match in found}) != 1:
        return None
    if [match.group(2) for match in found] != list(string.ascii_uppercase[: len(options)]):
        return None
    if len(options) > len(string.ascii_uppercase):
        return None
    if any(re.fullmatch(r"(option)?[a-z]", option_key(option)) for option in options):
        return None
    return RawPredictedOptionList(
        predicted_options=[
            RawPredictedOption(option_name=option, probability=item.probability)
            for option, item in zip(options, raw.predicted_options)
        ]
    )


def _values_by_option(
    options: Sequence[str], raw: RawPredictedOptionList
) -> tuple[dict[str, float], list[str]]:
    """
    The probabilities read, by the option each name matches (see
    option_list_from_raw), and the names read that match no option. The
    options' own names come first: labels are tried only when no name read is
    an option's.
    """
    values, unmatched = _values_by_name(options, raw)
    if not values:
        labelled = labels_as_options(options, raw)
        if labelled is not None:
            logger.info("The answer names the options by label, in the order shown: read by place")
            values, unmatched = _values_by_name(options, labelled)
    return values, unmatched


def _values_by_name(
    options: Sequence[str], raw: RawPredictedOptionList
) -> tuple[dict[str, float], list[str]]:
    """The names matched with the options' own names only."""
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
    return values, unmatched


def option_list_from_raw(
    options: Sequence[str], raw: RawPredictedOptionList
) -> PredictedOptionList:
    """
    The question's options, in its order, with the probabilities the parser
    read for them, floored and rescaled by the multiple choice guardrail.

    A parsed name matches an option exactly, or by option_key, so "blue",
    "Blue." and " BLUE " all name the option "Blue"; when two options share a
    key, only exact names match. A name given more than once keeps its last
    value, since the final answer comes last. When no name matches, a full
    set of labels in order ("Option_A", "Option_B", ...) is read by place
    (labels_as_options). Options the parser left out get
    0, which the guardrail raises to its floor. Values summing to about 100
    are percentages and are divided by 100.

    Values read as fractions can hold no value above 1 + SUM_TOLERANCE: only a
    percentage is that large. Such a list is in percentages with most of it on
    names that are no option, as [Shade A 1, Other 99], and read as fractions
    the options would get far more than the answer gave them (Alex's answer 2
    of 20 December 2026). Or it names an option twice, first in percentages
    and last in fractions, as [Shade A 30, Shade B 70, Shade A 0.4, Shade B
    0.6], and does not show which notation holds the final answer: read by
    its last values, it gives the base rates when they come last. That is
    refused too (the FUP review of 20 December 2026: his answer 2 applied to a
    form he was not asked about).

    Raises ValueError when no parsed name is one of the options, when the
    matched probabilities sum outside 1 +/- SUM_TOLERANCE, or when they are
    read as fractions and a value read is above 1 + SUM_TOLERANCE.
    """
    values, unmatched = _values_by_option(options, raw)
    if unmatched:
        logger.warning(f"Parsed names that are not options, dropped: {unmatched}")
    if not values:
        raise ValueError("None of the parsed names is one of the question's options")
    total = sum(values.values())
    in_percentages = abs(total - 100) <= 100 * SUM_TOLERANCE
    if in_percentages:
        values = {option: value / 100 for option, value in values.items()}
        total /= 100
    if abs(total - 1) > SUM_TOLERANCE:
        raise ValueError(
            f"The parsed probabilities sum to {total:.4f}, "
            f"more than {SUM_TOLERANCE} away from 1"
        )
    if not in_percentages and any(item.probability > 1 + SUM_TOLERANCE for item in raw.predicted_options):
        raise ValueError(
            f"A value read is above {1 + SUM_TOLERANCE:g}, so the list is in percentages, but the "
            f"options' values sum to {total:.4f}: read as fractions, the options would get far "
            "more than the answer gave them"
        )
    missing = [option for option in options if option not in values]
    if missing:
        logger.warning(f"Options the parser left out, given 0 before the floor: {missing}")
    return guard_option_list(options, [values.get(option, 0.0) for option in options])


def agreed_reading(
    options: Sequence[str], readings: Sequence[RawPredictedOptionList]
) -> RawPredictedOptionList:
    """
    The first of the parser's readings of one answer, when the readings agree.

    The parser reads each answer twice, as a check. forecasting-tools'
    structure_output compares the readings as written and fails the try when
    they differ. But the bot reads a list in percentages or in fractions, and a
    name without case, spaces or punctuation (option_list_from_raw). So one
    answer read once as 46 and once as 0.46, or once as "Blue" and once as
    "blue.", failed every such try, though both readings give the same
    forecast: the known limit of the parser fix of 9 November 2026. That check
    is one of three places that can raise the plain ValueError with which
    question 47348 failed all its tries on 14 December 2026; a public log shows
    only an error's type, so which one it was there is not known.

    Here the readings agree when they are equal as written, as before; or
    when every name in each of them is one of the options and each gives the
    same forecast. A name that is no option is not trusted to agree: it can
    hold most of a list in percentages, and option_list_from_raw then reads the
    options' small share as fractions. Nor is a reading that names an option
    more than once: it can hold the final answer and the base rates under the
    same names, and its last values, the ones read, are the final answer only
    when the parser listed them last. Raises ValueError when the readings do
    not agree, so the try fails as before. Readings equal as written are not
    read here: the caller reads the first, and refuses it as before when it
    cannot be read.
    """
    first = readings[0]
    if all(reading == first for reading in readings[1:]):
        return first
    forecasts = []
    for reading in readings:
        values, unmatched = _values_by_option(options, reading)
        if unmatched or not values:
            raise ValueError(
                "The parser's readings differ, and one holds no option or a name "
                f"that is no option: {[r.model_dump() for r in readings]}"
            )
        if len(values) < len(reading.predicted_options):
            # Every name is an option here, so fewer options than names means
            # one option named twice (Alex's answer 2 of 20 December 2026,
            # applied to a case he was not asked about).
            raise ValueError(
                "The parser's readings differ, and one names an option more than once: "
                f"{[r.model_dump() for r in readings]}"
            )
        try:
            forecasts.append(option_list_from_raw(options, reading))
        except ValueError as error:
            raise ValueError(f"The parser's readings differ, and one cannot be read: {error}") from error
    for forecast in forecasts[1:]:
        if any(
            abs(one.probability - other.probability) > SAME_FORECAST_TOLERANCE
            for one, other in zip(forecasts[0].predicted_options, forecast.predicted_options)
        ):
            raise ValueError(
                "The parser's readings give different forecasts: "
                f"{[r.model_dump() for r in readings]}"
            )
    logger.info("The parser's readings differ as written and give the same forecast: read as one")
    return first


def refuse_flat_options(option_list: PredictedOptionList) -> PredictedOptionList:
    """The list as given, unless every option has the same probability (FlatAnswer)."""
    probabilities = [option.probability for option in option_list.predicted_options]
    if len(probabilities) > 1 and max(probabilities) - min(probabilities) <= FLAT_TOLERANCE:
        raise FlatAnswer(f"Every one of the {len(probabilities)} options has the same probability")
    return option_list

