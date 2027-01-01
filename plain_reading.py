"""
Reading a yes/no or a multiple choice answer's final lines with plain code,
before the paid parser is asked (GLASS_EARTH_CODE_READER).

The prompts ask for the answer's last lines in a set form: "Probability: ZZ%"
for a yes/no question, and one line an option, "Option: NN%", for a multiple
choice one. The paid parser model reads those lines and sometimes fails: in
the lab's runs of December 2026 it failed on 6 of 230 draws, where code that
reads only the last lines failed on 0 of 193 (measured, glass-earth-lab).

With the setting on, the bot reads the last lines with the code here first.
Nothing is guessed: when the last lines are not exactly in the form asked
for, NotRead is raised and the paid parser reads the answer as before. What
the code reads goes through the same checks as what the parser reads (the
yes/no guardrail; option_parsing's names, sum and flat-answer checks).

One thing the parser is told that code cannot judge: to return nothing when
the text treats the question as already resolved. An answer read by code is
used even then, when it ends in the form asked for.

Off unless set: with the setting unset or false the bot reads every answer
with the paid parser, as it did before this file.
"""

from __future__ import annotations

import os
import re
from typing import Sequence

from option_parsing import (
    LABEL,
    RawPredictedOption,
    RawPredictedOptionList,
    _values_by_option,
    labels_as_options,
)
from season import switch_setting

CODE_READER_ENV = "GLASS_EARTH_CODE_READER"

_FENCE = re.compile(r"[\s`\"'\u201c\u201d*_]*")
_PROBABILITY = re.compile(r"Probability:\s*(\d+(?:\.\d+)?)\s*%\.?", re.IGNORECASE)
_OPTION_LINE = re.compile(r"(.+):[\s*_`]*(\d+(?:\.\d+)?)\s*(%?)")
_BULLET = re.compile(r"^[-\u2022*]\s+")
_MARKS = " \t*_`\"'\u201c\u201d"


class NotRead(ValueError):
    """The answer's last lines are not in the form asked for: the paid parser reads it."""


def code_reader_from_env(override: str | None = None) -> bool:
    """GLASS_EARTH_CODE_READER: true or false, unset is false."""
    raw = override if override is not None else os.getenv(CODE_READER_ENV)
    return switch_setting(raw, CODE_READER_ENV)


def code_reader_text(on: bool) -> str:
    if on:
        return (
            f"Code reader: on ({CODE_READER_ENV}): a yes/no or multiple choice answer's last lines are "
            "read by code first, and by the parser when code cannot read them."
        )
    return f"Code reader: off ({CODE_READER_ENV}): the parser reads every answer."


def _answer_lines(text: str) -> list[str]:
    """The answer's lines that hold more than quotes or a code fence."""
    return [line.strip() for line in text.splitlines() if not _FENCE.fullmatch(line)]


def final_probability(text: str) -> float:
    """
    The number of the last line, "Probability: ZZ%", as a share of 1. Marks of
    bold or quotes around it are fine. Anything else is NotRead.
    """
    lines = _answer_lines(text) if isinstance(text, str) else []
    found = _PROBABILITY.fullmatch(re.sub(r"[*_`]", "", lines[-1]).strip(_MARKS)) if lines else None
    if found is None:
        raise NotRead('the last line is not "Probability: ZZ%"')
    percent = float(found.group(1))
    if percent > 100:
        raise NotRead("the probability is above 100%")
    return percent / 100


def _labelled_options(lines: Sequence[str], options: Sequence[str]) -> RawPredictedOptionList | None:
    """
    The last lines when they hold labels ("Option_A") in place of the options'
    names, as labels_as_options reads them; None when they do not. A label line
    just above them means more labels than options, so that is not read.
    """
    found = [_OPTION_LINE.fullmatch(line.rstrip(_MARKS)) for line in lines[-len(options):]]
    if len(found) != len(options) or None in found or len({match.group(3) for match in found}) != 1:
        return None
    names = [_BULLET.sub("", match.group(1).strip()).strip(_MARKS) for match in found]
    above = _OPTION_LINE.fullmatch(lines[-len(options) - 1].rstrip(_MARKS)) if len(lines) > len(options) else None
    if above is not None and LABEL.fullmatch(above.group(1).strip(_MARKS)):
        return None
    share = 100 if found[0].group(3) else 1
    return labels_as_options(
        options,
        RawPredictedOptionList(
            predicted_options=[
                RawPredictedOption(option_name=name, probability=float(match.group(2)) / share)
                for name, match in zip(names, found)
            ]
        ),
    )


def final_options(text: str, options: Sequence[str]) -> RawPredictedOptionList:
    """
    The last lines, one an option, as the list the parser would return. Every
    option must be there exactly once, and all values with a % sign or all
    without. option_parsing's own matching decides which option a name is; as
    the parser is told to, a leading "Option" is dropped when the name matches
    nothing with it. Anything else is NotRead.
    """
    if not options:
        raise NotRead("the question has no options")
    every_line = _answer_lines(text) if isinstance(text, str) else []
    labelled = _labelled_options(every_line, options)
    if labelled is not None:
        return labelled
    lines = every_line[-len(options):]
    values: dict[str, float] = {}
    signs = set()
    for line in lines:
        found = _OPTION_LINE.fullmatch(line.rstrip(_MARKS))
        if found is None:
            raise NotRead("the last lines are not one line for each option")
        name = found.group(1).strip()
        bare = _BULLET.sub("", name).strip(_MARKS)
        for candidate in (name, bare, re.sub(r"^option[\s_:]+", "", bare, flags=re.IGNORECASE)):
            item = RawPredictedOption(option_name=candidate, probability=0)
            matched, _ = _values_by_option(options, RawPredictedOptionList(predicted_options=[item]))
            if matched:
                break
        else:
            raise NotRead("one of the last lines names no option")
        option = next(iter(matched))
        if option in values:
            raise NotRead("an option is named twice in the last lines")
        signs.add(found.group(3))
        values[option] = float(found.group(2)) / (100 if found.group(3) else 1)
    if len(values) != len(options):
        raise NotRead("an option is missing from the last lines")
    if len(signs) != 1:
        raise NotRead("some values have a % sign and some do not")
    return RawPredictedOptionList(
        predicted_options=[
            RawPredictedOption(option_name=name, probability=values[name]) for name in options
        ]
    )
