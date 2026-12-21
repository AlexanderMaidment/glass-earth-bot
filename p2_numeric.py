"""
P2 numeric: a numeric question's members asked for eleven percentiles and the chance beyond each open bound (a
discrete question of up to 40 outcomes: one probability an outcome, numeric.parse_discrete_answer), read
by the bot itself (numeric.parse_numeric_answer, no parsing model), asked once more about an answer it cannot use,
and submitted as a CDF with P2's floors (numeric.to_submission_p2) instead of the six-percentile path's.

The switch is GLASS_EARTH_P2_NUMERIC: unset, blank or false is off, and nothing here runs; true is on; shadow asks
P2 after the run's last live forecast, paid from an allowance of its own (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), and
records what it would have sent apart, never posting it. Any failure on the way ends in the six-percentile path's
forecast (main.py). This module never imports main.py.

What the ledger gets (question_note) is numbers and fixed words only: never the question's text, its unit or the
model's text. A problem message holds the model's own numbers and goes into the re-ask only.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Awaitable, Callable, Sequence

from forecasting_tools import DateQuestion, DiscreteQuestion, MetaculusQuestion, NumericQuestion, Percentile

import numeric
from guardrails import P2NumericDistribution, grid_locations
from spend import SHADOW_ALLOWANCE_ENV, SpendCapReached, money_display

P2_ENV = "GLASS_EARTH_P2_NUMERIC"
P2_FLOOR_ENV = "GLASS_EARTH_P2_EVEN_FLOOR"
# What P2's shadow may spend in a UTC day, apart from the daily cap (spend.ShadowAllowance).
P2_SHADOW_ALLOWANCE_ENV = SHADOW_ALLOWANCE_ENV
# How the allowance may be written: the digits 0 to 9, with a point and a sign if wanted. No exponent, digit
# separator or other script's digits, so that a slip such as 3_00 or 1e3 stops the run in place of allowing
# US$300 or US$1000 a day. At most 4 decimal places (a hundredth of a cent, as the run's lines say amounts).
_PLAIN_AMOUNT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_HUNDREDTH_OF_A_CENT = Decimal("0.0001")
MODES = ("off", "on", "shadow")
# GLASS_EARTH_P2_EVEN_FLOOR: the even share, in percent, and the floor each gives.
EVEN_FLOORS = {"1": 0.01, "2": 0.02, "5": 0.05}
NOTE_VERSION = 1
# A member's result and, when it is not used, why (the ledger note's fixed words). "room" was the daily cap's room
# for the shadow before it had an allowance of its own: old notes keep it, and nothing writes it now. "allowance":
# the shadow's allowance could not hold the member's calls.
RESULTS = ("used", "fell_back", "skipped")
REASONS = ("invalid", "units", "floors", "check", "call", "empty", "cap", "late", "room", "stood_down", "allowance")


class P2SettingError(ValueError):
    """A P2 setting holds a value it cannot take."""


def p2_mode_from_env(override: str | None = None) -> str:
    """GLASS_EARTH_P2_NUMERIC as "off", "on" or "shadow": false, true or shadow in any case, spaces trimmed; unset or blank is off."""
    raw = override if override is not None else os.getenv(P2_ENV)
    if raw is None or not str(raw).strip():
        return "off"
    value = str(raw).strip().lower()
    if value == "false":
        return "off"
    if value == "true":
        return "on"
    if value == "shadow":
        return "shadow"
    raise P2SettingError(f"{P2_ENV} must be true, false or shadow, but it is {raw!r}. Leave it unset for off.")


def p2_even_floor_from_env(override: str | None = None) -> float:
    """GLASS_EARTH_P2_EVEN_FLOOR as 0.01, 0.02 or 0.05: 1, 2 or 5, optionally followed by %; unset or blank is 5."""
    raw = override if override is not None else os.getenv(P2_FLOOR_ENV)
    if raw is None or not str(raw).strip():
        return EVEN_FLOORS["5"]
    value = str(raw).strip()
    if value.endswith("%"):
        value = value[:-1].strip()
    if value not in EVEN_FLOORS:
        raise P2SettingError(
            f"{P2_FLOOR_ENV} must be 1, 2 or 5 (percent), but it is {raw!r}. Leave it unset for 5."
        )
    return EVEN_FLOORS[value]


def p2_shadow_allowance_from_env(override: str | None = None) -> Decimal:
    """
    GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD: what P2's shadow may spend in a UTC day, in US dollars, from an allowance
    of its own, apart from the daily cap (spend.ShadowAllowance). main.py reads it only while the switch is at
    shadow. Unset or blank is US$0.00 (a rule): the switch alone then adds nothing to a day and P2 asks nothing, so
    the shadow spends only once someone names an amount. Below 0, or anything that is not an amount in US dollars
    written in the digits 0 to 9 with at most 4 decimal places (_PLAIN_AMOUNT: a hundredth of a cent), stops the
    run; so does an amount too large to say in the run's lines. This setting is read more strictly than the daily
    cap, since it is the only bound on the shadow's day. There is no upper bound: the daily cap falls to its
    default after its end date (spend.CAP_UNTIL_ENV), so a bound tied to it would stop every run then.
    """
    raw = override if override is not None else os.getenv(P2_SHADOW_ALLOWANCE_ENV)
    if raw is None or not str(raw).strip():
        return Decimal("0")
    text = str(raw).strip()
    amount: Decimal | None = None
    if _PLAIN_AMOUNT.fullmatch(text):
        try:
            amount = Decimal(text)
            if amount != amount.quantize(_HUNDREDTH_OF_A_CENT):  # finer than a hundredth of a cent
                amount = None
        except InvalidOperation:  # too large to say in the run's lines
            amount = None
    if amount is None or amount < 0:
        raise P2SettingError(
            f"{P2_SHADOW_ALLOWANCE_ENV} must be an amount in US dollars, 0 or more, in the digits 0 to 9 with at most "
            f"4 decimal places, such as 3.00, but it is {raw!r}. Leave it unset for 0: P2's shadow then asks nothing."
        )
    # Minus zero is zero.
    return amount if amount != 0 else Decimal("0")


def _percent(fraction: float) -> str:
    return f"{round(fraction * 100, 2):g}%"


def p2_text(mode: str, even_floor: float | None = None, allowance: Decimal | None = None) -> str:
    """The startup line for the switch; at shadow, with the shadow's allowance and so the most a UTC day can spend."""
    if mode == "off":
        return f"P2 numeric: off ({P2_ENV}). Numeric and discrete questions use the six-percentile path, as before."
    share = numeric.even_share(numeric.EVEN_FLOOR_DEFAULT if even_floor is None else even_floor)
    if mode == "on":
        return (
            f"P2 numeric: on ({P2_ENV}): numeric and discrete questions ask for eleven percentiles or one probability "
            f"an outcome, with {_percent(share)} spread evenly ({P2_FLOOR_ENV}); any failure uses the six-percentile path."
        )
    if mode == "shadow":
        text = (
            f"P2 numeric: shadow ({P2_ENV}): P2 is asked after the run's last live forecast and recorded apart, "
            "never posted."
        )
        if allowance is None or allowance <= 0:
            return text + (
                f" Its allowance ({P2_SHADOW_ALLOWANCE_ENV}) is unset or 0, so P2 asks nothing and a UTC day spends "
                "no more than the daily cap allows."
            )
        amount = f"US${money_display(allowance)}"
        return text + (
            f" It is paid from its own allowance of {amount} a UTC day ({P2_SHADOW_ALLOWANCE_ENV}), never from the "
            f"daily cap, so a UTC day may spend up to what the daily cap allows plus {amount}."
        )
    raise P2SettingError(f"Unknown P2 mode {mode!r}")


def bounds_for(question: MetaculusQuestion) -> tuple[numeric.Bounds | None, str | None]:
    """
    The question's range as numeric.Bounds, or None and why: "date" (dates keep their own path), "type" (not a
    numeric or discrete question), "grid" (a continuous question not on the 201-point grid) or "bounds" (no valid
    range). lower_bound and upper_bound are the question's actual bounds, the scale's range_min and range_max; a
    discrete question's are the half-step range (outcomes 0 to 10 on -0.5 to 10.5), with cdf_size - 1 outcomes.
    """
    if isinstance(question, DateQuestion):
        return None, "date"
    if not isinstance(question, NumericQuestion):
        return None, "type"
    discrete = isinstance(question, DiscreteQuestion)
    if not discrete and question.cdf_size != numeric.CONTINUOUS_POINTS:
        return None, "grid"
    if discrete and (not isinstance(question.cdf_size, int) or question.cdf_size < 2):
        return None, "grid"
    try:
        bounds = numeric.Bounds(
            float(question.lower_bound),
            float(question.upper_bound),
            bool(question.open_lower_bound),
            bool(question.open_upper_bound),
            zero_point=None if question.zero_point is None else float(question.zero_point),
            inbound_outcome_count=question.cdf_size - 1 if discrete else None,
        )
    except (numeric.DistributionError, TypeError, ValueError):
        return None, "bounds"
    return bounds, None


def percent_unit(text: str | None) -> bool:
    """Whether a question's unit is percent."""
    unit = (text or "").strip().lower()
    return "%" in unit or "percent" in unit


def caused_by_cap(error: BaseException) -> bool:
    """Whether the daily cap's refusal is this error or anywhere in what caused it."""
    seen = 0
    item: BaseException | None = error
    while item is not None and seen < 10:
        if isinstance(item, SpendCapReached):
            return True
        if isinstance(item, BaseExceptionGroup) and any(caused_by_cap(inner) for inner in item.exceptions):
            return True
        item, seen = item.__cause__ or item.__context__, seen + 1
    return False


def member_note(
    member: int,
    *,
    result: str,
    reason: str | None = None,
    answer: numeric.Answer | None = None,
    asked_again: bool = False,
    first_problem: str | None = None,
) -> dict[str, Any]:
    """One member's part of the ledger note: the answer as read (numbers only) and what became of it."""
    if result not in RESULTS or (reason is not None and reason not in REASONS):
        raise ValueError(f"Unknown result {result!r} or reason {reason!r}")
    if first_problem is not None and first_problem not in numeric.PROBLEM_KINDS:
        raise ValueError(f"Unknown problem kind {first_problem!r}")
    stated = None
    if answer is not None and answer.stated is not None:
        stated = [[p, float(v)] for p, v in sorted(answer.stated.items())]
    return {
        "member": member,
        "stated": stated,
        "pmf": list(answer.pmf) if answer is not None and answer.pmf is not None else None,
        "below": answer.below if answer is not None else None,
        "above": answer.above if answer is not None else None,
        "asked_again": asked_again,
        "first_problem": first_problem,
        "result": result,
        "reason": reason,
    }


@dataclass
class MemberResult:
    """
    One member's P2 forecast. used: whether it stands; heights: its CDF before the floors; submission: its own CDF
    with the floors; reasoning: the answer that was used; note: its part of the ledger note; stand_down: the type of
    an error from a call that was not the cap's refusal (P2 stands down for the run), else None.
    """

    used: bool
    heights: list[float] | None
    submission: list[float] | None
    reasoning: str | None
    note: dict[str, Any]
    stand_down: str | None = None


def read_answer(
    text: str, grid: numeric.Grid, *, percent: bool, unit: str | None = None
) -> tuple[numeric.Answer, Any, tuple[str, str] | None]:
    """
    The answer as read, what its CDF is built from (None when it cannot be used) and its problem: for percentiles,
    the points with the stated tails; for one probability an outcome (numeric.answer_kind), the answer itself. unit is
    the question's unit ("" for none, None when not known), which the answer's Unit line is checked against. Values
    with a % sign after each one (Answer.marked) are percents as written: the percent rule does not read them as shares.
    """
    if numeric.answer_kind(grid.bounds) == "pmf":
        answer = numeric.parse_discrete_answer(text, grid)
        if answer.problem is not None or answer.pmf is None:
            return answer, None, answer.problem
        problem = numeric.discrete_problem(answer.pmf, grid, below=answer.below or 0.0, above=answer.above or 0.0)
        if problem is not None and problem[0] != "range":
            return answer, None, problem
        fault = "; ".join(numeric.missing_tails(grid.bounds, answer.below, answer.above)) or None
        problem = numeric.with_fault(problem, "tails", fault)
        return answer, answer, numeric.with_fault(problem, "labels", numeric.label_fault(text, grid))
    answer = numeric.parse_numeric_answer(text, grid.bounds, unit)
    if answer.problem is not None or answer.stated is None:
        return answer, None, answer.problem
    points, problem = numeric.answer_problem(
        answer.stated, grid, below=answer.below, above=answer.above, percent=percent and not answer.marked
    )
    return answer, points, problem


class ReaskNotMade(Exception):
    """Raised by ask_member's `ask` in place of a re-ask it does not make: the member stands as if none was allowed."""


async def ask_member(
    ask: Callable[[Any], Awaitable[str]],
    prompt: str,
    grid: numeric.Grid,
    *,
    member: int,
    even_floor: float,
    percent: bool,
    unit_text: str | None,
    may_reask: Callable[[], bool],
    stands_down: Callable[[BaseException], bool] = lambda error: not caused_by_cap(error),
) -> MemberResult:
    """
    One member's P2 forecast. The first call's exception propagates (the caller notes it). An answer with a problem
    is asked about once, when may_reask() allows: the prompt, the first answer and the re-ask, as three messages. An
    exception from the re-ask counts as an invalid second answer, and stands P2 down when stands_down(error), unless the
    first answer had only a fault in its lines (numeric.LINE_KINDS). An answer
    that raises while it is read is invalid too (never a failed call). settle_kinds picks the answer; its CDF gets P2's
    floors (to_submission_p2). When the floors refuse the re-ask's answer, a first answer whose only problem was soft
    (numeric.SOFT_KINDS) is used instead; a refusal of every usable answer is "floors". When the re-ask's answer is used, the reasoning
    published is the first answer followed by the second. On a question in percent, a first answer whose values all
    lie between 0 and 1 can be shares of 1 or a right answer under 1% where the range holds both
    (numeric.unsure_percent_median): its re-ask names both readings, and a second answer without a % sign after each
    value is a units problem, so that P2 never picks a reading for the model.
    """
    question_unit = unit_text or ""

    def read(text: str) -> tuple[numeric.Answer, Any, tuple[str, str] | None]:
        try:
            return read_answer(text, grid, percent=percent, unit=question_unit)
        except Exception:
            return numeric.Answer(None, None, None, None, None), None, ("invalid", "the answer could not be read")

    first = await ask(prompt)
    answer, points, problem = read(first)
    first_kind = problem[0] if problem is not None else None
    # R3-2 on 0 to 100: the percent rule's slip, and a right answer under 1%, look the same (the median as written).
    unsure: float | None = None
    if percent and first_kind == "units" and answer.problem is None and answer.stated is not None and not answer.marked:
        unsure = numeric.unsure_percent_median(answer.stated, grid.bounds)
    asked_again = False
    second_answer: numeric.Answer | None = None
    second_points: dict[float, float] | None = None
    second_problem: tuple[str, str] | None = None
    second_text: str | None = None
    stand_down: str | None = None
    if problem is not None and may_reask():
        asked_again = True
        reask = numeric.reask_text(problem, grid.bounds, latest=None, unit=unit_text, percent_median=unsure)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": first},
            {"role": "user", "content": reask},
        ]
        try:
            second_text = await ask(messages)
        except asyncio.CancelledError:
            raise
        except ReaskNotMade:
            asked_again = False
        except Exception as error:
            second_problem = ("invalid", "the second answer could not be had")
            # A fault in the lines alone is asked about for the better: that call's failure costs no other question.
            if first_kind not in numeric.LINE_KINDS and stands_down(error):
                stand_down = type(error).__name__
        else:
            second_answer, second_points, second_problem = read(second_text)
            usable = second_problem is None or second_problem[0] in numeric.SOFT_KINDS
            if unsure is not None and usable and second_answer.stated is not None and not second_answer.marked:
                # Asked which reading it means, the model did not say: a reading P2 picked could be wrong by 100 times.
                second_points = None
                second_problem = (
                    "units", "the values have no % sign after each, so which reading they take is not known"
                )
    second_kind = second_problem[0] if second_problem is not None else None
    choice = numeric.settle_kinds(first_kind, second_kind, asked_again)
    if choice == "drop":
        why = second_kind if asked_again else first_kind
        note = member_note(
            member,
            result="fell_back",
            reason=why,
            answer=second_answer if second_answer is not None else answer,
            asked_again=asked_again,
            first_problem=first_kind,
        )
        return MemberResult(False, None, None, None, note, stand_down)
    # The answers to try, in order: the one settle_kinds picked, then a first answer whose only problem was soft.
    tries: list[tuple[numeric.Answer, Any, str]] = []
    if choice == "second":
        assert second_answer is not None and second_text is not None
        tries.append((second_answer, second_points, f"{first.rstrip()}\n\n{second_text.lstrip()}"))
        if first_kind in numeric.SOFT_KINDS and points is not None:
            tries.append((answer, points, first))
    else:
        tries.append((answer, points, first))
    for tried, tried_points, text in tries:
        try:
            if isinstance(tried_points, numeric.Answer):
                heights = numeric.cdf_from_pmf(
                    tried_points.pmf, grid, below=tried_points.below or 0.0, above=tried_points.above or 0.0
                )
            else:
                heights = numeric.cdf_from_percentiles(tried_points, grid)
            submission = numeric.to_submission_p2(heights, grid, even_floor=even_floor)
        except numeric.DistributionError:
            continue
        note = member_note(member, result="used", answer=tried, asked_again=asked_again, first_problem=first_kind)
        return MemberResult(True, heights, submission, text, note, stand_down)
    note = member_note(
        member, result="fell_back", reason="floors", answer=tries[0][0], asked_again=asked_again, first_problem=first_kind
    )
    return MemberResult(False, None, None, None, note, stand_down)


def p2_distribution(
    cdf: Sequence[float],
    question: NumericQuestion,
    *,
    even_floor: float,
    member_heights: Sequence[float] | None,
    members: int = 1,
) -> P2NumericDistribution:
    """A P2 CDF as the forecast that is submitted, on the question's grid as forecasting-tools lays it out."""
    size = len(cdf)
    values = grid_locations(question, size)
    return P2NumericDistribution(
        declared_percentiles=[Percentile(percentile=float(h), value=v) for h, v in zip(cdf, values)],
        open_upper_bound=question.open_upper_bound,
        open_lower_bound=question.open_lower_bound,
        upper_bound=question.upper_bound,
        lower_bound=question.lower_bound,
        zero_point=question.zero_point,
        cdf_size=size,
        standardize_cdf=False,
        is_date=False,
        even_floor=numeric.even_share(even_floor),
        member_heights=None if member_heights is None else [float(h) for h in member_heights],
        members=members,
    )


def pooled(
    predictions: Sequence[P2NumericDistribution], question: NumericQuestion, grid: numeric.Grid, even_floor: float
) -> P2NumericDistribution:
    """
    The members' P2 forecasts as one: the mean of their CDFs before the floors, then the floors once
    (numeric.pooled_submission). With one member this is that member's own submission.
    """
    heights = []
    for prediction in predictions:
        if not isinstance(prediction, P2NumericDistribution) or prediction.member_heights is None:
            raise numeric.DistributionError("Only P2 forecasts with their heights can be pooled")
        heights.append(prediction.member_heights)
    members = [numeric.Member(list(h), False, None) for h in heights]
    submission = numeric.pooled_submission(members, grid, even_floor=even_floor)
    return p2_distribution(
        submission, question, even_floor=even_floor, member_heights=numeric.mixture(heights), members=len(heights)
    )


def question_note(
    mode: str,
    even_floor: float,
    members: Sequence[dict[str, Any]],
    *,
    used: bool,
    cdf: Sequence[float] | None = None,
    answer: str = "percentiles",
) -> dict[str, Any]:
    """The ledger's "p2" field for one question (version 1): numbers and fixed words only."""
    return {
        "version": NOTE_VERSION,
        "mode": mode,
        "even_floor": numeric.even_share(even_floor),
        "answer": answer,
        "used": used,
        "cdf": None if cdf is None else [float(v) for v in cdf],
        "members": sorted((dict(m) for m in members), key=lambda m: m["member"]),
    }
