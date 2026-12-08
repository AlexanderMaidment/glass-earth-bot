"""
The PT-A read-out: does the research loop forecast better than the live path?

PT-A is a paired test in shadow. The live path posts on each question of a
MiniBench round as it always does. The research loop then forecasts the same
question inside its open window and writes its forecast to a sealed shadow
log; it posts nothing. A separate step, not built here, opens the records of
questions that have resolved and writes a pairs file: one line per question
the live path posted on, with the probability each forecast gave to the
outcome. This module reads that file and applies the test's rule, which was
fixed before the test (rule):

- FAIL: at least 40 resolved pairs and a mean paired gain at or under 0.
- PASS: at least 40 resolved pairs, the gate's lower bound for the mean
  paired gain above 0, the loop completed inside the window on at least 95%
  of questions, and a mean loop cost at or under US$1.50 a question.
- OPEN: anything else. Then the second round runs, and the same rule is
  applied to both rounds pooled.
FAIL is checked first. An OPEN read-out lists each condition it did not meet.

The paired gain on a question is 100 x k x ln(p_loop / p_live), each p being
the probability that forecast gave to the outcome, with k = 1 for yes/no and
multiple choice and k = 0.5 for numeric, discrete and date questions. It is
the difference of the two forecasts' spot peer scores: the other forecasters
cancel. A p under 1e-12 counts as 1e-12, only to keep the log finite.

The gate is the setting GLASS_EARTH_PTA_GATE, or --gate, which overrides it.
Both rules are written here; the gate is fixed before the first read-out.
- two_sided_95 (the default): the two-sided 95% interval of the mean gain is
  above 0, that is draws[100] of the 4,000 sorted draws, counted from 0, is
  above 0. The interval's top is draws[3899].
- one_sided_80: the one-sided 80% lower bound, draws[800], is above 0.

The interval is a bootstrap over questions that keeps each question group
together. Whole groups are drawn with replacement, as many as there are,
4,000 times from random.Random(20261208) (rule). Each draw is the mean gain
over the questions of the groups drawn. A group is the pair's round and its
group text, which is the post id unless the pairs file says otherwise. So the
questions of one post move together, and a post seen in two rounds is two
groups.

What counts (rule):
- Annulled and ambiguous questions, and questions the live path did not post
  on, are left out of everything.
- Completion is the share of the other questions whose loop completed. A loop
  that failed, ran over 20 minutes, finished after the close, did not start or
  was not due is a completion failure. A completed line whose loop_seconds is
  over 1,200 counts as an overrun.
- The mean cost is the loop cost over the questions the loop started
  (completed, failed, late or overrun). A started question whose cost is
  unknown counts at US$1.50.
- The mean gain takes the resolved questions whose loop completed, and only
  those.

Forecasts of resolved questions only. A line for a question that has not
resolved may give its loop status and cost, which count in completion and
cost, but never a forecast: a line that does is refused, and the read-out
stops. p_at_outcome refuses a forecast with no outcome in the same way.

The pairs file is JSON Lines, one object a line, with these fields and no
others:
- round: the round's number, a whole number from 1;
- question_id and post_id: whole numbers;
- group: text, or null or absent for the post id;
- qtype: binary, multiple_choice, numeric, discrete or date;
- resolution: resolved, annulled, ambiguous or unresolved;
- p_live and p_loop: the probability each forecast gave the outcome, from 0
  to 1, or null; only a resolved question may have them;
- live_posted: true or false;
- loop_status: completed, failed, late, overrun, not_started or not_due;
- loop_cost_usd: text such as "0.6123", or null or "Unknown" when unknown;
- loop_seconds: a number, or null;
- loop_fingerprint: the loop prompt's fingerprint, 12 lowercase hex
  characters, or null.

The output is a short plain report for each round and for the rounds pooled,
and with --out a JSON file of the same numbers. Both hold only numbers, ids
and fixed words, never question text.

    python scripts/pta_readout.py --pairs <pairs.jsonl> [--gate one_sided_80] [--out <readout.json>]

The formulas are ported from the project's arena scoring code (k_of,
paired_gain, the bucket functions, p_at_bucket and the bootstrap's index
rule). That code restates Metaculus's scoring rules from the site's own code
(github.com/Metaculus/metaculus, BSD 2-Clause, Copyright (c) 2024 Metaculus):
scoring/score_math.py and utils/the_math/formulas.py. They are restated here,
not copied. This module is pure standard library: no network, no key, no
model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from dataclasses import asdict, dataclass
from decimal import ROUND_UP, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

GATE_ENV = "GLASS_EARTH_PTA_GATE"
GATES = ("two_sided_95", "one_sided_80")
DEFAULT_GATE = "two_sided_95"
MIN_PAIRS = 40  # (rule) resolved pairs
COMPLETION_NEEDED = Decimal("0.95")  # (rule) of the questions in the sample
MEAN_COST_LIMIT_USD = Decimal("1.50")  # (rule) a question the loop started
LOOP_WALL_S = 1200  # (rule) 20 minutes a question
DRAWS = 4000  # (rule)
SEED = 20261208  # (rule)

QTYPES = ("binary", "multiple_choice", "numeric", "discrete", "date")
CONTINUOUS = ("numeric", "discrete", "date")
DEFAULT_INBOUND = 200  # (rule) the site's buckets inside a range unless a question says otherwise
P_FLOOR = 1e-12  # only to keep log() finite on a forecast the site would have refused
RESOLUTIONS = ("resolved", "annulled", "ambiguous", "unresolved")
NO_OUTCOME = ("annulled", "ambiguous")
LOOP_STATUSES = ("completed", "failed", "late", "overrun", "not_started", "not_due")
STARTED = ("completed", "failed", "late", "overrun")
UNKNOWN_COST = "Unknown"  # how spend.py writes a cost it does not know
PAIR_FIELDS = (
    "round",
    "question_id",
    "post_id",
    "group",
    "qtype",
    "resolution",
    "p_live",
    "p_loop",
    "live_posted",
    "loop_status",
    "loop_cost_usd",
    "loop_seconds",
    "loop_fingerprint",
)
REQUIRED_FIELDS = ("round", "question_id", "post_id", "qtype", "resolution", "live_posted", "loop_status")
POOLED = "pooled"
GATE_RULES = {
    "two_sided_95": "PASS needs the two-sided 95% interval of the mean gain above 0",
    "one_sided_80": "PASS needs the one-sided 80% lower bound of the mean gain above 0",
}
GATE_UNMET = {
    "two_sided_95": "the two-sided 95% interval is not above 0",
    "one_sided_80": "the one-sided 80% lower bound is not above 0",
}

_AMOUNT = re.compile(r"[0-9]+(\.[0-9]+)?")
_FINGERPRINT = re.compile(r"[0-9a-f]{12}")
_OPTION_INDEX = re.compile(r"0|[1-9][0-9]*")


class ReadOutError(ValueError):
    """A pairs file, a pair or a forecast the read-out cannot use, so it stops. No message holds a forecast."""


class UnresolvedRefused(ReadOutError):
    """A forecast of a question that has not resolved. The read-out refuses to read it, and stops."""


class GateSettingError(ReadOutError):
    """GLASS_EARTH_PTA_GATE, or --gate, has a value the read-out cannot use, so it stops."""


# ---------------------------------------------------------------- the scoring formulas


def k_of(qtype: str) -> float:
    """1 for yes/no and multiple choice, 1/2 for numeric, discrete and date."""
    return 0.5 if qtype in CONTINUOUS else 1.0


def paired_gain(p_loop: float, p_live: float, qtype: str) -> float:
    """
    The loop against the live path on one question: 100 x k x ln(p_loop / p_live),
    with each p floored at 1e-12. The other forecasters cancel, so this is the
    difference of the two spot peer scores.
    """
    if qtype not in QTYPES:
        raise ReadOutError(f"qtype must be one of {', '.join(QTYPES)}")
    return 100.0 * k_of(qtype) * (math.log(max(p_loop, P_FLOOR)) - math.log(max(p_live, P_FLOOR)))


def unscaled_location(
    value: float, range_min: float, range_max: float, zero_point: float | None = None
) -> float:
    """A value on the question's own scale placed on 0..1 (the site's scaled_location_to_unscaled_location).
    With a zero point the scale is logarithmic."""
    if zero_point is not None:
        deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
        return (
            math.log((value - range_min) * (deriv_ratio - 1.0) + (range_max - range_min))
            - math.log(range_max - range_min)
        ) / math.log(deriv_ratio)
    return (value - range_min) / (range_max - range_min)


def bucket_of_unscaled(u: float, n_inbound: int = DEFAULT_INBOUND) -> int:
    """The site's unscaled_location_to_bucket_index: 0 below the range, 1..N inside, N + 1 above.
    A value at the lower bound is in bucket 1; a value at the upper bound is in bucket N."""
    if u < 0:
        return 0
    if u > 1:
        return n_inbound + 1
    if u == 1:
        return n_inbound
    return max(int(u * n_inbound + 1 - 1e-10), 1)


def continuous_bucket(
    resolution: Any,
    range_min: float,
    range_max: float,
    zero_point: float | None = None,
    n_inbound: int = DEFAULT_INBOUND,
) -> int:
    """The site's string_location_to_bucket_index for a numeric, discrete or date question. `resolution`
    is a number (as text or not), "below_lower_bound" or "above_upper_bound"."""
    if resolution == "below_lower_bound":
        return 0
    if resolution == "above_upper_bound":
        return n_inbound + 1
    value = float(resolution)
    if value < range_min:
        return 0
    if value > range_max:
        return n_inbound + 1
    return bucket_of_unscaled(unscaled_location(value, range_min, range_max, zero_point), n_inbound)


def p_at_bucket(cdf: Sequence[float], bucket: int) -> float:
    """The forecast's probability for one bucket: cdf[0] below the range, 1 - cdf[-1] above it, and
    cdf[b] - cdf[b - 1] for bucket b inside it."""
    n = len(cdf)  # N + 1
    if bucket <= 0:
        return cdf[0]
    if bucket >= n:
        return 1.0 - cdf[-1]
    return cdf[bucket] - cdf[bucket - 1]


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_probability(value: Any) -> bool:
    return _is_number(value) and 0 <= value <= 1


def _check_outcome(resolution: Any) -> None:
    """Refuse a forecast with no outcome: an unresolved question, or an annulled or ambiguous one."""
    if resolution is None or resolution == "unresolved":
        raise UnresolvedRefused("the question has not resolved, so its forecast is not read")
    if resolution in NO_OUTCOME:
        raise ReadOutError(f"an {resolution} question has no outcome to read a forecast at")


def _probability(value: Any, name: str) -> float:
    if not _is_probability(value):
        raise ReadOutError(f"{name} must be a probability from 0 to 1")
    return float(value)


def _option_index(resolution: Any) -> str:
    if _is_whole(resolution) and resolution >= 0:
        return str(resolution)
    if isinstance(resolution, str) and _OPTION_INDEX.fullmatch(resolution):
        return resolution
    raise ReadOutError('a multiple choice outcome is its option index as text ("0", "1", ...)')


def _continuous_outcome(resolution: Any) -> float | str:
    if resolution in ("below_lower_bound", "above_upper_bound"):
        return resolution
    if _is_number(resolution):
        return float(resolution)
    if isinstance(resolution, str):
        try:
            value = float(resolution)
        except ValueError:
            value = math.nan
        if math.isfinite(value):
            return value
    raise ReadOutError('a continuous outcome is a number, "below_lower_bound" or "above_upper_bound"')


def _check_cdf(cdf: Any) -> list[float]:
    if (
        not isinstance(cdf, (list, tuple))
        or len(cdf) < 2
        or not all(_is_probability(height) for height in cdf)
        or any(later < earlier for earlier, later in zip(cdf, cdf[1:]))
    ):
        raise ReadOutError("continuous_cdf must be at least 2 heights from 0 to 1 that never fall")
    return [float(height) for height in cdf]


def _bound(value: Any, name: str) -> float:
    if not _is_number(value):
        raise ReadOutError(f"{name} must be a number")
    return float(value)


def p_at_outcome(
    forecast: Mapping[str, Any],
    qtype: str,
    resolution: Any,
    *,
    range_min: float | None = None,
    range_max: float | None = None,
    zero_point: float | None = None,
) -> float:
    """
    The probability a forecast gave to what happened, as the site scores it.
    `forecast` is the payload the site is sent, as a sealed record keeps it
    (final_forecast). The resolution is:
    - binary: "yes" or "no", read from probability_yes;
    - multiple choice: the outcome's option index as text ("0", "1", ...),
      read from probability_yes_per_category, which a sealed record keys by
      option index;
    - numeric, discrete and date: the outcome's value, "below_lower_bound" or
      "above_upper_bound", placed in a bucket of continuous_cdf. The cdf has
      N + 1 heights, so N = len(cdf) - 1 buckets lie inside the range. For a
      date question the outcome and the bounds are Unix seconds.
    A question that has not resolved (resolution None or "unresolved") is
    refused with UnresolvedRefused, before the forecast is looked at. An
    annulled or ambiguous question has no outcome, so it is refused too.
    """
    _check_outcome(resolution)
    if qtype not in QTYPES:
        raise ReadOutError(f"qtype must be one of {', '.join(QTYPES)}")
    if not isinstance(forecast, Mapping):
        raise ReadOutError("the forecast must be a payload such as {\"probability_yes\": 0.3}")
    if qtype == "binary":
        p_yes = _probability(forecast.get("probability_yes"), "probability_yes")
        if resolution == "yes":
            return p_yes
        if resolution == "no":
            return 1.0 - p_yes
        raise ReadOutError('a yes/no outcome is "yes" or "no"')
    if qtype == "multiple_choice":
        shares = forecast.get("probability_yes_per_category")
        if not isinstance(shares, Mapping):
            raise ReadOutError("a multiple choice forecast needs probability_yes_per_category")
        index = _option_index(resolution)
        if index not in shares:
            raise ReadOutError("the outcome's option index is not in the forecast")
        return _probability(shares[index], "probability_yes_per_category")
    cdf = _check_cdf(forecast.get("continuous_cdf"))
    low, high = _bound(range_min, "range_min"), _bound(range_max, "range_max")
    if not low < high:
        raise ReadOutError("range_min must be under range_max")
    zero = None if zero_point is None else _bound(zero_point, "zero_point")
    place = _continuous_outcome(resolution)
    try:
        bucket = continuous_bucket(place, low, high, zero, n_inbound=len(cdf) - 1)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise ReadOutError("the question's range and zero point cannot place the outcome") from None
    return p_at_bucket(cdf, bucket)


# ---------------------------------------------------------------- the bootstrap


def cluster_bootstrap(
    groups: Sequence[Sequence[float]], *, draws: int = DRAWS, seed: int = SEED
) -> list[float]:
    """
    The sorted bootstrap draws of the mean gain, each group kept whole. With
    G groups, each draw picks G groups with replacement
    (random.Random(seed).choice) and takes the sum of their gains over the
    count of their questions. With one question a group this gives the
    project's arena bootstrap draw for draw.
    """
    sizes = [(sum(group), len(group)) for group in groups]
    if not sizes or any(count == 0 for _, count in sizes):
        raise ReadOutError("the bootstrap needs at least one group and no empty group")
    rnd = random.Random(seed)
    count = len(sizes)
    out = []
    for _ in range(draws):
        picked = [rnd.choice(sizes) for _ in range(count)]
        out.append(sum(total for total, _ in picked) / sum(size for _, size in picked))
    return sorted(out)


def interval_two_sided_95(draws: Sequence[float]) -> tuple[float, float]:
    """The two-sided 95% interval from sorted draws: draws[100] and draws[3899] of 4,000
    (rule: the arena's index rule, int(0.025 x n) and int(0.975 x n) - 1)."""
    n = len(draws)
    return draws[n // 40], draws[n * 39 // 40 - 1]


def lower_one_sided_80(draws: Sequence[float]) -> float:
    """The one-sided 80% lower bound from sorted draws: draws[800] of 4,000 (rule: int(0.2 x n))."""
    return draws[len(draws) // 5]


# ---------------------------------------------------------------- the pairs


def _check_forecast_has_outcome(resolution: Any, has_forecast: bool, round_no: Any, question_id: Any) -> None:
    """A forecast is read only for a resolved question. Checked before any forecast number is read."""
    if not has_forecast:
        return
    # The message names the round and question only when they are numbers, so it can hold no other text.
    which = (
        f"round {round_no}, question {question_id}"
        if _is_whole(round_no) and _is_whole(question_id)
        else "a question"
    )
    if resolution == "unresolved":
        raise UnresolvedRefused(
            f"{which} has not resolved, so its forecast is not read; "
            "the read-out reads forecasts of resolved questions only"
        )
    if resolution in NO_OUTCOME:
        raise ReadOutError(f"{which} was {resolution}: with no outcome it can have no p_live or p_loop")


@dataclass(frozen=True)
class Pair:
    """One question of a round, as the pairs file gives it (see the top of this file). A pair that
    breaks a rule cannot be made: it raises ReadOutError, or UnresolvedRefused for a forecast of a
    question that has not resolved."""

    round: int
    question_id: int
    post_id: int
    group: str
    qtype: str
    resolution: str
    p_live: float | None
    p_loop: float | None
    live_posted: bool
    loop_status: str
    loop_cost_usd: Decimal | None  # None when the cost is not known
    loop_seconds: float | None
    loop_fingerprint: str | None

    def __post_init__(self) -> None:
        for name in ("round", "question_id", "post_id"):
            if not _is_whole(getattr(self, name)) or getattr(self, name) < 1:
                raise ReadOutError(f"{name} must be a whole number from 1")
        if self.resolution not in RESOLUTIONS:
            raise ReadOutError(f"resolution must be one of {', '.join(RESOLUTIONS)}")
        _check_forecast_has_outcome(
            self.resolution, self.p_live is not None or self.p_loop is not None, self.round, self.question_id
        )
        if not isinstance(self.group, str) or not self.group:
            raise ReadOutError("group must be text")
        if self.qtype not in QTYPES:
            raise ReadOutError(f"qtype must be one of {', '.join(QTYPES)}")
        for name in ("p_live", "p_loop"):
            if getattr(self, name) is not None and not _is_probability(getattr(self, name)):
                raise ReadOutError(f"{name} must be a probability from 0 to 1, or null")
        if not isinstance(self.live_posted, bool):
            raise ReadOutError("live_posted must be true or false")
        if self.loop_status not in LOOP_STATUSES:
            raise ReadOutError(f"loop_status must be one of {', '.join(LOOP_STATUSES)}")
        if (
            self.resolution == "resolved"
            and self.live_posted
            and self.loop_status == "completed"
            and (self.p_live is None or self.p_loop is None)
        ):
            raise ReadOutError(
                f"question {self.question_id} resolved and its loop completed, so it needs p_live and p_loop"
            )
        cost = self.loop_cost_usd
        if cost is not None and (not isinstance(cost, Decimal) or not cost.is_finite() or cost < 0):
            raise ReadOutError("loop_cost_usd must be an amount from 0, or unknown")
        if self.loop_seconds is not None and (not _is_number(self.loop_seconds) or self.loop_seconds < 0):
            raise ReadOutError("loop_seconds must be a number from 0, or null")
        fingerprint = self.loop_fingerprint
        if fingerprint is not None and (not isinstance(fingerprint, str) or not _FINGERPRINT.fullmatch(fingerprint)):
            raise ReadOutError("loop_fingerprint must be 12 lowercase hex characters, or null")


def cost_from_text(value: Any) -> Decimal | None:
    """A loop cost as the pairs file gives it: text such as "0.6123", or null or "Unknown" (None)."""
    if value is None or value == UNKNOWN_COST:
        return None
    if isinstance(value, str) and _AMOUNT.fullmatch(value):
        return Decimal(value)
    raise ReadOutError(f'loop_cost_usd must be text such as "0.6123", or null or "{UNKNOWN_COST}"')


def pair_from_json(value: Any, *, line: int | None = None) -> Pair:
    """One pair from one parsed line of the pairs file. Errors name the line, never a forecast."""
    where = "a pair" if line is None else f"pairs line {line}"
    try:
        if not isinstance(value, dict):
            raise ReadOutError("it is not a JSON object")
        unknown = sorted(str(name)[:30] for name in value if name not in PAIR_FIELDS)
        if unknown:
            raise ReadOutError("it has fields the read-out does not know: " + ", ".join(unknown[:3]))
        missing = [name for name in REQUIRED_FIELDS if name not in value]
        if missing:
            raise ReadOutError("it has no " + ", ".join(missing))
        # The refusal comes first, before any other field of the line is used.
        _check_forecast_has_outcome(
            value["resolution"],
            value.get("p_live") is not None or value.get("p_loop") is not None,
            value["round"],
            value["question_id"],
        )
        group = value.get("group")
        return Pair(
            round=value["round"],
            question_id=value["question_id"],
            post_id=value["post_id"],
            group=str(value["post_id"]) if group is None else group,
            qtype=value["qtype"],
            resolution=value["resolution"],
            p_live=value.get("p_live"),
            p_loop=value.get("p_loop"),
            live_posted=value["live_posted"],
            loop_status=value["loop_status"],
            loop_cost_usd=cost_from_text(value.get("loop_cost_usd")),
            loop_seconds=value.get("loop_seconds"),
            loop_fingerprint=value.get("loop_fingerprint"),
        )
    except ReadOutError as error:
        raise type(error)(f"{where}: {error}") from None


def _no_constant(name: str) -> Any:
    raise ReadOutError(f"{name} is not a number the read-out takes")


def _check_unique(pairs: Sequence[Pair]) -> None:
    seen: set[tuple[int, int]] = set()
    for pair in pairs:
        if not isinstance(pair, Pair):
            raise ReadOutError("the read-out takes Pair objects")
        key = (pair.round, pair.question_id)
        if key in seen:
            raise ReadOutError(f"round {pair.round}, question {pair.question_id} is given twice")
        seen.add(key)


def read_pairs(path: Path | str) -> list[Pair]:
    """Every pair in a pairs file, in order. A line the read-out cannot use stops it (ReadOutError);
    a forecast of a question that has not resolved is refused (UnresolvedRefused)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReadOutError("there is no pairs file at the path given") from None
    except (OSError, UnicodeDecodeError):
        raise ReadOutError("the pairs file cannot be read as UTF-8 text") from None
    pairs = []
    # JSON Lines ends a line at "\n" only (a "\r" before it is JSON white space), so a line break
    # character inside a JSON string, such as U+2028, never splits a line.
    for number, raw in enumerate(text.split("\n"), start=1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw, parse_constant=_no_constant)
        except json.JSONDecodeError:
            raise ReadOutError(f"pairs line {number} is not JSON") from None
        except ReadOutError as error:
            raise ReadOutError(f"pairs line {number}: {error}") from None
        pairs.append(pair_from_json(value, line=number))
    _check_unique(pairs)
    return pairs


# ---------------------------------------------------------------- the read-out


@dataclass(frozen=True)
class ReadOut:
    """The read-out of one round, or of rounds pooled. Counts are of questions."""

    gate: str
    rounds: tuple[int, ...]
    n_read: int  # lines read
    n_not_posted: int  # left out: the live path did not post
    n_annulled: int  # left out: annulled or ambiguous
    n_posted: int  # the sample: posted, not annulled or ambiguous
    statuses: dict[str, int]  # the sample by loop status, as the rule counts it
    n_completed: int
    n_started: int
    n_unresolved: int  # in the sample, not resolved yet
    n_pairs: int  # resolved, with a completed loop: the mean's questions
    n_groups: int
    mean_gain: float | None
    two_sided_95: tuple[float, float] | None
    one_sided_80_lower: float | None
    share_above_zero: float | None
    completion: float | None
    total_cost_usd: Decimal
    mean_cost_usd: Decimal | None
    fingerprints: list[str]
    verdict: str
    reasons: list[str]


def counted_status(pair: Pair) -> str:
    """The loop status the rule counts: a completed loop that ran over 20 minutes is an overrun."""
    if pair.loop_status == "completed" and pair.loop_seconds is not None and pair.loop_seconds > LOOP_WALL_S:
        return "overrun"
    return pair.loop_status


def pair_gain(pair: Pair) -> float:
    """A resolved pair's paired gain."""
    if pair.p_live is None or pair.p_loop is None:
        raise ReadOutError(f"question {pair.question_id} has no p_live or no p_loop")
    return paired_gain(pair.p_loop, pair.p_live, pair.qtype)


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _percent_down(numerator: int, denominator: int) -> str:
    """numerator / denominator as a percentage, cut (not rounded) to two places, so 94.999% never shows as 95.00%."""
    hundredths = numerator * 10000 // denominator
    return f"{hundredths // 100}.{hundredths % 100:02d}%"


def _usd_up(amount: Decimal) -> str:
    """An amount raised (not rounded) to a hundredth of a cent, so a mean just over US$1.50 never shows as 1.5000."""
    return f"US${amount.quantize(Decimal('0.0001'), rounding=ROUND_UP)}"


def read_out(pairs: Sequence[Pair], *, gate: str = DEFAULT_GATE) -> ReadOut:
    """The read-out of the pairs given, under the gate (see the top of this file)."""
    if gate not in GATES:
        raise GateSettingError(f"the gate must be {GATES[0]} or {GATES[1]}")
    pairs = list(pairs)
    _check_unique(pairs)
    sample = [pair for pair in pairs if pair.live_posted and pair.resolution not in NO_OUTCOME]
    statuses = {status: 0 for status in LOOP_STATUSES}
    for pair in sample:
        statuses[counted_status(pair)] += 1
    completed = [pair for pair in sample if counted_status(pair) == "completed"]
    started = [pair for pair in sample if counted_status(pair) in STARTED]
    total_cost = sum(
        (MEAN_COST_LIMIT_USD if pair.loop_cost_usd is None else pair.loop_cost_usd for pair in started), Decimal(0)
    )

    # The mean's questions, by group. Groups and the questions in each are sorted, so the order of the
    # lines never changes a draw.
    by_group: dict[tuple[int, str], list[tuple[int, float]]] = {}
    for pair in completed:
        if pair.resolution == "resolved":
            by_group.setdefault((pair.round, pair.group), []).append((pair.question_id, pair_gain(pair)))
    groups = [[gain for _, gain in sorted(by_group[key])] for key in sorted(by_group)]
    gains = [gain for group in groups for gain in group]
    mean_gain = math.fsum(gains) / len(gains) if gains else None
    two_sided = one_sided = share = None
    if groups:
        draws = cluster_bootstrap(groups)
        two_sided = interval_two_sided_95(draws)
        one_sided = lower_one_sided_80(draws)
        share = sum(1 for draw in draws if draw > 0) / len(draws)

    completion_met = bool(sample) and Fraction(len(completed), len(sample)) >= Fraction(COMPLETION_NEEDED)
    cost_met = bool(started) and total_cost <= MEAN_COST_LIMIT_USD * len(started)
    lower = None if two_sided is None else (two_sided[0] if gate == "two_sided_95" else one_sided)
    reasons: list[str] = []
    if mean_gain is not None and len(gains) >= MIN_PAIRS and mean_gain <= 0:
        verdict = "FAIL"
        reasons.append(f"the mean gain {_signed(mean_gain)} is at or under 0 on {len(gains)} resolved pairs")
    else:
        if len(gains) < MIN_PAIRS:
            reasons.append(f"{len(gains)} resolved pairs, under {MIN_PAIRS}")
        if lower is None:
            reasons.append("no interval, with no resolved pairs")
        elif lower <= 0:
            reasons.append(GATE_UNMET[gate])
        if not sample:
            reasons.append("no question in the sample")
        elif not completion_met:
            reasons.append(
                f"completion {len(completed)} of {len(sample)} ({_percent_down(len(completed), len(sample))}) "
                "is under 95%"
            )
        if not started:
            reasons.append("no loop started, so there is no mean cost")
        elif not cost_met:
            reasons.append(f"the mean cost {_usd_up(total_cost / len(started))} is over US$1.50")
        verdict = "OPEN" if reasons else "PASS"
    return ReadOut(
        gate=gate,
        rounds=tuple(sorted({pair.round for pair in pairs})),
        n_read=len(pairs),
        n_not_posted=sum(1 for pair in pairs if not pair.live_posted),
        n_annulled=sum(1 for pair in pairs if pair.live_posted and pair.resolution in NO_OUTCOME),
        n_posted=len(sample),
        statuses=statuses,
        n_completed=len(completed),
        n_started=len(started),
        n_unresolved=sum(1 for pair in sample if pair.resolution == "unresolved"),
        n_pairs=len(gains),
        n_groups=len(groups),
        mean_gain=mean_gain,
        two_sided_95=two_sided,
        one_sided_80_lower=one_sided,
        share_above_zero=share,
        completion=len(completed) / len(sample) if sample else None,
        total_cost_usd=total_cost,
        mean_cost_usd=total_cost / len(started) if started else None,
        fingerprints=sorted({pair.loop_fingerprint for pair in started if pair.loop_fingerprint is not None}),
        verdict=verdict,
        reasons=reasons,
    )


def read_out_rounds(pairs: Sequence[Pair], *, gate: str = DEFAULT_GATE) -> dict[str, ReadOut]:
    """A read-out for each round alone ("round 1", "round 2", ...) and for all of them pooled ("pooled")."""
    pairs = list(pairs)
    out = {
        f"round {number}": read_out([pair for pair in pairs if pair.round == number], gate=gate)
        for number in sorted({pair.round for pair in pairs})
    }
    out[POOLED] = read_out(pairs, gate=gate)
    return out


# ---------------------------------------------------------------- the setting and the output


def gate_setting(raw: str | None, name: str = GATE_ENV) -> str:
    """The gate from a setting's text: two_sided_95 when unset or empty."""
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return DEFAULT_GATE
    text = raw.strip().lower()
    if text in GATES:
        return text
    raise GateSettingError(
        f"{name} must be {GATES[0]} or {GATES[1]}, but it is {raw!r}. Leave it unset for {DEFAULT_GATE}."
    )


def gate_from_env(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    return gate_setting(environ.get(GATE_ENV), GATE_ENV)


def _rounds_text(rounds: Sequence[int]) -> str:
    if not rounds:
        return "no rounds"
    if len(rounds) == 1:
        return f"round {rounds[0]}"
    return "rounds " + ", ".join(str(number) for number in rounds[:-1]) + f" and {rounds[-1]}"


def report_lines(readouts: Mapping[str, ReadOut], gate: str) -> list[str]:
    """The plain report: the gate first, then a block for each read-out. Numbers, ids and fixed words only."""
    lines = [
        f"PT-A read-out, gate {gate}: {GATE_RULES[gate]}.",
        f"Bootstrap: {DRAWS} draws, seed {SEED}, whole question groups drawn.",
    ]
    for name, read in readouts.items():
        header = f"{name} ({_rounds_text(read.rounds)})" if name == POOLED else name
        lines.append(f"{header}: {read.verdict}")
        lines.append(
            f"  questions {read.n_read}: left out {read.n_not_posted + read.n_annulled} "
            f"(no live post {read.n_not_posted}, annulled or ambiguous {read.n_annulled}), sample {read.n_posted}"
        )
        completion = f" ({_percent_down(read.n_completed, read.n_posted)}, needs 95%)" if read.n_posted else ""
        others = ", ".join(f"{status.replace('_', ' ')} {read.statuses[status]}" for status in LOOP_STATUSES[1:])
        lines.append(f"  loop: completed {read.n_completed} of {read.n_posted}{completion}; {others}")
        mean_cost = "none" if read.mean_cost_usd is None else _usd_up(read.mean_cost_usd)
        lines.append(f"  cost: started {read.n_started}, mean {mean_cost} (limit US$1.50)")
        lines.append(
            f"  pairs: {read.n_pairs} resolved (needs {MIN_PAIRS}) in {read.n_groups} groups; "
            f"not resolved yet {read.n_unresolved}"
        )
        if read.mean_gain is not None and read.two_sided_95 is not None and read.one_sided_80_lower is not None:
            low, high = read.two_sided_95
            lines.append(
                f"  gain: mean {_signed(read.mean_gain)}; two-sided 95% {_signed(low)} to {_signed(high)}; "
                f"one-sided 80% lower {_signed(read.one_sided_80_lower)}; "
                f"share of draws above 0 {read.share_above_zero:.4f}"
            )
        lines.append(f"  loop prompt fingerprints: {', '.join(read.fingerprints) or 'none'}")
        if read.reasons:
            lines.append(f"  {read.verdict.lower()} because: " + "; ".join(read.reasons))
    return lines


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(inner) for inner in value]
    return value


def readout_json(readouts: Mapping[str, ReadOut], gate: str) -> dict[str, Any]:
    """The same numbers as the report, for a file. Amounts are text, as in the spend records."""
    return {
        "what": "PT-A read-out",
        "gate": gate,
        "draws": DRAWS,
        "seed": SEED,
        "readouts": {name: _plain(asdict(read)) for name, read in readouts.items()},
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    out: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(description="The PT-A read-out (see the top of pta_readout.py)")
    parser.add_argument("--pairs", required=True, help="The pairs file (JSON Lines)")
    parser.add_argument("--gate", help=f"two_sided_95 or one_sided_80; overrides {GATE_ENV} (default {DEFAULT_GATE})")
    parser.add_argument("--out", help="Also write the read-out to this file as JSON")
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    try:
        gate = gate_from_env(environ) if args.gate is None else gate_setting(args.gate, "--gate")
        readouts = read_out_rounds(read_pairs(args.pairs), gate=gate)
    except UnresolvedRefused as error:
        out(f"Refused: {error}")
        return 1
    except ReadOutError as error:
        out(f"Stopped: {error}")
        return 1
    for line in report_lines(readouts, gate):
        out(line)
    if args.out:
        try:
            Path(args.out).write_text(json.dumps(readout_json(readouts, gate), indent=2) + "\n", encoding="utf-8")
        except OSError:
            out("Stopped: the --out file could not be written")
            return 1
        out("The same numbers are in the --out file, as JSON.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
