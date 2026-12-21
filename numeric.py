"""
The full-distribution numeric adapter.

Where this comes from: spring/numeric.py on the spring-bot branch (commit 44b2edc), with Bounds from spring/contract.py,
copied here whole. Added for the Spring plan's section 1.7 (the P2 changes, each marked "P2" below):

- PCHIP, a monotone cubic, through the percentile points on the question's own scale (linear or log), in place of
  straight lines. Ties (a point mass) still use straight lines.
- to_submission_p2: at least 2% beyond each open bound, closed bounds pinned at 0 and 1, an even share of all the
  probability spread over the range (the even floor, never under 1.01 times the site's smallest step), and no other
  widening; no step above 38 / outcomes; then the site's own limits, computed from the question's own grid, are
  checked (check_site_limits).
- member_problem and answer_problem (check_stated, units_slip, with_tails and range_check): the checks that lead to
  one re-ask of the model; settle_kinds: which answer a member keeps after it.

- parse_numeric_answer: reads a member's eleven percentiles and its chance beyond each open bound from its own text,
  with no parsing model. plain_number writes every number that goes into a prompt, never with an exponent.

Wired into main.py through p2_numeric.py, behind GLASS_EARTH_P2_NUMERIC (off by default). The latest value in the prompt
is still to build. Tested on synthetic numbers only.

The live bot asks for six percentiles, each strictly above the last, and joins them with straight lines. That cannot say
"70% on exactly 3" for a question whose answer is a whole number, and it invents the tails beyond the 10th and 90th. This
adapter takes a fuller answer:

- continuous questions: eleven percentiles from the 1st to the 99th, ties allowed (a tie is a point mass);
- discrete questions with at most PMF_MAX_OUTCOMES outcomes: a probability for every outcome and for beyond each open
  bound;
- larger discrete questions: percentiles read as whole outcomes, so a tie puts its mass in that outcome's own cell.

Everything becomes a CDF on the question's own grid. Combining forecasts is always the mean of CDFs (a mixture), never the
mean of percentiles, which throws the spread between forecasts away. spring-bot's to_submission then applies the same
widening as guardrails.py; P2's to_submission_p2 applies only the floors (floor_cdf) and the step cap. Either way
Metaculus's own limits are met and checked last. No numpy: the numbers are few and the module must import anywhere.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping, Sequence

CONTINUOUS_POINTS = 201
PERCENTILES = (1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99)
PMF_MAX_OUTCOMES = 40
# The guardrail's weights, as guardrails.py has them (a test compares the two).
UNIFORM_WEIGHT = 0.05
TAIL_WEIGHT = 0.01
# Metaculus's limits on a submitted CDF.
MIN_STEP = 0.01
MAX_STEP = 0.2 * 200
OPEN_BOUND_MIN = 0.001
TOLERANCE = 1e-9
# P2 (plan 1.7): at least this much beyond each open bound, with no exception.
TAIL_FLOOR = 0.02
# P2: our own step cap, 38 / outcomes (0.19 on 201 points), under the site's 40 / outcomes.
OUR_MAX_STEP = 0.95 * MAX_STEP
# P2: a median this many times the largest value of the range, or that fraction of the lower bound, is taken for a
# units slip.
UNITS_FACTOR = 1000.0
# On a linear scale, a median this many range-widths beyond a bound is taken for a slip of units too.
UNITS_WIDTHS = 10.0
# On a log scale, a median this many times the upper bound, or this fraction of the lower bound, both measured from the
# zero point, is taken for a slip of units too: the log scale's counterpart of UNITS_WIDTHS.
UNITS_LOG_FACTOR = 10.0
# P2 (finding 7): a median this many times the latest value, or that fraction of it, is taken for a units slip.
UNITS_LATEST_FACTOR = 50.0
# P2 (finding 7): on a question in percent whose range runs to at least this, stated values all between 0 and 1 are
# taken for fractions written for percents.
PERCENT_RANGE_LEAST = 5.0
# P2: this much of the mass beyond one bound gets a re-ask.
RANGE_SHARE = 0.5
# P2 (finding 12): the even share is never under this many times the site's smallest step, so that every step clears
# the site's least by 1% of it whatever the rounding.
EVEN_SPARE = 1.01
# P2 (N1): the even floor when none is given, a share of all the probability: 5%, the live guardrail's share.
# GLASS_EARTH_P2_EVEN_FLOOR (p2_numeric.py) chooses 1, 2 or 5%; 1% runs as EVEN_SPARE times the site's smallest step
# (1.01%).
EVEN_FLOOR_DEFAULT = 0.05


class DistributionError(ValueError):
    """The forecast is not a valid distribution, or cannot be made one without a guess."""


def _finite(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


# A number written into a prompt keeps this many significant digits.
PLAIN_DIGITS = 12


def plain_number(value: float) -> str:
    """
    A number as a prompt shows it: rounded to PLAIN_DIGITS significant digits, the shortest decimal that gives it back,
    never an exponent (the prompt itself says never to use scientific notation), and a whole number without ".0".
    5000000 is "5000000", not "5e+06".
    """
    if not _finite(value):
        raise DistributionError("Only a finite number can be written into a prompt")
    if value == 0:
        return "0"
    rounded = float(f"{float(value):.{PLAIN_DIGITS}g}")
    out = format(Decimal(repr(rounded)), "f")
    if "." in out:
        out = out.rstrip("0").rstrip(".")
    return out


@dataclass(frozen=True)
class Bounds:
    """A numeric question's range (from spring/contract.py). It is checked when it is made (finding 10)."""

    lower: float
    upper: float
    open_lower: bool
    open_upper: bool
    zero_point: float | None = None
    inbound_outcome_count: int | None = None

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        if not _finite(self.lower) or not _finite(self.upper):
            raise DistributionError("Both bounds must be finite numbers")
        if not self.lower < self.upper:
            raise DistributionError(f"The lower bound {self.lower} is not below the upper bound {self.upper}")
        if self.zero_point is not None:
            if not _finite(self.zero_point):
                raise DistributionError("The zero point of a log scale must be a finite number")
            if self.zero_point >= self.lower:
                raise DistributionError("The zero point of a log scale must be below the lower bound")
        count = self.inbound_outcome_count
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise DistributionError("A discrete question needs a whole number of outcomes, at least one")


@dataclass(frozen=True)
class Grid:
    bounds: Bounds

    @property
    def points(self) -> int:
        inbound = self.bounds.inbound_outcome_count
        return inbound + 1 if inbound else CONTINUOUS_POINTS

    @property
    def outcomes(self) -> int:
        return self.points - 1

    def location(self, value: float) -> float:
        """A value's place on the question's scale: 0 at the lower bound, 1 at the upper, beyond them outside 0 to 1."""
        b = self.bounds
        if b.zero_point is None:
            return (value - b.lower) / (b.upper - b.lower)
        ratio = (value - b.zero_point) / (b.lower - b.zero_point)
        if ratio <= 0:
            return -math.inf
        return math.log(ratio) / math.log((b.upper - b.zero_point) / (b.lower - b.zero_point))

    def value(self, location: float) -> float:
        b = self.bounds
        if b.zero_point is None:
            return b.lower + (b.upper - b.lower) * location
        ratio = (b.upper - b.zero_point) / (b.lower - b.zero_point)
        return b.lower + (b.upper - b.lower) * (ratio**location - 1) / (ratio - 1)

    def outcome_values(self) -> list[float]:
        """The outcomes of a discrete question: the middle of each cell."""
        if self.bounds.inbound_outcome_count is None:
            raise DistributionError("Only a discrete question has listed outcomes")
        n = self.outcomes
        # An outcome within a billionth of a cell of 0 is 0: the float noise of the sum is not written into a prompt.
        cell = (self.bounds.upper - self.bounds.lower) / n
        values = [self.value((i + 0.5) / n) for i in range(n)]
        return [0.0 if abs(v) <= 1e-9 * cell else v for v in values]


def check_probabilities(values: Sequence[float], what: str) -> list[float]:
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise DistributionError(f"{what}: {v!r} is not a probability")
        out.append(float(v))
    return out


def _interpolate(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Straight lines between knots; at a repeated x the highest y, so that mass exactly at x counts at x."""
    i = bisect_right(xs, x)
    if i == 0:
        return ys[0]
    if i == len(xs):
        return ys[-1]
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """
    P2. The slopes of the monotone cubic (PCHIP, Fritsch and Carlson) at each knot. xs must rise strictly. Where the
    data rise the curve rises, and it never leaves the band between two neighbouring knots, so a CDF stays a CDF.
    """
    n = len(xs)
    if n != len(ys) or n < 2:
        raise DistributionError("PCHIP needs at least two knots")
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    if any(step <= 0 for step in h):
        raise DistributionError("PCHIP needs knots that rise strictly")
    m = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [m[0], m[0]]

    def end_slope(h0: float, h1: float, m0: float, m1: float) -> float:
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if d * m0 <= 0:
            return 0.0
        if m0 * m1 <= 0 and abs(d) > 3 * abs(m0):
            return 3 * m0
        return d

    slopes = [0.0] * n
    slopes[0] = end_slope(h[0], h[1], m[0], m[1])
    slopes[-1] = end_slope(h[-1], h[-2], m[-1], m[-2])
    for k in range(1, n - 1):
        if m[k - 1] * m[k] <= 0:
            slopes[k] = 0.0
        else:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            slopes[k] = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k])
    return slopes


def pchip(xs: Sequence[float], ys: Sequence[float], slopes: Sequence[float], x: float) -> float:
    """P2. The monotone cubic at x; flat beyond the first and last knot."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, x) - 1
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    t2, t3 = t * t, t * t * t
    value = (
        (2 * t3 - 3 * t2 + 1) * ys[i]
        + (t3 - 2 * t2 + t) * h * slopes[i]
        + (-2 * t3 + 3 * t2) * ys[i + 1]
        + (t3 - t2) * h * slopes[i + 1]
    )
    # Rounding can leave the band by a hair; the curve itself cannot.
    return min(max(value, min(ys[i], ys[i + 1])), max(ys[i], ys[i + 1]))


def _anchored(knots: list[tuple[float, float]], bounds: Bounds) -> list[tuple[float, float]]:
    """
    The knots with the ends the library gives them: 0 at a closed lower bound and 1 at a closed upper one; at an open
    bound that the stated percentiles do not reach, half of the outermost tail lies beyond it.
    """
    out = list(knots)
    first_x, first_p = out[0]
    last_x, last_p = out[-1]
    if not bounds.open_upper:
        out.append((1.0, 1.0))
    elif last_x < 1.0:
        out.append((1.0, 1.0 - 0.5 * (1.0 - last_p)))
    if not bounds.open_lower:
        out.insert(0, (0.0, 0.0))
    elif first_x > 0.0:
        out.insert(0, (0.0, 0.5 * first_p))
    return out


def check_stated(stated: Mapping[int, float]) -> list[tuple[float, float]]:
    """Stated percentiles as (probability, value) in order. They must not fall, must be finite and must reach both sides."""
    if not stated:
        raise DistributionError("No percentiles")
    pairs = sorted((float(p) / 100.0, float(v)) for p, v in stated.items())
    if any(not 0.0 < p < 1.0 for p, _ in pairs):
        raise DistributionError("A percentile must lie strictly between 0 and 100")
    if any(not math.isfinite(v) for _, v in pairs):
        raise DistributionError("A stated value is not finite")
    if any(b[1] < a[1] for a, b in zip(pairs, pairs[1:])):
        raise DistributionError("The stated values fall as the percentiles rise")
    if len(pairs) < 5 or pairs[0][0] > 0.10 or pairs[-1][0] < 0.90:
        raise DistributionError("Too few percentiles: at least five, reaching the 10th and the 90th")
    return pairs


def cdf_from_percentiles(stated: Mapping[int, float], grid: Grid) -> list[float]:
    """
    The CDF on the grid from stated percentiles. Values beyond a closed bound are impossible and refused, unless they
    are within a hundredth of the scale of it (a rounding), when they are held at the bound. On a log scale a value at
    the zero point lies below an open lower bound (the library reads it so); under the zero point it is refused.
    Weight tied at a bound, open or closed, lies in the bin next to it, inside the range.
    """
    pairs = check_stated(stated)
    b = grid.bounds
    if pairs[0][1] == pairs[-1][1] and not b.inbound_outcome_count:
        raise DistributionError("Every percentile has the same value")
    held = []
    # The highest percentile stated at a log scale's zero point under an open lower bound: its mass lies below the
    # range, as the library reads it, so the CDF holds at least that much at the lower bound.
    at_zero = 0.0
    for p, v in pairs:
        if b.zero_point is not None and v <= b.zero_point:
            if v == b.zero_point and b.open_lower:
                at_zero = max(at_zero, p)
                continue
            if v == b.zero_point:
                raise DistributionError(f"{plain_number(v)} is below the closed lower bound {plain_number(b.lower)}")
            raise DistributionError(f"{plain_number(v)} is below the scale's zero point, {plain_number(b.zero_point)}")
        # The hundredth is of the question's own scale: on a log scale a hundredth of the range is many steps of it.
        place = grid.location(v)
        if not b.open_lower and place < 0:
            if place < -0.01:
                raise DistributionError(f"{plain_number(v)} is below the closed lower bound {plain_number(b.lower)}")
            v = b.lower
        if not b.open_upper and place > 1:
            if place > 1.01:
                raise DistributionError(f"{plain_number(v)} is above the closed upper bound {plain_number(b.upper)}")
            v = b.upper
        held.append((p, v))
    if all(v > b.upper for _, v in held) or all(v < b.lower for _, v in held):
        raise DistributionError("Every stated percentile is outside the question's range")
    knots: list[tuple[float, float]] = []
    if b.inbound_outcome_count:
        knots = _whole_outcome_knots(held, grid)
    else:
        knots = [(grid.location(v), p) for p, v in held]
    if at_zero > 0 and knots[0][0] > 0:
        knots.insert(0, (0.0, at_zero))
    knots = _anchored(knots, b)
    xs, ys = [x for x, _ in knots], [y for _, y in knots]
    n = grid.points
    # P2: a monotone cubic through the points when they are all distinct and the quantity is continuous. A tie is a
    # point mass and a whole-number quantity has cells, and both need the straight lines that keep the mass in place.
    smooth = not b.inbound_outcome_count and all(x1 > x0 for x0, x1 in zip(xs, xs[1:]))
    if smooth:
        slopes = pchip_slopes(xs, ys)
        cdf = [min(1.0, max(0.0, pchip(xs, ys, slopes, i / (n - 1)))) for i in range(n)]
    else:
        cdf = [min(1.0, max(0.0, _interpolate(xs, ys, i / (n - 1)))) for i in range(n)]
    out = _rising(cdf)
    if not b.open_lower:
        # Finding 1: mass stated at a closed lower bound belongs to the first step. The CDF must be 0 there, and
        # read as the CDF's first height it would be cut away by the floors and taken for mass below the range.
        out[0] = 0.0
    else:
        # Weight tied at an open lower bound lies on it, not below it, and an outcome on the bound scores in the first
        # bin (outcome_cell): the CDF starts at the lowest probability stated there, and the rest is the first step's.
        # At the upper bound the highest one is right as it is: the weight on it belongs in the last bin.
        at_bound = [y for x, y in zip(xs, ys) if x == 0.0]
        if at_bound:
            out[0] = min(at_bound)
    return out


def _whole_outcome_knots(pairs: Sequence[tuple[float, float]], grid: Grid) -> list[tuple[float, float]]:
    """
    Percentiles of a whole-number quantity as knots: a value alone sits at the middle of its cell, and a value repeated
    from the pa-th to the pb-th percentile puts at least pb - pa inside its own cell. A value at or beyond a bound (a
    stated tail, or a value held at a closed bound) keeps its own place and is never grouped (finding 6), so that the
    share stated beyond a bound stays that size.
    """
    width = 1.0 / grid.outcomes
    grouped: list[tuple[float, list[float], bool]] = []
    for p, v in pairs:
        loc = grid.location(v)
        if loc <= 0.0 or loc >= 1.0:
            grouped.append((loc, [p], False))
            continue
        # The nearest outcome, so that "3" and "3.0" and a slip of rounding are one outcome.
        cell = math.floor(loc / width)
        middle = (cell + 0.5) * width
        if grouped and grouped[-1][2] and abs(grouped[-1][0] - middle) < width / 4:
            grouped[-1][1].append(p)
        else:
            grouped.append((middle, [p], True))
    knots: list[tuple[float, float]] = []
    for place, ps, _inside in grouped:
        if len(ps) == 1:
            knots.append((place, ps[0]))
        else:
            # Just inside the cell's lower edge, so that the cell's whole share stays in it.
            knots.append((place - width / 2 + width * 1e-6, ps[0]))
            knots.append((place + width / 2 - width * 1e-6, ps[-1]))
    for a, b in zip(knots, knots[1:]):
        if b[0] < a[0]:
            raise DistributionError("The stated outcomes overlap")
    return knots


def cdf_from_pmf(pmf: Sequence[float], grid: Grid, *, below: float = 0.0, above: float = 0.0, sum_tolerance: float = 0.10) -> list[float]:
    """The CDF of a discrete question from a probability for each outcome, and for beyond each open bound."""
    if grid.bounds.inbound_outcome_count is None:
        raise DistributionError("Only a discrete question takes a probability for each outcome")
    values = check_probabilities(list(pmf) + [below, above], "outcome probabilities")
    if len(pmf) != grid.outcomes:
        raise DistributionError(f"{len(pmf)} probabilities for {grid.outcomes} outcomes")
    if below > 0 and not grid.bounds.open_lower:
        raise DistributionError("There is nothing below a closed lower bound")
    if above > 0 and not grid.bounds.open_upper:
        raise DistributionError("There is nothing above a closed upper bound")
    total = sum(values)
    if abs(total - 1.0) > sum_tolerance:
        raise DistributionError(f"The outcome probabilities sum to {total:.4f}")
    inside = values[: len(pmf)]
    if sum(inside) <= 0:
        raise DistributionError("No probability is inside the question's range")
    running, cdf = below / total, [below / total]
    for p in inside:
        running += p / total
        cdf.append(min(1.0, running))
    if not grid.bounds.open_upper:
        cdf[-1] = 1.0
    return _rising(cdf)


def _rising(cdf: Sequence[float]) -> list[float]:
    out, highest = [], 0.0
    for v in cdf:
        highest = max(highest, v)
        out.append(highest)
    return out


def mixture(cdfs: Sequence[Sequence[float]], weights: Sequence[float] | None = None) -> list[float]:
    """The mean of CDFs, point by point. It keeps the spread between the forecasts."""
    if not cdfs:
        raise DistributionError("Nothing to mix")
    n = len(cdfs[0])
    if any(len(c) != n for c in cdfs):
        raise DistributionError("The CDFs are on different grids")
    w = [1.0] * len(cdfs) if weights is None else check_probabilities(weights, "weights")
    if len(w) != len(cdfs) or sum(w) <= 0:
        raise DistributionError("Each CDF needs one weight, and some weight must be above zero")
    total = sum(w)
    return [sum(wi * c[i] for wi, c in zip(w, cdfs)) / total for i in range(n)]


def widen(cdf: Sequence[float], bounds: Bounds) -> list[float]:
    """guardrails.widen_cdf: 5% spread evenly over the range and at least 1% beyond each open bound."""
    heights = check_probabilities(cdf, "CDF")
    if len(heights) < 2 or max(heights) > 1:
        raise DistributionError("A CDF needs at least two points, none above 1")
    if any(b < a for a, b in zip(heights, heights[1:])):
        raise DistributionError("A CDF must never fall")
    start = 0.0 if bounds.open_lower else heights[0]
    end = 1.0 if bounds.open_upper else heights[-1]
    if end <= start:
        raise DistributionError("The CDF puts no probability inside the range")
    below = TAIL_WEIGHT if bounds.open_lower else 0.0
    above = TAIL_WEIGHT if bounds.open_upper else 0.0
    keep = 1.0 - UNIFORM_WEIGHT - below - above
    last = len(heights) - 1
    out = [keep * (h - start) / (end - start) + UNIFORM_WEIGHT * i / last + below for i, h in enumerate(heights)]
    if not bounds.open_lower:
        out[0] = 0.0
    if not bounds.open_upper:
        out[-1] = 1.0
    return [round(v, 10) for v in out]


def cap_steps(cdf: Sequence[float]) -> list[float]:
    """Steps over Metaculus's limit cut to 95% of it, the excess going to the other steps in proportion to them."""
    outcomes = len(cdf) - 1
    cap = 0.95 * MAX_STEP / outcomes
    steps = [b - a for a, b in zip(cdf, cdf[1:])]
    total = sum(steps)
    if total > cap * outcomes:
        raise DistributionError("No distribution on this grid can meet the step limit")
    capped: set[int] = set()
    while True:
        over = {i for i, s in enumerate(steps) if i not in capped and s > cap + 1e-12}
        if not over:
            break
        capped |= over
        free = [i for i in range(outcomes) if i not in capped]
        rest = total - cap * len(capped)
        base = sum(steps[i] for i in free)
        for i in capped:
            steps[i] = cap
        for i in free:
            steps[i] = steps[i] * rest / base if base > 0 else rest / len(free)
    out, running = [cdf[0]], cdf[0]
    for s in steps:
        running += s
        out.append(running)
    out[-1] = cdf[-1]
    return out


def check_submission(cdf: Sequence[float], bounds: Bounds) -> None:
    """Raise unless Metaculus would accept the CDF and it keeps the guardrail's floors (guardrails.check_cdf)."""
    values = check_probabilities(cdf, "CDF")
    if len(values) < 2 or max(values) > 1:
        raise DistributionError("A CDF needs at least two points, none above 1")
    outcomes = len(values) - 1
    steps = [b - a for a, b in zip(values, values[1:])]
    least, most = max(UNIFORM_WEIGHT, MIN_STEP) / outcomes, MAX_STEP / outcomes
    if min(steps) < least - TOLERANCE:
        raise DistributionError(f"A step of {min(steps):.6g} is under the least allowed, {least:.6g}")
    if max(steps) > most + TOLERANCE:
        raise DistributionError(f"A step of {max(steps):.6g} is over the limit, {most:.6g}")
    if bounds.open_lower:
        if not max(TAIL_WEIGHT, OPEN_BOUND_MIN) - TOLERANCE <= values[0] <= 1 - OPEN_BOUND_MIN:
            raise DistributionError(f"{values[0]} at the open lower bound is outside the limits")
    elif values[0] != 0.0:
        raise DistributionError("The CDF must be 0 at a closed lower bound")
    if bounds.open_upper:
        if not OPEN_BOUND_MIN <= values[-1] <= 1 - max(TAIL_WEIGHT, OPEN_BOUND_MIN) + TOLERANCE:
            raise DistributionError(f"{values[-1]} at the open upper bound is outside the limits")
    elif values[-1] != 1.0:
        raise DistributionError("The CDF must be 1 at a closed upper bound")


def to_submission(cdf: Sequence[float], grid: Grid) -> list[float]:
    """The CDF as it would be submitted: widened, held to Metaculus's limits and checked."""
    if len(cdf) != grid.points:
        raise DistributionError(f"{len(cdf)} points on a grid of {grid.points}")
    widened = widen(cdf, grid.bounds)
    steps = [b - a for a, b in zip(widened, widened[1:])]
    if max(steps) > MAX_STEP / grid.outcomes:
        widened = [round(v, 10) for v in cap_steps(widened)]
        if not grid.bounds.open_upper:
            widened[-1] = 1.0
    check_submission(widened, grid.bounds)
    return widened


def _share(value: object, what: str) -> float:
    if not _finite(value) or not 0.0 <= float(value) < 1.0:  # type: ignore[arg-type]
        raise DistributionError(f"The {what} must be a share of at least 0 and under 1")
    return float(value)  # type: ignore[arg-type]


def even_share(even_floor: float = EVEN_FLOOR_DEFAULT) -> float:
    """P2 (finding 12). The share of all the probability that floor_cdf spreads evenly: the floor, never under 1.01%."""
    return max(_share(even_floor, "even floor"), EVEN_SPARE * MIN_STEP)


def floor_cdf(
    cdf: Sequence[float], bounds: Bounds, *, even_floor: float = EVEN_FLOOR_DEFAULT, tail_floor: float = TAIL_FLOOR
) -> list[float]:
    """
    P2 (plan 1.7). The floors and nothing more: at least tail_floor beyond each open bound (a larger stated tail is
    kept), closed bounds pinned at 0 and 1, and an even share of all the probability (even_share) spread over the
    range, so that every step holds at least that share / outcomes. Mass at a closed bound stays in the step next to
    it (finding 1). There is no other widening: the width is the forecaster's own.
    """
    heights = check_probabilities(cdf, "CDF")
    if len(heights) < 2 or max(heights) > 1:
        raise DistributionError("A CDF needs at least two points, none above 1")
    if any(b < a for a, b in zip(heights, heights[1:])):
        raise DistributionError("A CDF must never fall")
    tail = _share(tail_floor, "tail floor")
    even = even_share(even_floor)
    start = heights[0] if bounds.open_lower else 0.0
    end = heights[-1] if bounds.open_upper else 1.0
    if end <= start:
        raise DistributionError("The CDF puts no probability inside the range")
    below = max(start, tail) if bounds.open_lower else 0.0
    above = max(1.0 - end, tail) if bounds.open_upper else 0.0
    inside = 1.0 - below - above
    if inside <= even:
        raise DistributionError("Almost all of the forecast lies beyond the question's bounds")
    last = len(heights) - 1
    spread = end - start
    out = [
        below + (inside - even) * min(1.0, max(0.0, (h - start) / spread)) + even * i / last
        for i, h in enumerate(heights)
    ]
    if not bounds.open_lower:
        out[0] = 0.0
    if not bounds.open_upper:
        out[-1] = 1.0
    return [round(v, 10) for v in out]


def check_site_limits(cdf: Sequence[float], bounds: Bounds) -> None:
    """
    P2. Raise unless the CDF meets the site's own limits, computed from the question's own grid (the same numbers as
    guardrails.py and forecasting-tools hold): no step under 0.01 / outcomes or over 0.2 x 200 / outcomes, an open
    bound between 0.001 and 0.999, a closed bound at exactly 0 or 1.
    """
    values = check_probabilities(cdf, "CDF")
    if len(values) < 2 or max(values) > 1:
        raise DistributionError("A CDF needs at least two points, none above 1")
    outcomes = len(values) - 1
    steps = [b - a for a, b in zip(values, values[1:])]
    least, most = MIN_STEP / outcomes, MAX_STEP / outcomes
    # As the site compares them: each step rounded to 10 places (guardrails.check_p2_cdf does the same).
    if round(min(steps), 10) < round(least, 10):
        raise DistributionError(f"A step of {min(steps):.6g} is under the least allowed, {least:.6g}")
    if round(max(steps), 10) > round(most, 10):
        raise DistributionError(f"A step of {max(steps):.6g} is over the limit, {most:.6g}")
    if bounds.open_lower:
        if not OPEN_BOUND_MIN <= values[0] <= 1 - OPEN_BOUND_MIN:
            raise DistributionError(f"{values[0]} at the open lower bound is outside the limits")
    elif values[0] != 0.0:
        raise DistributionError("The CDF must be 0 at a closed lower bound")
    if bounds.open_upper:
        if not OPEN_BOUND_MIN <= values[-1] <= 1 - OPEN_BOUND_MIN:
            raise DistributionError(f"{values[-1]} at the open upper bound is outside the limits")
    elif values[-1] != 1.0:
        raise DistributionError("The CDF must be 1 at a closed upper bound")


def to_submission_p2(
    cdf: Sequence[float], grid: Grid, *, even_floor: float = EVEN_FLOOR_DEFAULT, tail_floor: float = TAIL_FLOOR
) -> list[float]:
    """
    P2. The CDF as plan 1.7 would send it: the floors (floor_cdf, at this even floor and tail floor), no step above
    38 / outcomes, then the site's own limits and the tail floor checked. Used only behind GLASS_EARTH_P2_NUMERIC
    (p2_numeric.py).
    """
    if len(cdf) != grid.points:
        raise DistributionError(f"{len(cdf)} points on a grid of {grid.points}")
    bounds = grid.bounds
    floored = floor_cdf(cdf, bounds, even_floor=even_floor, tail_floor=tail_floor)
    steps = [b - a for a, b in zip(floored, floored[1:])]
    if max(steps) > OUR_MAX_STEP / grid.outcomes:
        floored = [round(v, 10) for v in cap_steps(floored)]
        if not bounds.open_lower:
            floored[0] = 0.0
        if not bounds.open_upper:
            floored[-1] = 1.0
    check_site_limits(floored, bounds)
    if bounds.open_lower and floored[0] < tail_floor - TOLERANCE:
        raise DistributionError("Less than the tail floor lies below the open lower bound")
    if bounds.open_upper and 1.0 - floored[-1] < tail_floor - TOLERANCE:
        raise DistributionError("Less than the tail floor lies above the open upper bound")
    return floored


def units_check(median: float, bounds: Bounds, latest: float | None = None) -> str | None:
    """
    P2 (plan 1.7). None if the median looks like it is in the question's unit; otherwise the mismatch in words, to
    show the model in one re-ask. A median outside the range, or 1,000 times the latest value or more (or a
    thousandth of it or less), is taken for a slip of units. A second failure should drop that member.
    """
    if isinstance(median, bool) or not isinstance(median, (int, float)) or not math.isfinite(median):
        return "the median is not a number"
    if median < bounds.lower or median > bounds.upper:
        return f"the median {plain_number(median)} is outside the question's range, {plain_number(bounds.lower)} to {plain_number(bounds.upper)}"
    if latest is not None and math.isfinite(latest) and latest != 0 and median != 0:
        ratio = abs(median / latest)
        if ratio >= UNITS_FACTOR or ratio <= 1 / UNITS_FACTOR:
            return f"the median {plain_number(median)} is {plain_number(ratio)} times the latest value, {plain_number(latest)}"
    return None


def range_check(cdf: Sequence[float]) -> str | None:
    """
    P2 (plan 1.7). None unless half or more of the forecast lies beyond one bound; then which bound, in words, for
    one re-ask that shows the range and the latest value.
    """
    if not cdf:
        return "the forecast is empty"
    if cdf[0] >= RANGE_SHARE:
        return f"{cdf[0]:.0%} of the forecast lies below the lower bound"
    if 1.0 - cdf[-1] >= RANGE_SHARE:
        return f"{1.0 - cdf[-1]:.0%} of the forecast lies above the upper bound"
    return None


############################ ONE MEMBER'S ANSWER (P2) ############################
#
# Plan 1.7 as steps the bot can await between: member_problem (the checks),
# reask_text (what to show the model, once), settle_member (keep or drop),
# pooled_submission (the members together, then the floors). Nothing here calls
# a model. A problem's message holds the member's own numbers: it is for the
# re-ask only and must never reach the public run log or an alert. A problem's
# kind (PROBLEM_KINDS) is safe to log.

# tails: the line for an open bound is missing, or its chance contradicts the stated percentiles (tail_fault).
# labels: an outcome of a discrete question has no line or more than one, or a line names no outcome (label_fault).
PROBLEM_KINDS = ("invalid", "units", "range", "tails", "labels")
# A problem that leaves the answer usable: it is asked about once, and it still stands if nothing better comes.
SOFT_KINDS = ("range", "tails", "labels")
# Of those, the ones about the answer lines themselves: their re-ask asks for the lines again and nothing else.
LINE_KINDS = ("tails", "labels")


def _named_ends(bounds: Bounds) -> tuple[float, float]:
    """The ends a prompt names: the bounds, or on a discrete grid its first and last outcomes (0, not -0.5)."""
    if bounds.inbound_outcome_count is not None:
        values = Grid(bounds).outcome_values()
        return values[0], values[-1]
    return bounds.lower, bounds.upper


def answer_format(bounds: Bounds) -> str:
    """The lines a member's answer must end with: its unit, eleven percentiles, the probability beyond each open bound."""
    low, high = _named_ends(bounds)
    lines = ["Unit: (the unit your numbers are in, as the question states it)"]
    lines += [f"Percentile {p}: XX" for p in PERCENTILES]
    if bounds.open_lower:
        lines.append(f"Probability below {plain_number(low)}: XX%")
    if bounds.open_upper:
        lines.append(f"Probability above {plain_number(high)}: XX%")
    return "\n".join(lines)


# A tail's level matches a stated percentile within this many percentage points (100 x (1 - 0.05) is not 95 exactly).
LEVEL_TOLERANCE = 1e-9


def with_tails(
    stated: Mapping[float, float], bounds: Bounds, *, below: float | None = None, above: float | None = None
) -> dict[float, float]:
    """
    The stated percentiles plus the stated probability beyond each open bound, as two more points: "3% below the
    lower bound" is the 3rd percentile at the lower bound (finding 5). A tail of 0 adds nothing, and a tail at a
    closed bound is ignored. A tail below 0, or of 1 or more, is refused (finding 8). When the tail's level is already
    a stated percentile, that percentile must lie within a hundredth of the scale of the bound, and the bound's point
    then replaces it; otherwise the two contradict each other and the answer is invalid, which is one re-ask. A tail
    that contradicts the other percentiles makes them fall, which check_stated refuses: invalid too. On a discrete grid
    the percentile may lie half a cell further from the bound, at the end outcome the answer lines name.
    """
    out = {float(p): float(v) for p, v in stated.items()}
    grid = Grid(bounds)
    # The bound as the answer lines name it: on a discrete grid, its first or last outcome (_named_ends).
    named = dict(zip(("below", "above"), _named_ends(bounds)))
    sides = (
        ("below", below, bounds.open_lower, float(bounds.lower), False),
        ("above", above, bounds.open_upper, float(bounds.upper), True),
    )
    for side, tail, is_open, bound, upper in sides:
        if tail is None:
            continue
        if not _finite(tail) or not 0.0 <= float(tail) < 1.0:
            raise DistributionError(f"A probability {side} a bound must be at least 0% and under 100%")
        if float(tail) == 0.0 or not is_open:
            continue
        level = round(100.0 * (1.0 - float(tail)) if upper else 100.0 * float(tail), 9)
        same = [p for p in out if abs(p - level) <= LEVEL_TOLERANCE]
        if not same:
            out[level] = bound
            continue
        p = same[0]
        # On a discrete grid the bound lies half a cell beyond the end outcome the answer lines name, so the
        # percentile may sit up to half a cell further from it.
        allowed = 0.01 + (0.5 / grid.outcomes if bounds.inbound_outcome_count else 0.0)
        if not abs(grid.location(out[p]) - grid.location(bound)) <= allowed:
            raise DistributionError(
                f"The stated probability {side} {plain_number(named[side])} contradicts the stated {plain_number(p)}th percentile"
            )
        out[p] = bound
    return out


def missing_tails(bounds: Bounds, below: float | None, above: float | None) -> list[str]:
    """What to say of each open bound's line that an answer does not have, the line as the prompt writes it."""
    lines = (discrete_answer_format(Grid(bounds)) if answer_kind(bounds) == "pmf" else answer_format(bounds)).splitlines()
    out = []
    for side, tail, is_open in (("below", below, bounds.open_lower), ("above", above, bounds.open_upper)):
        if is_open and tail is None:
            line = next(line for line in lines if side in line.casefold())
            out.append(f'the line "{line}" is missing')
    return out


def tail_fault(
    stated: Mapping[float, float], bounds: Bounds, *, below: float | None = None, above: float | None = None
) -> str | None:
    """
    What is wrong with the stated chance beyond the open bounds of an answer with_tails takes, in words for the re-ask,
    or None. Its line is missing; or it contradicts a stated percentile: one that lies beyond the bound puts at least
    its own share there, and one at the bound or inside it at most that share. with_tails lets two such through: a
    chance of 0 beside a percentile beyond the bound, and more than the share of a percentile at the bound itself.
    """
    faults = missing_tails(bounds, below, above)
    low, high = _named_ends(bounds)
    for side, tail, is_open, named in (("below", below, bounds.open_lower, low), ("above", above, bounds.open_upper, high)):
        if tail is None or not is_open:
            continue
        for p, value in sorted(stated.items(), reverse=side == "above"):
            beyond = value < bounds.lower if side == "below" else value > bounds.upper
            share = float(p) if side == "below" else 100.0 - float(p)
            gap = share - 100.0 * float(tail) if beyond else 100.0 * float(tail) - share
            if gap > LEVEL_TOLERANCE:
                faults.append(
                    f"it gives {plain_number(100.0 * float(tail))}% {side} {plain_number(named)}, but its Percentile "
                    f"{plain_number(p)} is {plain_number(value)}"
                )
                break
    return "; ".join(faults) or None


def with_fault(problem: tuple[str, str] | None, kind: str, fault: str | None) -> tuple[str, str] | None:
    """An answer's problem with a fault in its lines (LINE_KINDS) added: a soft problem gives way to it, both said."""
    if fault is None or (problem is not None and problem[0] not in SOFT_KINDS):
        return problem
    return (kind, fault if problem is None else f"{fault}; {problem[1]}")


def units_slip(
    median: float,
    bounds: Bounds,
    latest: float | None = None,
    *,
    percent: bool = False,
    values: Sequence[float] | None = None,
) -> str | None:
    """
    The part of units_check that is a slip of units and nothing else (finding 7): the median is 50 times the latest
    value or more (or a fiftieth of it or less); it lies beyond the question's range by a factor of 1,000, or ten
    range-widths beyond it on a linear scale, or on a log scale at ten times its upper bound or more (or a tenth of its
    lower bound or less), measured from the zero point; or, on a question in percent (percent) whose range, as the
    prompt names it, runs from 0 or more to 5 or more, every stated value (values) lies between 0 and 1 and the median
    times 100 lies inside that range: fractions written for percents. A median a little beyond an open bound is not a
    slip: the answer can lie there, and range_check asks about it once. Under 1% on a range that cannot hold the
    median times 100 is taken as meant.
    """
    if isinstance(median, bool) or not isinstance(median, (int, float)) or not math.isfinite(median):
        return "the median is not a number"
    if latest is not None and math.isfinite(latest) and latest != 0 and median != 0:
        ratio = abs(median / latest)
        if ratio >= UNITS_LATEST_FACTOR or ratio <= 1 / UNITS_LATEST_FACTOR:
            return f"the median {plain_number(median)} is {_times(ratio)} times the latest value, {plain_number(latest)}"
    largest = max(abs(bounds.lower), abs(bounds.upper))
    if abs(median) >= UNITS_FACTOR * largest:
        return f"the median {plain_number(median)} is {_times(abs(median) / largest)} times the largest value in the question's range"
    if bounds.lower > 0 and 0 < median <= bounds.lower / UNITS_FACTOR:
        return f"the median {plain_number(median)} is under a thousandth of the question's lower bound, {plain_number(bounds.lower)}"
    if bounds.zero_point is None:
        # On a linear scale a value from inside the range, times 1,000, can still be under 1,000 times the upper
        # bound (250 in a range of 0 to 500 becomes 250,000). It is far outside all the same.
        width = bounds.upper - bounds.lower
        beyond = max(median - bounds.upper, bounds.lower - median)
        if beyond >= UNITS_WIDTHS * width:
            return (
                f"the median {plain_number(median)} lies {_times(beyond / width)} times the width of the question's range "
                f"beyond it ({plain_number(bounds.lower)} to {plain_number(bounds.upper)})"
            )
    else:
        # On a log scale a value from inside the range, times 1,000, can land ten to a thousand times above the upper
        # bound: a few widths of the scale only, but far outside all the same.
        zero = bounds.zero_point
        if median - zero >= UNITS_LOG_FACTOR * (bounds.upper - zero):
            return (
                f"the median {plain_number(median)} is {_times((median - zero) / (bounds.upper - zero))} times the "
                f"question's upper bound, {plain_number(bounds.upper)}"
            )
        if 0 < median - zero <= (bounds.lower - zero) / UNITS_LOG_FACTOR:
            return (
                f"the median {plain_number(median)} is under a tenth of the question's lower bound, "
                f"{plain_number(bounds.lower)}"
            )
    if percent and values is not None and _fractions_for_percents(median, values, bounds):
        return (
            "every value is between 0 and 1, but the question's unit is percent and its range runs to "
            f"{plain_number(_named_ends(bounds)[1])}"
        )
    return None


def _fractions_for_percents(median: float, values: Sequence[float], bounds: Bounds) -> bool:
    """
    The percent rule of units_slip, on a question in percent: its range, as the prompt names it, runs from 0 or more to
    PERCENT_RANGE_LEAST or more, every value lies between 0 and 1, and the median times 100 lies inside the range.
    """
    low, high = _named_ends(bounds)
    if not (low >= 0 and high >= PERCENT_RANGE_LEAST and low <= 100 * median <= high):
        return False
    numbers = [float(v) for v in values]
    return bool(numbers) and all(0.0 <= v <= 1.0 for v in numbers)


def unsure_percent_median(stated: Mapping[float, float], bounds: Bounds) -> float | None:
    """
    R3-2, on 0 to 100. On a question in percent: when the percent rule takes stated values for shares of 1 written for
    percents and the range holds them as written too (their median is not under its lower end), they can as well be a
    right answer under 1%, and the two look the same. Then the median as written, for a re-ask that names both readings
    (reask_text) and asks for a % sign after each value; else None. A range that cannot hold the values as written (5
    to 100, say) leaves only the slip, and its plain re-ask.
    """
    try:
        median = _median_of(stated)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(median) or not _fractions_for_percents(median, list(stated.values()), bounds):
        return None
    return median if _named_ends(bounds)[0] <= median else None


def _times(ratio: float) -> str:
    """A ratio for a problem's message: too large to write, it is said to be more than a million million."""
    return plain_number(ratio) if math.isfinite(ratio) and abs(ratio) < 1e12 else "more than 1000000000000"


def _median_of(stated: Mapping[float, float]) -> float:
    pairs = sorted((float(p), float(v)) for p, v in stated.items())
    return _interpolate([p for p, _ in pairs], [v for _, v in pairs], 50.0)


def member_problem(
    stated: Mapping[float, float], grid: Grid, latest: float | None = None, *, percent: bool = False
) -> tuple[str, str] | None:
    """
    None when a member's stated percentiles pass the checks; otherwise (kind, message). invalid: they cannot be made
    a distribution. units: a slip of units (percent: the question's unit is percent). range: half or more of the
    forecast lies beyond one bound.
    """
    try:
        check_stated(stated)
    except DistributionError as error:
        return ("invalid", str(error))
    # Units before the distribution: numbers a million times too large also fail to make one, and the re-ask should
    # name the real mismatch.
    slip = units_slip(_median_of(stated), grid.bounds, latest, percent=percent, values=list(stated.values()))
    if slip:
        return ("units", slip)
    try:
        cdf = cdf_from_percentiles(stated, grid)
    except DistributionError as error:
        return ("invalid", str(error))
    beyond = range_check(cdf)
    if beyond:
        return ("range", beyond)
    return None


def answer_problem(
    stated: Mapping[float, float],
    grid: Grid,
    *,
    below: float | None = None,
    above: float | None = None,
    latest: float | None = None,
    percent: bool = False,
) -> tuple[dict[float, float] | None, tuple[str, str] | None]:
    """
    A member's whole answer, its stated percentiles and its stated tails, through the checks: the percentiles as
    written first (invalid, or a slip of units, read on the model's own numbers), then with the tails (with_tails: a
    tail that contradicts a stated percentile is invalid), then as a distribution (member_problem), then for a missing
    or contradicting tail that all of these let pass (tail_fault). Returns the points to build the member's CDF from,
    None when the answer cannot be used, and the problem, if any. Only an answer with no problem or a soft one
    (SOFT_KINDS) has points.
    """
    try:
        check_stated(stated)
    except DistributionError as error:
        return None, ("invalid", str(error))
    slip = units_slip(_median_of(stated), grid.bounds, latest, percent=percent, values=list(stated.values()))
    if slip:
        return None, ("units", slip)
    try:
        points = with_tails(stated, grid.bounds, below=below, above=above)
    except DistributionError as error:
        return None, ("invalid", str(error))
    problem = member_problem(points, grid, latest, percent=percent)
    if problem is not None and problem[0] != "range":
        return None, problem
    return points, with_fault(problem, "tails", tail_fault(stated, grid.bounds, below=below, above=above))


def reask_text(
    problem: tuple[str, str],
    bounds: Bounds,
    latest: float | None = None,
    unit: str | None = None,
    *,
    percent_median: float | None = None,
) -> str:
    """
    What to show the model in its one re-ask: the mismatch, the range and the latest value. With percent_median (the
    median as written of an answer unsure_percent_median finds unsure), the re-ask names both readings of it and asks
    for the answer again with a % sign after each value, instead of asking the model to check and repeat. A fault in the
    answer lines (LINE_KINDS) asks for the lines alone, never for reasoning.
    """
    def side(is_open: bool) -> str:
        return "open: the answer can lie beyond it" if is_open else "closed: the answer cannot lie beyond it"

    low, high = _named_ends(bounds)
    lines = [f"There is a problem with your answer: {problem[1]}."]
    if percent_median is not None:
        written, shares = plain_number(percent_median), plain_number(100 * percent_median)
        lines.append(f"As percents, your median of {written} is {written}%; as shares of 1, it is {shares}%.")
    lines.append(
        f"The question's range is {plain_number(low)} ({side(bounds.open_lower)}) to {plain_number(high)} "
        f"({side(bounds.open_upper)})" + (f", in {unit}." if unit else ".")
    )
    if latest is not None and math.isfinite(latest):
        lines.append(f"The latest value is {plain_number(latest)}.")
    if percent_median is not None:
        lines.append(
            "Say which you mean: give your answer again in the same format, with a % sign after each value, such as "
            f"{written}% for percents as you wrote them or {shares}% for shares of 1."
        )
    elif problem[0] in LINE_KINDS:
        lines.append(
            "Correct this and keep every other number you still hold. Give all the answer lines again, each once, in "
            "the same format, and nothing else."
        )
    else:
        lines.append(
            "Check the unit and the scale, then give your answer again in the same format. "
            "If you still hold your first answer after checking, repeat it."
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class Member:
    """One forecaster's numeric answer after the checks. cdf is None when the member is dropped."""

    cdf: list[float] | None
    asked_again: bool
    kind: str | None  # the problem that led to a re-ask or a drop (PROBLEM_KINDS); safe to log

    @property
    def dropped(self) -> bool:
        return self.cdf is None


# What settle_kinds returns: keep the first answer, keep the answer to the re-ask, or drop the member.
SETTLED = ("first", "second", "drop")


def settle_kinds(first: str | None, second: str | None, asked_again: bool) -> str:
    """
    P2 (finding 4). Which answer a member keeps, from the problem kinds (PROBLEM_KINDS, None for no problem) of its
    first answer and of its answer to the one re-ask. A re-ask whose call failed, or that could not be read, counts as
    "invalid". With no first problem the first stands. Not asked again: the first stands if its problem was soft
    (SOFT_KINDS), else the member is dropped. Asked again: the second stands if it has no problem or a soft one; else
    the first stands if its problem was soft; else the member is dropped. A usable first answer is never thrown away
    for a bad re-ask.
    """
    for kind in (first, second):
        if kind is not None and kind not in PROBLEM_KINDS:
            raise ValueError(f"Unknown problem kind {kind!r}")
    if first is None:
        return "first"
    if asked_again and (second is None or second in SOFT_KINDS):
        return "second"
    return "first" if first in SOFT_KINDS else "drop"


def settle_member(
    first: Mapping[float, float],
    second: Mapping[float, float] | None,
    grid: Grid,
    latest: float | None = None,
    *,
    percent: bool = False,
) -> Member:
    """
    Keep or drop a member (settle_kinds). first: its percentiles. second: its percentiles after the one re-ask, or
    None if it was not asked again or gave nothing. A member with no problem stands. A forecast that is still mostly
    beyond an open bound after the re-ask stands: it was asked once, and it can be right. A dropped member's kind is
    the re-ask's problem when there was one.
    """
    problem = member_problem(first, grid, latest, percent=percent)
    if problem is None:
        return Member(cdf_from_percentiles(first, grid), False, None)
    asked_again = second is not None
    again = member_problem(second, grid, latest, percent=percent) if second is not None else None
    choice = settle_kinds(problem[0], again[0] if again else None, asked_again)
    if choice == "second" and second is not None:
        return Member(cdf_from_percentiles(second, grid), True, problem[0])
    if choice == "first":
        return Member(cdf_from_percentiles(first, grid), asked_again, problem[0])
    return Member(None, asked_again, again[0] if again else problem[0])


def pooled_submission(
    members: Sequence[Member], grid: Grid, *, even_floor: float = EVEN_FLOOR_DEFAULT, tail_floor: float = TAIL_FLOOR
) -> list[float]:
    """The members that stand, mixed point by point, then the floors and the site's limits (to_submission_p2)."""
    standing = [m.cdf for m in members if m.cdf is not None]
    if not standing:
        raise DistributionError("Every member was dropped")
    return to_submission_p2(mixture(standing), grid, even_floor=even_floor, tail_floor=tail_floor)


# A discrete question of up to PMF_MAX_OUTCOMES outcomes: a probability for each outcome (plan 1.7), and for
# beyond each open bound. An answer is (probabilities, below, above). The outcomes are listed, so there is no
# slip of units to look for: an answer is invalid, or mostly beyond a bound, or fine.


def discrete_answer_format(grid: Grid) -> str:
    """The lines a member's answer to such a question must end with."""
    bounds = grid.bounds
    if bounds.inbound_outcome_count is None or grid.outcomes > PMF_MAX_OUTCOMES:
        raise DistributionError(f"A probability for each outcome is asked for up to {PMF_MAX_OUTCOMES} outcomes only")
    values = grid.outcome_values()
    lines = [f"Below {plain_number(values[0])}: XX%"] if bounds.open_lower else []
    lines += [f"{plain_number(value)}: XX%" for value in values]
    if bounds.open_upper:
        lines.append(f"Above {plain_number(values[-1])}: XX%")
    return "\n".join(lines)


def discrete_problem(
    pmf: Sequence[float], grid: Grid, *, below: float = 0.0, above: float = 0.0
) -> tuple[str, str] | None:
    """None when the probabilities pass; otherwise (kind, message), kind invalid or range, as member_problem."""
    try:
        cdf = cdf_from_pmf(pmf, grid, below=below, above=above)
    except (ValueError, TypeError) as error:
        return ("invalid", str(error))
    beyond = range_check(cdf)
    return ("range", beyond) if beyond else None


def settle_discrete_member(
    first: tuple[Sequence[float], float, float],
    second: tuple[Sequence[float], float, float] | None,
    grid: Grid,
) -> Member:
    """settle_member for a discrete answer (settle_kinds): one re-ask, and a valid first answer survives a bad one."""

    def problem(answer: tuple[Sequence[float], float, float]) -> tuple[str, str] | None:
        return discrete_problem(answer[0], grid, below=answer[1], above=answer[2])

    def build(answer: tuple[Sequence[float], float, float]) -> list[float]:
        return cdf_from_pmf(answer[0], grid, below=answer[1], above=answer[2])

    found = problem(first)
    if found is None:
        return Member(build(first), False, None)
    asked_again = second is not None
    again = problem(second) if second is not None else None
    choice = settle_kinds(found[0], again[0] if again else None, asked_again)
    if choice == "second" and second is not None:
        return Member(build(second), True, found[0])
    if choice == "first":
        return Member(build(first), asked_again, found[0])
    return Member(None, asked_again, again[0] if again else found[0])


def outcome_cell(location: float, points: int) -> int:
    """Metaculus's cell for an outcome: 0 below the range, 1 to n - 1 inside (a cell holds its upper edge), n above."""
    inner = points - 1
    if location < 0:
        return 0
    if location > 1:
        return inner + 1
    if location == 1:
        return inner
    return max(int(location * inner + 1 - 1e-10), 1)


def mass_at(cdf: Sequence[float], outcome: float | str, grid: Grid) -> float:
    """The probability a CDF put on what happened: the mass of the outcome's cell, or beyond the bound."""
    if outcome == "below_lower_bound":
        location = -1.0
    elif outcome == "above_upper_bound":
        location = 2.0
    else:
        location = grid.location(float(outcome))
    cell = outcome_cell(location, len(cdf))
    if cell == 0:
        return cdf[0]
    if cell == len(cdf):
        return 1.0 - cdf[-1]
    return cdf[cell] - cdf[cell - 1]


# ------------------------------------------------------------ reading a member's answer (P2, part 2)


@dataclass(frozen=True)
class Answer:
    """
    A member's answer as read from its own text: stated (percentile to value, in the question's unit), pmf (one
    probability an outcome, part 4), below and above (the chance beyond an open bound, as a fraction) and problem (a
    kind from PROBLEM_KINDS and a message holding the model's own numbers, or None). marked: every stated value has a
    % sign, or the word percent, right after its number (_percent_marked), so on a question in percent the values are
    percents as written. The Unit line is never kept.
    """

    stated: dict[int, float] | None
    pmf: list[float] | None
    below: float | None
    above: float | None
    problem: tuple[str, str] | None
    marked: bool = False


# Words of scale that must not follow a number, unless they are the unit itself: the answer is asked for in the
# question's own unit. Whole words in any case, a long one with or without its plural s.
_SCALE_WORDS = re.compile(
    r"\b(hundreds?|thousands?|millions?|billions?|trillions?|k|m|mn|mm|bn|b|t|tn|mln|bln|mil|mio|mrd)\b", re.IGNORECASE
)
# Signs after a number that make it something else: the per mille and per ten thousand signs.
_OTHER_SIGNS = "‰‱"
# A value: a sign and a currency sign in either order, digits (with thousands commas in groups of 3), decimals, an
# exponent, then an optional percent sign, then the rest of the line.
_VALUE = re.compile(
    r"^(?P<head>[+\-$\u20ac\u00a3\s]*)"
    r"(?P<digits>\d{1,3}(?:,\d{3})+|\d+)(?P<decimals>\.\d+)?(?P<exponent>[eE][+\-]?\d+)?"
    r"\s*(?P<percent>%?)(?P<rest>.*)$"
)
# A percentile's label has 1 to 3 digits: a longer one is no percentile asked for, and is not read.
_PERCENTILE_LINE = re.compile(r"^percentile\s+(\d{1,3})\s*:\s*(.*)$", re.IGNORECASE)
_TAIL_LINE = re.compile(r"^probability\s+(below|above)\b[^:]*:\s*(.*)$", re.IGNORECASE)
_UNIT_LINE = re.compile(r"^unit\s*:\s*(.*)$", re.IGNORECASE)
_QUOTES = "\"'`\u201c\u201d\u2018\u2019"
_BULLET = re.compile(r"^[-*\u2022]\s+")


def _clean_line(line: str) -> str:
    """A line without its bullet, its markdown markers and the quote marks or backticks at either end; a typographic
    minus (U+2212) reads as a minus."""
    s = line.replace("−", "-").strip().strip(_QUOTES).strip()
    s = _BULLET.sub("", s)
    s = s.replace("**", "").replace("__", "")
    return s.strip().strip(_QUOTES).strip()


def _plain_words(text: str) -> str:
    """Words as they are compared: in one case, single spaces, no stops, commas or brackets at either end."""
    return " ".join(text.casefold().split()).strip(" .,;:()[]")


# What each word of scale multiplies by, so that "bn" and "billion" are one scale.
_SCALE_OF = {
    **dict.fromkeys(("hundred", "hundreds"), 1e2),
    **dict.fromkeys(("k", "thousand", "thousands"), 1e3),
    **dict.fromkeys(("m", "mn", "mm", "mln", "mil", "mio", "million", "millions"), 1e6),
    **dict.fromkeys(("b", "bn", "bln", "mrd", "billion", "billions"), 1e9),
    **dict.fromkeys(("t", "tn", "trillion", "trillions"), 1e12),
}


def _scales(text: str) -> dict[float, str]:
    """The scales named in a text (_SCALE_WORDS), each with the first word that names it, in lower case."""
    found: dict[float, str] = {}
    for word in _SCALE_WORDS.findall(text):
        found.setdefault(_SCALE_OF[word.casefold()], word.casefold())
    return found


def _read_value(text: str, units: Sequence[str | None] = ()) -> float | None:
    """
    A plain number with nothing after it but one of units (the answer's own Unit line, the question's unit) or words
    that are neither a scale nor hold a figure or a per mille sign; or None.
    """
    found = _VALUE.match(text.strip())
    if found is None:
        return None
    head = found.group("head").replace(" ", "")
    signs = [c for c in head if c in "+-"]
    currencies = [c for c in head if c not in "+-"]
    if len(signs) > 1 or len(currencies) > 1:
        return None
    rest = found.group("rest")
    if _plain_words(rest) and _plain_words(rest) in {_plain_words(unit) for unit in units if unit}:
        rest = ""
    if any(c.isnumeric() or c in _OTHER_SIGNS for c in rest) or _SCALE_WORDS.search(rest):
        return None
    number = found.group("digits").replace(",", "") + (found.group("decimals") or "") + (found.group("exponent") or "")
    value = float(number)
    if signs == ["-"]:
        value = -value
    return value if math.isfinite(value) else None


def _percent_marked(text: str) -> bool:
    """Whether a value is written with a % sign, or the word percent (or per cent), right after its number."""
    found = _VALUE.match(text.strip())
    if found is None:
        return False
    return bool(found.group("percent")) or _plain_words(found.group("rest")).startswith(("percent", "per cent"))


def _read_percent(text: str, *, at_most_100: bool = False) -> tuple[float | None, str | None]:
    """A probability written as a percent: (the fraction, None), or (None, what is wrong with it)."""
    found = _VALUE.match(text.strip())
    if found is None or not found.group("percent"):
        return None, "give each probability as a percent such as 3%"
    head = found.group("head").replace(" ", "")
    rest = found.group("rest")
    if head not in ("", "+", "-") or any(c.isdigit() for c in rest):
        return None, "give each probability as a percent such as 3%"
    value = float(found.group("digits").replace(",", "") + (found.group("decimals") or "") + (found.group("exponent") or ""))
    if head == "-" and value != 0:
        return None, "give each probability as a percent such as 3%"
    if at_most_100:
        if not math.isfinite(value) or value > 100:
            return None, "a probability must be at most 100%"
    elif not math.isfinite(value) or value >= 100:
        return None, "a probability beyond a bound must be under 100%"
    return value / 100, None


def parse_numeric_answer(text: str, bounds: Bounds, unit: str | None = None) -> Answer:
    """
    A member's eleven percentiles and its chance beyond each open bound, read from the end of its own text. Each line is
    cleaned first (_clean_line); labels match in any case; the last line of each kind wins; a percentile not in
    PERCENTILES and a probability line for a closed bound are ignored. The Unit line is read, used and dropped: after a
    number, its words or the question's unit (unit) are no words, and when unit is given (the question's unit, "" for
    none), a word of scale on the Unit line that the question's unit lacks is a slip of units. The problem is the first
    one found, in the order of PERCENTILES, then below, then above, then the Unit line. with_tails and member_problem
    come after (answer_problem).
    """
    found: dict[int, str] = {}
    tails: dict[str, str] = {}
    stated_unit: str | None = None
    for line in str(text).splitlines():
        s = _clean_line(line)
        percentile = _PERCENTILE_LINE.match(s)
        if percentile is not None:
            p = int(percentile.group(1))
            if p in PERCENTILES:
                found[p] = percentile.group(2)
            continue
        tail = _TAIL_LINE.match(s)
        if tail is not None:
            side = tail.group(1).lower()
            if (side == "below" and bounds.open_lower) or (side == "above" and bounds.open_upper):
                tails[side] = tail.group(2)
            continue
        named = _UNIT_LINE.match(s)
        if named is not None:
            stated_unit = named.group(1)
            continue
    stated: dict[int, float] = {}
    for p in PERCENTILES:
        if p not in found:
            return Answer(None, None, None, None, ("invalid", f"Percentile {p} is missing"))
        value = _read_value(found[p], (stated_unit, unit))
        if value is None:
            return Answer(
                None, None, None, None,
                ("invalid", f"Percentile {p} has words after its number; give plain numbers in the question's unit"),
            )
        stated[p] = value
    read: dict[str, float | None] = {"below": None, "above": None}
    for side in ("below", "above"):
        if side in tails:
            value, wrong = _read_percent(tails[side])
            if wrong is not None:
                return Answer(None, None, None, None, ("invalid", wrong))
            read[side] = value
    marked = all(_percent_marked(found[p]) for p in PERCENTILES)
    if unit is not None and stated_unit is not None:
        named, own = _scales(stated_unit), _scales(unit)
        extra = [word for scale, word in sorted(named.items()) if scale not in own]
        if extra:
            return Answer(
                stated, None, read["below"], read["above"],
                ("units", f"the Unit line names a scale ({', '.join(extra)}) that the question's unit does not have"),
                marked,
            )
    return Answer(stated, None, read["below"], read["above"], None, marked)


# ------------------------------------------------------------ a discrete answer, one probability an outcome (P2, part 4)

# "<number>: <percent>", and between the number and the colon a % sign or words of letters ("3%: 10%", "3 storms: 10%").
_OUTCOME_LINE = re.compile(
    r"^(?:(below|above)\s+)?([+\-$€£]?\s*\d[\d,]*(?:\.\d+)?)\s*(?:%|[^\W\d_]+(?:[\s\-][^\W\d_]+)*)?\s*:\s*(.*)$",
    re.IGNORECASE,
)


# A line of a list whose label is several outcomes or none: "3-5: 10%", "10+: 5%", ">10: 5%".
_OTHER_LABEL_LINE = re.compile(
    r"^([<>≤≥=~]{0,2}\s*\d[\d,.]*\s*(?:\+|(?:-|–|to)\s*\d[\d,.]*)?)\s*:\s*[+\-]?\d[\d,.]*\s*%\s*$", re.IGNORECASE
)


def answer_kind(bounds: Bounds) -> str:
    """How a member answers: "pmf" (one probability an outcome) up to PMF_MAX_OUTCOMES outcomes, else "percentiles"."""
    count = bounds.inbound_outcome_count
    return "pmf" if count is not None and count <= PMF_MAX_OUTCOMES else "percentiles"


def _outcome_index(label: float, grid: Grid) -> int | None:
    """The outcome whose cell middle lies within a quarter cell of the label's place, or None."""
    n = grid.outcomes
    location = grid.location(label)
    if not math.isfinite(location):
        return None
    index = round(location * n - 0.5)
    if 0 <= index < n and abs(location - (index + 0.5) / n) <= 0.25 / n:
        return index
    return None


def parse_discrete_answer(text: str, grid: Grid) -> Answer:
    """
    One probability for each outcome of a discrete question of up to PMF_MAX_OUTCOMES outcomes, and for beyond each open
    bound, read from the member's own text. Lines are cleaned as for parse_numeric_answer. "<number>: <percent>" is an
    outcome, mapped by place (_outcome_index); "Below <number>: <percent>" and "Above <number>: <percent>" are read at
    an open bound only. A % sign or words between the number and the colon are allowed. A line whose value holds no % is
    not an answer line. The last line for an outcome wins, and only that line is read; a missing outcome reads 0. A clean
    percent on a number that is no outcome is invalid, unless the number lies more than a cell beyond the first or last
    outcome ("2024: 35%" in the reasoning), when the line is not read. With no outcome line read at all, the problem says
    so. The probabilities must sum to within 10 points of 100% (cdf_from_pmf's sum_tolerance), and some must lie inside
    the range.
    """
    n = grid.outcomes
    outcome_text: dict[int, str] = {}
    tail_text: dict[str, str] = {}
    for line in str(text).splitlines():
        matched = _OUTCOME_LINE.match(_clean_line(line))
        if matched is None:
            continue
        side, label_text, value_text = matched.group(1), matched.group(2), matched.group(3)
        if "%" not in value_text:
            # Not an answer line: the reasoning can hold "2026: ..." too.
            continue
        label = _read_value(label_text)
        if label is None:
            continue
        if side is not None:
            side = side.lower()
            if (side == "below" and grid.bounds.open_lower) or (side == "above" and grid.bounds.open_upper):
                tail_text[side] = value_text
            continue
        index = _outcome_index(label, grid)
        if index is not None:
            outcome_text[index] = value_text
        elif _read_percent(value_text, at_most_100=True)[1] is None:
            place = grid.location(label)
            if not -0.75 / n <= place <= 1 + 0.75 / n:
                # More than a cell beyond the first or last outcome (a quarter cell to spare): a year or a count in
                # the reasoning.
                continue
            return Answer(None, None, None, None, ("invalid", f"{plain_number(label)} is not one of the outcomes"))
    if not outcome_text:
        first = plain_number(grid.outcome_values()[0])
        return Answer(
            None, None, None, None,
            ("invalid", f"no line for an outcome could be read; write each as its number, a colon and a percent, "
                        f"such as {first}: 3%"),
        )
    pmf = [0.0] * n
    for index, value_text in outcome_text.items():
        value, wrong = _read_percent(value_text, at_most_100=True)
        if wrong is not None:
            return Answer(None, None, None, None, ("invalid", wrong))
        pmf[index] = value
    tails: dict[str, float] = {}
    for side, value_text in tail_text.items():
        value, wrong = _read_percent(value_text)
        if wrong is not None:
            return Answer(None, None, None, None, ("invalid", wrong))
        tails[side] = value
    total = sum(pmf) + sum(tails.values())
    if abs(total - 1.0) > 0.10:
        return Answer(None, None, None, None, ("invalid", f"the probabilities sum to {plain_number(round(total * 100, 2))}%"))
    if sum(pmf) <= 0:
        return Answer(None, None, None, None, ("invalid", "no probability is inside the question's range"))
    return Answer(None, pmf, tails.get("below"), tails.get("above"), None)


def _label_of(line: str, grid: Grid) -> int | str | None:
    """
    What a cleaned line of a discrete answer is for: an outcome's index, "below" or "above", "" for an outcome's line
    with no percent (not an answer line), the label itself when it names none of these, or None for any other line.
    """
    n, bounds = grid.outcomes, grid.bounds
    found = _OUTCOME_LINE.match(line)
    if found is None:
        other = _OTHER_LABEL_LINE.match(line)
        return None if other is None else other.group(1).strip()
    side, label_text, value_text = found.groups()
    label = _read_value(label_text)
    index = None if label is None else _outcome_index(label, grid)
    if "%" not in value_text:
        return None if side is not None or index is None else ""
    if side is None:
        return label_text.strip() if index is None else index
    side = side.lower()
    end, bound, is_open = (0, 0.0, bounds.open_lower) if side == "below" else (n - 1, 1.0, bounds.open_upper)
    names_the_end = label is not None and (index == end or abs(grid.location(label) - bound) <= 0.25 / n)
    if names_the_end and (is_open or _read_percent(value_text)[0] == 0):
        return side
    return f"{side.capitalize()} {label_text.strip()}"


def label_fault(text: str, grid: Grid) -> str | None:
    """
    What is wrong with the labels of a discrete answer that parse_discrete_answer reads, in words for the re-ask, or
    None: an outcome with no line or more than one, a tail with more than one, or a line in the list whose label is
    none of the ones asked for. The list is the text's last run of such lines, blank ones aside, from its first line
    for an outcome or a tail, so that figures ("2024: 35%") and first drafts in the reasoning are no fault. A list in
    parts is whole when the text has exactly one line for each outcome.
    """
    listed: list[int | str] = []
    everywhere: list[int | str] = []
    in_the_list = True
    for line in reversed([_clean_line(line) for line in str(text).splitlines()]):
        label = _label_of(line, grid)
        if label is None:
            # Words end the list, once a line of it has been met; a blank line does not.
            in_the_list = in_the_list and not (line and listed)
        elif label != "":
            everywhere.append(label)
            if in_the_list:
                listed.append(label)
    while listed and isinstance(listed[-1], str) and listed[-1][0].isdigit():
        listed.pop()  # a year or a count right above the list
    names = [plain_number(value) for value in grid.outcome_values()]
    named = {"below": f"Below {names[0]}", "above": f"Above {names[-1]}", **dict(enumerate(names))}

    def off(labels: Sequence[int | str]) -> tuple[list[str], list[str]]:
        missing = [name for index, name in enumerate(names) if index not in labels]
        return missing, [name for label, name in named.items() if labels.count(label) > 1]

    missing, repeated = off(everywhere)
    if missing or repeated:
        missing, repeated = off(listed)
    unknown = list(dict.fromkeys(str(label) for label in reversed(listed) if label not in named))
    faults = []
    if missing:
        faults.append(f"there is no line for {', '.join(missing)}")
    if repeated:
        faults.append(f"there is more than one line for {', '.join(repeated)}")
    if unknown:
        faults.append(f"there is a line for {', '.join(unknown)}, which was not asked for")
    return "; ".join(faults) or None
