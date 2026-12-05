"""
The full-distribution numeric adapter.

Where this comes from: spring/numeric.py on the spring-bot branch (commit 44b2edc), with Bounds from spring/contract.py,
copied here whole. Added for the Spring plan's section 1.7 (the P2 changes, each marked "P2" below):

- PCHIP, a monotone cubic, through the percentile points on the question's own scale (linear or log), in place of
  straight lines. Ties (a point mass) still use straight lines.
- to_submission_p2: at least 2% beyond each open bound, closed bounds pinned at 0 and 1, the least uniform share that
  meets the site's smallest step, and no other widening; no step above 38 / outcomes; then the site's own limits,
  computed from the question's own grid, are checked (check_site_limits).
- units_check and range_check: the two checks that should lead to one re-ask of the model.

NOT wired into main.py: nothing the live bot does has changed. The re-ask itself, the eleven-percentile prompt, the
latest value in the prompt and the pooled forecast are still to build. Tested on synthetic numbers only.

The live bot asks for six percentiles, each strictly above the last, and joins them with straight lines. That cannot say
"70% on exactly 3" for a question whose answer is a whole number, and it invents the tails beyond the 10th and 90th. This
adapter takes a fuller answer:

- continuous questions: eleven percentiles from the 1st to the 99th, ties allowed (a tie is a point mass);
- discrete questions with at most PMF_MAX_OUTCOMES outcomes: a probability for every outcome and for beyond each open
  bound;
- larger discrete questions: percentiles read as whole outcomes, so a tie puts its mass in that outcome's own cell.

Everything becomes a CDF on the question's own grid. Combining forecasts is always the mean of CDFs (a mixture), never the
mean of percentiles, which throws the spread between forecasts away. The same widening as guardrails.py is applied last,
then Metaculus's own limits are met and checked. No numpy: the numbers are few and the module must import anywhere.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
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
# P2: a median this many times the latest value, or that fraction of it, is taken for a units slip.
UNITS_FACTOR = 1000.0
# On a linear scale, a median this many range-widths beyond a bound is taken for a slip of units too.
UNITS_WIDTHS = 10.0
# P2: this much of the mass beyond one bound gets a re-ask.
RANGE_SHARE = 0.5


class DistributionError(ValueError):
    """The forecast is not a valid distribution, or cannot be made one without a guess."""


@dataclass(frozen=True)
class Bounds:
    """A numeric question's range (from spring/contract.py)."""

    lower: float
    upper: float
    open_lower: bool
    open_upper: bool
    zero_point: float | None = None
    inbound_outcome_count: int | None = None

    def check(self) -> None:
        if not self.lower < self.upper:
            raise DistributionError(f"The lower bound {self.lower} is not below the upper bound {self.upper}")
        if self.zero_point is not None and self.zero_point >= self.lower:
            raise DistributionError("The zero point of a log scale must be below the lower bound")
        if self.inbound_outcome_count is not None and self.inbound_outcome_count < 1:
            raise DistributionError("A discrete question needs at least one outcome")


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
        return [self.value((i + 0.5) / n) for i in range(n)]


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
    are within a hundredth of the scale of it (a rounding), when they are held at the bound.
    """
    pairs = check_stated(stated)
    b = grid.bounds
    if pairs[0][1] == pairs[-1][1] and not b.inbound_outcome_count:
        raise DistributionError("Every percentile has the same value")
    held = []
    for p, v in pairs:
        if b.zero_point is not None and v <= b.zero_point:
            raise DistributionError(f"{v:g} is at or below the scale's zero point")
        # The hundredth is of the question's own scale: on a log scale a hundredth of the range is many steps of it.
        place = grid.location(v)
        if not b.open_lower and place < 0:
            if place < -0.01:
                raise DistributionError(f"{v:g} is below the closed lower bound {b.lower:g}")
            v = b.lower
        if not b.open_upper and place > 1:
            if place > 1.01:
                raise DistributionError(f"{v:g} is above the closed upper bound {b.upper:g}")
            v = b.upper
        held.append((p, v))
    if all(v > b.upper for _, v in held) or all(v < b.lower for _, v in held):
        raise DistributionError("Every stated percentile is outside the question's range")
    knots: list[tuple[float, float]] = []
    if b.inbound_outcome_count:
        knots = _whole_outcome_knots(held, grid)
    else:
        knots = [(grid.location(v), p) for p, v in held]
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
    return _rising(cdf)


def _whole_outcome_knots(pairs: Sequence[tuple[float, float]], grid: Grid) -> list[tuple[float, float]]:
    """
    Percentiles of a whole-number quantity as knots: a value alone sits at the middle of its cell, and a value repeated
    from the pa-th to the pb-th percentile puts at least pb - pa inside its own cell.
    """
    width = 1.0 / grid.outcomes
    grouped: list[tuple[float, list[float]]] = []
    for p, v in pairs:
        # The nearest outcome, so that "3" and "3.0" and a slip of rounding are one outcome.
        loc = grid.location(v)
        cell = math.floor(loc / width)
        middle = (cell + 0.5) * width
        if grouped and abs(grouped[-1][0] - middle) < width / 4:
            grouped[-1][1].append(p)
        else:
            grouped.append((middle, [p]))
    knots: list[tuple[float, float]] = []
    for middle, ps in grouped:
        if len(ps) == 1:
            knots.append((middle, ps[0]))
        else:
            # Just inside the cell's lower edge, so that the cell's whole share stays in it.
            knots.append((middle - width / 2 + width * 1e-6, ps[0]))
            knots.append((middle + width / 2 - width * 1e-6, ps[-1]))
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


def floor_cdf(cdf: Sequence[float], bounds: Bounds) -> list[float]:
    """
    P2 (plan 1.7). The floors and nothing more: at least TAIL_FLOOR beyond each open bound (a larger stated tail is
    kept), closed bounds pinned at 0 and 1, and the least even share that gives every step the site's smallest step.
    There is no blanket widening: the width is the forecaster's own.
    """
    heights = check_probabilities(cdf, "CDF")
    if len(heights) < 2 or max(heights) > 1:
        raise DistributionError("A CDF needs at least two points, none above 1")
    if any(b < a for a, b in zip(heights, heights[1:])):
        raise DistributionError("A CDF must never fall")
    start, end = heights[0], heights[-1]
    if end <= start:
        raise DistributionError("The CDF puts no probability inside the range")
    below = max(start, TAIL_FLOOR) if bounds.open_lower else 0.0
    above = max(1.0 - end, TAIL_FLOOR) if bounds.open_upper else 0.0
    inside = 1.0 - below - above
    if inside <= MIN_STEP:
        raise DistributionError("Almost all of the forecast lies beyond the question's bounds")
    # Each of the grid's steps then holds at least MIN_STEP / outcomes, the site's limit, with a hair to spare.
    even = min(1.0, MIN_STEP * (1 + 1e-6) / inside)
    last = len(heights) - 1
    out = [
        below + inside * ((1.0 - even) * (h - start) / (end - start) + even * i / last)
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
    if min(steps) < least - TOLERANCE:
        raise DistributionError(f"A step of {min(steps):.6g} is under the least allowed, {least:.6g}")
    if max(steps) > most + TOLERANCE:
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


def to_submission_p2(cdf: Sequence[float], grid: Grid) -> list[float]:
    """
    P2. The CDF as plan 1.7 would send it: the floors (floor_cdf), no step above 38 / outcomes, then the site's own
    limits and our tail floor checked. Not used by the live bot yet.
    """
    if len(cdf) != grid.points:
        raise DistributionError(f"{len(cdf)} points on a grid of {grid.points}")
    bounds = grid.bounds
    floored = floor_cdf(cdf, bounds)
    steps = [b - a for a, b in zip(floored, floored[1:])]
    if max(steps) > OUR_MAX_STEP / grid.outcomes:
        floored = [round(v, 10) for v in cap_steps(floored)]
        if not bounds.open_lower:
            floored[0] = 0.0
        if not bounds.open_upper:
            floored[-1] = 1.0
    check_site_limits(floored, bounds)
    if bounds.open_lower and floored[0] < TAIL_FLOOR - TOLERANCE:
        raise DistributionError("Less than the tail floor lies below the open lower bound")
    if bounds.open_upper and 1.0 - floored[-1] < TAIL_FLOOR - TOLERANCE:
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
        return f"the median {median:g} is outside the question's range, {bounds.lower:g} to {bounds.upper:g}"
    if latest is not None and math.isfinite(latest) and latest != 0 and median != 0:
        ratio = abs(median / latest)
        if ratio >= UNITS_FACTOR or ratio <= 1 / UNITS_FACTOR:
            return f"the median {median:g} is {ratio:g} times the latest value, {latest:g}"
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
# kind (invalid, units, range) is safe to log.

PROBLEM_KINDS = ("invalid", "units", "range")


def answer_format(bounds: Bounds) -> str:
    """The lines a member's answer must end with: its unit, eleven percentiles, the probability beyond each open bound."""
    lines = ["Unit: (the unit your numbers are in, as the question states it)"]
    lines += [f"Percentile {p}: XX" for p in PERCENTILES]
    if bounds.open_lower:
        lines.append(f"Probability below {bounds.lower:g}: XX%")
    if bounds.open_upper:
        lines.append(f"Probability above {bounds.upper:g}: XX%")
    return "\n".join(lines)


def with_tails(
    stated: Mapping[float, float], bounds: Bounds, *, below: float | None = None, above: float | None = None
) -> dict[float, float]:
    """
    The stated percentiles plus the stated probability beyond each open bound, as two more points: "3% below the
    lower bound" is the 3rd percentile at the lower bound. A percentile already stated at that level is kept. A tail
    that contradicts the percentiles makes the answer invalid (check_stated), which is one re-ask.
    """
    out = {float(p): float(v) for p, v in stated.items()}
    if below is not None and bounds.open_lower and 0.0 < below < 1.0:
        out.setdefault(100.0 * below, float(bounds.lower))
    if above is not None and bounds.open_upper and 0.0 < above < 1.0:
        out.setdefault(100.0 * (1.0 - above), float(bounds.upper))
    return out


def units_slip(median: float, bounds: Bounds, latest: float | None = None) -> str | None:
    """
    The part of units_check that is a slip of units and nothing else: the median is 1,000 times the latest value or
    more (or a thousandth of it or less), or it lies beyond the question's range by that factor. A median a little
    beyond an open bound is not a slip: the answer can lie there, and range_check asks about it once.
    """
    if isinstance(median, bool) or not isinstance(median, (int, float)) or not math.isfinite(median):
        return "the median is not a number"
    if latest is not None and math.isfinite(latest) and latest != 0 and median != 0:
        ratio = abs(median / latest)
        if ratio >= UNITS_FACTOR or ratio <= 1 / UNITS_FACTOR:
            return f"the median {median:g} is {ratio:g} times the latest value, {latest:g}"
    largest = max(abs(bounds.lower), abs(bounds.upper))
    if abs(median) >= UNITS_FACTOR * largest:
        return f"the median {median:g} is {abs(median) / largest:g} times the largest value in the question's range"
    if bounds.lower > 0 and 0 < median <= bounds.lower / UNITS_FACTOR:
        return f"the median {median:g} is under a thousandth of the question's lower bound, {bounds.lower:g}"
    if bounds.zero_point is None:
        # On a linear scale a value from inside the range, times 1,000, can still be under 1,000 times the upper
        # bound (250 in a range of 0 to 500 becomes 250,000). It is far outside all the same.
        width = bounds.upper - bounds.lower
        beyond = max(median - bounds.upper, bounds.lower - median)
        if beyond >= UNITS_WIDTHS * width:
            return (
                f"the median {median:g} lies {beyond / width:g} times the width of the question's range "
                f"beyond it ({bounds.lower:g} to {bounds.upper:g})"
            )
    return None


def _median_of(stated: Mapping[float, float]) -> float:
    pairs = sorted((float(p), float(v)) for p, v in stated.items())
    return _interpolate([p for p, _ in pairs], [v for _, v in pairs], 50.0)


def member_problem(stated: Mapping[float, float], grid: Grid, latest: float | None = None) -> tuple[str, str] | None:
    """
    None when a member's stated percentiles pass the checks; otherwise (kind, message). invalid: they cannot be made
    a distribution. units: a slip of units. range: half or more of the forecast lies beyond one bound.
    """
    try:
        check_stated(stated)
    except DistributionError as error:
        return ("invalid", str(error))
    # Units before the distribution: numbers a million times too large also fail to make one, and the re-ask should
    # name the real mismatch.
    slip = units_slip(_median_of(stated), grid.bounds, latest)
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


def reask_text(problem: tuple[str, str], bounds: Bounds, latest: float | None = None, unit: str | None = None) -> str:
    """What to show the model in its one re-ask: the mismatch, the range and the latest value."""
    def side(is_open: bool) -> str:
        return "open: the answer can lie beyond it" if is_open else "closed: the answer cannot lie beyond it"

    lines = [
        f"There is a problem with your answer: {problem[1]}.",
        f"The question's range is {bounds.lower:g} ({side(bounds.open_lower)}) to {bounds.upper:g} "
        f"({side(bounds.open_upper)})" + (f", in {unit}." if unit else "."),
    ]
    if latest is not None and math.isfinite(latest):
        lines.append(f"The latest value is {latest:g}.")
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


def settle_member(
    first: Mapping[float, float],
    second: Mapping[float, float] | None,
    grid: Grid,
    latest: float | None = None,
) -> Member:
    """
    Keep or drop a member. first: its percentiles. second: its percentiles after the one re-ask, or None if it was
    not asked again or gave nothing. A member with no problem stands. After a re-ask, percentiles that still cannot
    be made a distribution, or still show a slip of units, drop the member. A forecast that is still mostly beyond
    an open bound stands: it was asked once, and it can be right.
    """
    problem = member_problem(first, grid, latest)
    if problem is None:
        return Member(cdf_from_percentiles(first, grid), False, None)
    if second is None:
        if problem[0] == "range":
            return Member(cdf_from_percentiles(first, grid), False, "range")
        return Member(None, False, problem[0])
    again = member_problem(second, grid, latest)
    if again is None or again[0] == "range":
        return Member(cdf_from_percentiles(second, grid), True, problem[0])
    return Member(None, True, again[0])


def pooled_submission(members: Sequence[Member], grid: Grid) -> list[float]:
    """The members that stand, mixed point by point, then the floors and the site's limits (to_submission_p2)."""
    standing = [m.cdf for m in members if m.cdf is not None]
    if not standing:
        raise DistributionError("Every member was dropped")
    return to_submission_p2(mixture(standing), grid)


# A discrete question of up to PMF_MAX_OUTCOMES outcomes: a probability for each outcome (plan 1.7), and for
# beyond each open bound. An answer is (probabilities, below, above). The outcomes are listed, so there is no
# slip of units to look for: an answer is invalid, or mostly beyond a bound, or fine.


def discrete_answer_format(grid: Grid) -> str:
    """The lines a member's answer to such a question must end with."""
    bounds = grid.bounds
    if bounds.inbound_outcome_count is None or grid.outcomes > PMF_MAX_OUTCOMES:
        raise DistributionError(f"A probability for each outcome is asked for up to {PMF_MAX_OUTCOMES} outcomes only")
    values = grid.outcome_values()
    lines = [f"Below {values[0]:g}: XX%"] if bounds.open_lower else []
    lines += [f"{value:g}: XX%" for value in values]
    if bounds.open_upper:
        lines.append(f"Above {values[-1]:g}: XX%")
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
    """settle_member for a discrete answer: one re-ask; a second invalid answer drops the member."""

    def problem(answer: tuple[Sequence[float], float, float]) -> tuple[str, str] | None:
        return discrete_problem(answer[0], grid, below=answer[1], above=answer[2])

    def build(answer: tuple[Sequence[float], float, float]) -> list[float]:
        return cdf_from_pmf(answer[0], grid, below=answer[1], above=answer[2])

    found = problem(first)
    if found is None:
        return Member(build(first), False, None)
    if second is None:
        if found[0] == "range":
            return Member(build(first), False, "range")
        return Member(None, False, found[0])
    again = problem(second)
    if again is None or again[0] == "range":
        return Member(build(second), True, found[0])
    return Member(None, True, again[0])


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
