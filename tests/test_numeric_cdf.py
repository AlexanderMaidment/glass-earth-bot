"""
numeric.py: the full-distribution numeric adapter taken from the spring-bot
branch, with the Spring plan's section 1.7 changes (P2). The first class is
spring-bot's own numeric tests, ported; the rest are new. Every number here is
SYNTHETIC: no question of ours, no forecast of ours, no network. The module is
not wired into main.py, so nothing here tests the live bot.
"""

import math
import random
import unittest

import support  # noqa: F401  (blocks the network)
import guardrails
import numeric
from numeric import (
    PERCENTILES,
    Bounds,
    DistributionError,
    Grid,
    cap_steps,
    cdf_from_percentiles,
    cdf_from_pmf,
    check_site_limits,
    floor_cdf,
    mass_at,
    mixture,
    pchip,
    pchip_slopes,
    range_check,
    to_submission,
    to_submission_p2,
    units_check,
    widen,
)

GRIDS = {
    "open": Grid(Bounds(0, 100, True, True)),
    "closed": Grid(Bounds(0, 100, False, False)),
    "half": Grid(Bounds(0, 100, False, True)),
    "log": Grid(Bounds(1, 1000, True, True, zero_point=0.0)),
    "discrete": Grid(Bounds(-0.5, 10.5, False, True, inbound_outcome_count=11)),
}


def random_stated(rng, name):
    low, high = (1.01, 1400) if name == "log" else (0, 10) if name == "discrete" else (0.1, 99)
    values = sorted(rng.uniform(low, high) for _ in PERCENTILES)
    if name == "discrete":
        values = [float(round(v)) for v in values]
    return dict(zip(PERCENTILES, values))


def steps_of(cdf):
    return [b - a for a, b in zip(cdf, cdf[1:])]


class SpringBotNumericTests(unittest.TestCase):
    """spring/checks/test_forecast.py, NumericTests, as on the spring-bot branch."""

    grids = GRIDS

    def test_random_forecasts_are_always_submittable(self):
        rng = random.Random(7)
        for name, grid in self.grids.items():
            for _ in range(150):
                stated = random_stated(rng, name)
                with self.subTest(name=name, values=list(stated.values())):
                    cdf = to_submission(cdf_from_percentiles(stated, grid), grid)
                    self.assertEqual(len(cdf), grid.points)
                    total = cdf[0] + sum(steps_of(cdf)) + 1 - cdf[-1]
                    self.assertAlmostEqual(total, 1.0, places=9)

    def test_stated_percentiles_are_kept_before_widening(self):
        grid = self.grids["open"]
        stated = dict(zip(PERCENTILES, (5, 12, 18, 25, 33, 40, 48, 60, 70, 78, 90)))
        cdf = cdf_from_percentiles(stated, grid)
        for p, v in stated.items():
            self.assertAlmostEqual(cdf[round(v * 2)], p / 100, places=6)

    def test_a_repeated_whole_number_keeps_its_mass_in_its_own_cell(self):
        grid = self.grids["discrete"]
        stated = dict(zip(PERCENTILES, (2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 6)))
        self.assertGreaterEqual(mass_at(cdf_from_percentiles(stated, grid), 3, grid), 0.70 - 1e-6)

    def test_a_list_of_outcomes_says_what_it_means(self):
        grid = self.grids["discrete"]
        pmf = [0.01] * 11
        pmf[3] = 0.90
        self.assertGreater(mass_at(to_submission(cdf_from_pmf(pmf, grid), grid), 3, grid), 0.84)

    def test_mixture_keeps_the_spread(self):
        grid = self.grids["open"]
        a = cdf_from_percentiles(dict(zip(PERCENTILES, (18, 19, 19.3, 19.6, 19.8, 20, 20.2, 20.4, 20.7, 21, 22))), grid)
        b = cdf_from_percentiles(dict(zip(PERCENTILES, (78, 79, 79.3, 79.6, 79.8, 80, 80.2, 80.4, 80.7, 81, 82))), grid)
        mixed = mixture([a, b])
        self.assertLess(mass_at(mixed, 50, grid), 0.01)
        self.assertGreater(mixed[42] - mixed[38], 0.3)
        with self.assertRaises(DistributionError):
            mixture([a, b[:-1]])

    def test_cap_steps_keeps_the_total(self):
        wide = widen([0.01] * 100 + [0.99] * 101, self.grids["open"].bounds)
        out = cap_steps(wide)
        self.assertLessEqual(max(steps_of(out)), 0.2)
        self.assertAlmostEqual(out[-1], wide[-1])

    def test_masses_add_up_over_every_outcome(self):
        grid = self.grids["discrete"]
        cdf = to_submission(cdf_from_pmf([1 / 11] * 11, grid), grid)
        self.assertAlmostEqual(sum(mass_at(cdf, k, grid) for k in range(11)) + mass_at(cdf, "above_upper_bound", grid), 1.0)

    def test_widen_equals_the_live_guardrail(self):
        rng = random.Random(11)
        for lower in (True, False):
            for upper in (True, False):
                for points in (201, 7, 41):
                    for _ in range(20):
                        raw = sorted(rng.random() for _ in range(points))
                        ours = widen(raw, Bounds(0, 1, lower, upper, inbound_outcome_count=points - 1))
                        theirs = guardrails.widen_cdf(raw, open_lower=lower, open_upper=upper)
                        for a, b in zip(ours, theirs):
                            self.assertAlmostEqual(a, b, places=9)

    def test_the_sites_limits_are_the_guardrails_numbers(self):
        self.assertEqual(numeric.MIN_STEP, guardrails.METACULUS_MIN_STEP)
        self.assertEqual(numeric.MAX_STEP, guardrails.METACULUS_MAX_STEP)
        self.assertEqual(numeric.OPEN_BOUND_MIN, guardrails.METACULUS_OPEN_BOUND_MIN)


class PchipTests(unittest.TestCase):
    def test_it_passes_through_every_knot_and_never_leaves_the_band_between_two(self):
        rng = random.Random(3)
        for _ in range(200):
            n = rng.randint(2, 12)
            xs = sorted(rng.uniform(-0.5, 1.5) for _ in range(n))
            if any(b - a < 1e-6 for a, b in zip(xs, xs[1:])):
                continue
            ys = sorted(rng.random() for _ in range(n))
            slopes = pchip_slopes(xs, ys)
            for x, y in zip(xs, ys):
                self.assertAlmostEqual(pchip(xs, ys, slopes, x), y, places=12)
            previous = -math.inf
            for k in range(401):
                x = xs[0] + (xs[-1] - xs[0]) * k / 400
                value = pchip(xs, ys, slopes, x)
                self.assertGreaterEqual(value, previous - 1e-12, "a CDF never falls")
                self.assertGreaterEqual(value, ys[0] - 1e-12)
                self.assertLessEqual(value, ys[-1] + 1e-12)
                previous = value

    def test_two_knots_are_a_straight_line_and_the_ends_are_flat(self):
        xs, ys = [0.0, 1.0], [0.2, 0.8]
        slopes = pchip_slopes(xs, ys)
        self.assertAlmostEqual(pchip(xs, ys, slopes, 0.25), 0.35)
        self.assertEqual(pchip(xs, ys, slopes, -3), 0.2)
        self.assertEqual(pchip(xs, ys, slopes, 7), 0.8)

    def test_a_flat_stretch_stays_flat(self):
        xs, ys = [0.0, 1.0, 2.0, 3.0], [0.1, 0.5, 0.5, 0.9]
        slopes = pchip_slopes(xs, ys)
        for k in range(11):
            self.assertAlmostEqual(pchip(xs, ys, slopes, 1 + k / 10), 0.5, places=12)

    def test_knots_that_do_not_rise_are_refused(self):
        for xs in ([0.0, 0.0, 1.0], [1.0, 0.5], [0.0]):
            with self.assertRaises(DistributionError):
                pchip_slopes(xs, [0.1] * len(xs))

    def test_the_cdf_is_the_cubic_between_distinct_percentiles_and_lines_where_values_tie(self):
        grid = GRIDS["open"]
        stated = dict(zip(PERCENTILES, (5, 12, 18, 25, 33, 40, 48, 60, 70, 78, 90)))
        cdf = cdf_from_percentiles(stated, grid)
        # At 34, a seventh of the way from the 35th percentile (33) to the
        # median (40), a straight line gives 0.35 + 0.15 / 7; the cubic bends
        # away from it. (Half way, a cubic with like slopes meets the line.)
        between = cdf[68]
        self.assertTrue(0.35 < between < 0.50)
        self.assertGreater(abs(between - (0.35 + 0.15 / 7)), 5e-4)
        self.assertEqual(cdf, sorted(cdf))
        # A tie is a point mass: straight lines keep the jump at the value.
        tied = dict(zip(PERCENTILES, (5, 12, 18, 25, 40, 40, 40, 60, 70, 78, 90)))
        jump = cdf_from_percentiles(tied, grid)
        self.assertAlmostEqual(jump[80], 0.65, places=6)
        self.assertLess(jump[79], 0.36)

    def test_a_log_scale_is_interpolated_on_its_own_scale(self):
        grid = GRIDS["log"]
        stated = dict(zip(PERCENTILES, (2, 4, 6, 10, 18, 30, 55, 100, 200, 400, 800)))
        cdf = cdf_from_percentiles(stated, grid)
        self.assertEqual(cdf, sorted(cdf))
        for p, v in stated.items():
            place = grid.location(v) * 200
            low, high = cdf[math.floor(place)], cdf[min(200, math.ceil(place))]
            self.assertTrue(low - 1e-9 <= p / 100 <= high + 1e-9, (p, v, low, high))


class FloorsAndLimitsTests(unittest.TestCase):
    def test_random_forecasts_meet_the_sites_limits_and_the_tail_floor(self):
        rng = random.Random(21)
        for name, grid in GRIDS.items():
            for _ in range(150):
                stated = random_stated(rng, name)
                with self.subTest(name=name, values=list(stated.values())):
                    cdf = to_submission_p2(cdf_from_percentiles(stated, grid), grid)
                    check_site_limits(cdf, grid.bounds)
                    steps = steps_of(cdf)
                    self.assertGreaterEqual(min(steps), 0.01 / grid.outcomes - 1e-9)
                    self.assertLessEqual(max(steps), 38 / grid.outcomes + 1e-9)
                    if grid.bounds.open_lower:
                        self.assertGreaterEqual(cdf[0], 0.02 - 1e-9)
                    else:
                        self.assertEqual(cdf[0], 0.0)
                    if grid.bounds.open_upper:
                        self.assertGreaterEqual(1 - cdf[-1], 0.02 - 1e-9)
                    else:
                        self.assertEqual(cdf[-1], 1.0)

    def test_the_floor_is_two_percent_a_side_and_a_larger_stated_tail_is_kept(self):
        bounds = Bounds(0, 100, True, True)
        thin = floor_cdf([0.001 + 0.998 * i / 200 for i in range(201)], bounds)
        self.assertAlmostEqual(thin[0], 0.02)
        self.assertAlmostEqual(thin[-1], 0.98)
        fat = floor_cdf([0.10 + 0.60 * i / 200 for i in range(201)], bounds)
        self.assertAlmostEqual(fat[0], 0.10)
        self.assertAlmostEqual(fat[-1], 0.70)

    def test_there_is_no_blanket_widening(self):
        # A narrow forecast keeps its width: the only even share is the
        # floor, by default 5% (N1), the live guardrail's share but with no
        # other widening. Every step but the forecaster's own holds exactly
        # that share / outcomes. At 1% the share runs as 1.01%.
        bounds = Bounds(0, 100, False, False)
        narrow = [0.0] * 100 + [1.0] * 101
        floored = floor_cdf(narrow, bounds)
        self.assertGreater(floored[100] - floored[99], 0.95)
        share = numeric.even_share()
        self.assertEqual(share, 0.05)
        self.assertAlmostEqual(numeric.even_share(0.01), 0.0101, places=12)
        for i, step in enumerate(steps_of(floored)):
            if i != 99:
                self.assertAlmostEqual(step, share / 200, delta=2e-10)
        self.assertAlmostEqual(floored[100] - floored[99], 1 - share + share / 200, delta=2e-10)
        widened = widen(narrow, bounds)
        self.assertLess(widened[100] - widened[99], 0.96)

    def test_the_step_cap_comes_from_the_questions_own_grid(self):
        # 201 points: one step may hold at most 38 / 200 = 0.19.
        spike = [0.0] * 100 + [1.0] * 101
        sent = to_submission_p2(spike, GRIDS["closed"])
        self.assertLessEqual(max(steps_of(sent)), 0.19 + 1e-9)
        # 11 points: the cap is 38 / 10, more than everything, so a 90% step
        # is sent as it is. A flat 0.2 here is the mistake the plan names.
        small = Grid(Bounds(0, 10, False, False, inbound_outcome_count=10))
        pmf = [0.9] + [0.1 / 9] * 9
        sent = to_submission_p2(cdf_from_pmf(pmf, small), small)
        self.assertGreater(max(steps_of(sent)), 0.85)
        check_site_limits(sent, small.bounds)

    def test_the_sites_limits_refuse_what_the_site_would(self):
        open_both = Bounds(0, 100, True, True)
        closed = Bounds(0, 100, False, False)
        good = [0.02 + 0.96 * i / 200 for i in range(201)]
        check_site_limits(good, open_both)
        flat = list(good)
        flat[50] = flat[49]
        spike = [0.02] * 100 + [0.98] * 101
        cases = (
            (flat, open_both, "under the least allowed"),
            (spike, open_both, "under the least allowed"),
            ([0.0005 + 0.9990 * i / 200 for i in range(201)], open_both, "open lower bound"),
            ([0.02 + 0.9799 * i / 200 for i in range(201)], open_both, "open upper bound"),
            (good, closed, "must be 0 at a closed lower bound"),
            ([i / 200 * 0.99 for i in range(201)], closed, "must be 1 at a closed upper bound"),
        )
        for cdf, bounds, message in cases:
            with self.assertRaisesRegex(DistributionError, message):
                check_site_limits(cdf, bounds)
        too_tall = floor_cdf([0.0] * 100 + [1.0] * 101, closed)
        with self.assertRaisesRegex(DistributionError, "over the limit"):
            check_site_limits(too_tall, closed)

    def test_a_forecast_with_nothing_inside_the_range_is_refused(self):
        for cdf in ([0.5] * 201, [0.995 + 0.004 * i / 200 for i in range(201)]):
            with self.assertRaises(DistributionError):
                floor_cdf(cdf, Bounds(0, 100, True, True))
        with self.assertRaises(DistributionError):
            floor_cdf([0.5, 0.4, 0.6], Bounds(0, 100, True, True))
        # The threshold is the even share (finding 12): 94% below and the 2%
        # tail floor above leave 4% inside, enough for an even floor of 1%
        # and not for one of 5%.
        mostly_below = [0.94 + 0.04 * i / 200 for i in range(201)]
        floor_cdf(mostly_below, Bounds(0, 100, True, True), even_floor=0.01)
        with self.assertRaisesRegex(DistributionError, "Almost all of the forecast lies beyond"):
            floor_cdf(mostly_below, Bounds(0, 100, True, True), even_floor=0.05)


class ChecksBeforeAReAskTests(unittest.TestCase):
    def test_units_check(self):
        bounds = Bounds(0, 500, False, True)
        self.assertIsNone(units_check(120.0, bounds))
        self.assertIsNone(units_check(120.0, bounds, latest=95.0))
        self.assertIn("outside the question's range", units_check(120000.0, bounds))
        self.assertIn("outside the question's range", units_check(-1.0, bounds))
        # In range, but a thousandth of the latest value: millions against billions.
        self.assertIn("times the latest value", units_check(0.3, bounds, latest=310.0))
        wide = Bounds(0, 10_000_000, False, True)
        self.assertIn("times the latest value", units_check(4_200_000.0, wide, latest=4_100.0))
        self.assertIsNone(units_check(4_200.0, wide, latest=4_100.0))
        # A latest value of zero, or none, says nothing.
        self.assertIsNone(units_check(0.3, bounds, latest=0.0))
        self.assertEqual(units_check(float("nan"), bounds), "the median is not a number")

    def test_range_check(self):
        self.assertIsNone(range_check([0.1 + 0.8 * i / 200 for i in range(201)]))
        self.assertIn("60% of the forecast lies below the lower bound", range_check([0.6 + 0.3 * i / 200 for i in range(201)]))
        self.assertIn("50% of the forecast lies above the upper bound", range_check([0.1 + 0.4 * i / 200 for i in range(201)]))
        self.assertEqual(range_check([]), "the forecast is empty")


FINE = {1: 10, 5: 20, 10: 25, 20: 32, 35: 40, 50: 47, 65: 54, 80: 62, 90: 70, 95: 78, 99: 90}
MOSTLY_ABOVE = {1: 80, 5: 90, 10: 95, 20: 100, 35: 105, 50: 110, 65: 115, 80: 120, 90: 130, 95: 140, 99: 160}
WRONG_UNITS = {p: v * 1_000_000 for p, v in FINE.items()}


class OneMemberTests(unittest.TestCase):
    """Plan 1.7's checks on one member, the one re-ask, and the pooled forecast. Synthetic numbers only."""

    def test_the_answer_format_asks_for_eleven_percentiles_and_each_open_tail(self):
        text = numeric.answer_format(GRIDS["half"].bounds)
        for p in PERCENTILES:
            self.assertIn(f"Percentile {p}: XX", text)
        self.assertEqual(text.count("Percentile "), 11)
        self.assertIn("Unit: ", text)
        self.assertIn("Probability above 100: XX%", text)
        self.assertNotIn("Probability below", text)
        both = numeric.answer_format(GRIDS["open"].bounds)
        self.assertIn("Probability below 0: XX%", both)

    def test_a_units_slip_is_a_factor_of_a_thousand_and_not_a_median_just_past_an_open_bound(self):
        bounds = GRIDS["open"].bounds
        self.assertIsNone(numeric.units_slip(47.0, bounds))
        self.assertIsNone(numeric.units_slip(110.0, bounds))  # beyond the open bound: range_check's matter
        self.assertIn("largest value in the question's range", numeric.units_slip(47_000_000.0, bounds))
        self.assertIn("times the latest value", numeric.units_slip(47.0, bounds, latest=0.045))
        self.assertIsNone(numeric.units_slip(47.0, bounds, latest=45.0))
        high = Bounds(100, 500, True, True)
        self.assertIn("under a thousandth", numeric.units_slip(0.0003, high))
        # 250 in a range of 0 to 500, written a thousand times too large, is under 1,000 times the upper bound
        # and still a slip: it lies far more than ten range-widths outside. Seven widths outside is not.
        wide = Bounds(0, 500, False, True)
        self.assertIn("times the width of the question's range", numeric.units_slip(250_000.0, wide))
        self.assertIsNone(numeric.units_slip(4_000.0, wide))
        self.assertIn("times the width", numeric.units_slip(-6_000.0, Bounds(0, 500, True, True)))
        # On a log scale a factor of 10 beyond a bound, from the zero point, counts too (its counterpart of ten
        # widths): 20,000 on 1 to 1,000 is a slip, 5,000 is range_check's matter, and 0.05 is under a tenth of 1.
        log = Bounds(1, 1000, True, True, zero_point=0.0)
        self.assertIn("20 times the question's upper bound", numeric.units_slip(20_000.0, log))
        self.assertIsNone(numeric.units_slip(5_000.0, log))
        self.assertIn("under a tenth of the question's lower bound", numeric.units_slip(0.05, log))
        self.assertEqual(numeric.units_slip(float("inf"), bounds), "the median is not a number")

    def test_member_problem_names_the_kind(self):
        grid = GRIDS["open"]
        self.assertIsNone(numeric.member_problem(FINE, grid))
        self.assertIsNone(numeric.member_problem(FINE, grid, latest=45.0))
        self.assertEqual(numeric.member_problem(WRONG_UNITS, grid)[0], "units")
        self.assertEqual(numeric.member_problem(FINE, grid, latest=0.045)[0], "units")
        kind, message = numeric.member_problem(MOSTLY_ABOVE, grid)
        self.assertEqual(kind, "range")
        self.assertIn("of the forecast lies above the upper bound", message)
        # The same numbers on a closed range cannot be a distribution at all.
        self.assertEqual(numeric.member_problem(MOSTLY_ABOVE, GRIDS["closed"])[0], "invalid")
        self.assertEqual(numeric.member_problem({}, grid)[0], "invalid")
        self.assertEqual(numeric.member_problem({10: 5, 50: 4, 90: 3, 20: 6, 80: 2}, grid)[0], "invalid")

    def test_the_re_ask_shows_the_mismatch_the_range_and_the_latest_value(self):
        grid = GRIDS["half"]
        problem = numeric.member_problem(WRONG_UNITS, grid, latest=45.0)
        text = numeric.reask_text(problem, grid.bounds, latest=45.0, unit="US$ billion")
        self.assertIn(problem[1], text)
        self.assertIn("0 (closed: the answer cannot lie beyond it) to 100 (open: the answer can lie beyond it)", text)
        self.assertIn("in US$ billion.", text)
        self.assertIn("The latest value is 45.", text)
        self.assertNotIn("latest value is", numeric.reask_text(problem, grid.bounds))

    def test_a_member_with_no_problem_stands_without_a_re_ask(self):
        member = numeric.settle_member(FINE, None, GRIDS["open"])
        self.assertEqual((member.dropped, member.asked_again, member.kind), (False, False, None))
        self.assertEqual(member.cdf, cdf_from_percentiles(FINE, GRIDS["open"]))

    def test_a_units_slip_fixed_on_the_re_ask_stands_and_one_repeated_is_dropped(self):
        grid = GRIDS["open"]
        fixed = numeric.settle_member(WRONG_UNITS, FINE, grid)
        self.assertEqual((fixed.dropped, fixed.asked_again, fixed.kind), (False, True, "units"))
        self.assertEqual(fixed.cdf, cdf_from_percentiles(FINE, grid))
        repeated = numeric.settle_member(WRONG_UNITS, WRONG_UNITS, grid)
        self.assertEqual((repeated.dropped, repeated.asked_again, repeated.kind), (True, True, "units"))
        unanswered = numeric.settle_member(WRONG_UNITS, None, grid)
        self.assertEqual((unanswered.dropped, unanswered.asked_again, unanswered.kind), (True, False, "units"))
        garbled = numeric.settle_member(WRONG_UNITS, {50: 3.0}, grid)
        self.assertEqual((garbled.dropped, garbled.kind), (True, "invalid"))

    def test_a_forecast_still_beyond_an_open_bound_after_the_re_ask_stands(self):
        grid = GRIDS["open"]
        held = numeric.settle_member(MOSTLY_ABOVE, MOSTLY_ABOVE, grid)
        self.assertEqual((held.dropped, held.asked_again, held.kind), (False, True, "range"))
        self.assertEqual(held.cdf, cdf_from_percentiles(MOSTLY_ABOVE, grid))
        moved = numeric.settle_member(MOSTLY_ABOVE, FINE, grid)
        self.assertEqual(moved.cdf, cdf_from_percentiles(FINE, grid))
        not_asked = numeric.settle_member(MOSTLY_ABOVE, None, grid)
        self.assertEqual((not_asked.dropped, not_asked.asked_again, not_asked.kind), (False, False, "range"))
        # A range problem answered with a units slip keeps the first answer (finding 4): it was valid.
        worse = numeric.settle_member(MOSTLY_ABOVE, WRONG_UNITS, grid)
        self.assertEqual((worse.dropped, worse.asked_again, worse.kind), (False, True, "range"))
        self.assertEqual(worse.cdf, cdf_from_percentiles(MOSTLY_ABOVE, grid))

    def test_the_kind_is_all_that_a_log_may_show(self):
        for first, second in ((WRONG_UNITS, WRONG_UNITS), (MOSTLY_ABOVE, MOSTLY_ABOVE), (WRONG_UNITS, None)):
            member = numeric.settle_member(first, second, GRIDS["open"])
            self.assertIn(member.kind, numeric.PROBLEM_KINDS)
            self.assertFalse(any(ch.isdigit() for ch in member.kind))

    def test_a_stated_tail_is_one_more_point_and_a_contradiction_is_invalid(self):
        grid = GRIDS["open"]
        stated = numeric.with_tails(FINE, grid.bounds, below=0.005, above=0.004)
        self.assertEqual(len(stated), 13)
        cdf = cdf_from_percentiles(stated, grid)
        self.assertAlmostEqual(cdf[0], 0.005, places=6)
        self.assertAlmostEqual(cdf[-1], 0.996, places=6)
        # 3% above the upper bound cannot go with a 99th percentile inside the range.
        clash = numeric.with_tails(FINE, grid.bounds, above=0.03)
        self.assertEqual(numeric.member_problem(clash, grid)[0], "invalid")
        # A tail at a level already stated must agree with that percentile (finding 5): 5% below 0 against a 5th
        # percentile of 20 is refused, not dropped without a word; a 5th percentile within a hundredth of the
        # scale of the bound is replaced by the bound.
        with self.assertRaisesRegex(DistributionError, "contradicts the stated 5th percentile"):
            numeric.with_tails(FINE, grid.bounds, below=0.05)
        near = {**FINE, 1: -3, 5: 0.5}
        self.assertEqual(numeric.with_tails(near, grid.bounds, below=0.05)[5.0], 0.0)
        # A tail on a closed bound, or of nothing, adds no point.
        self.assertEqual(len(numeric.with_tails(FINE, GRIDS["closed"].bounds, below=0.1, above=0.1)), 11)
        self.assertEqual(len(numeric.with_tails(FINE, grid.bounds, below=0.0, above=None)), 11)

    def test_the_pooled_forecast_leaves_out_dropped_members_and_meets_the_site_limits(self):
        for name in ("open", "half", "closed"):
            grid = GRIDS[name]
            shifted = {p: v + 6 for p, v in FINE.items()}
            members = [
                numeric.settle_member(FINE, None, grid),
                numeric.settle_member(shifted, None, grid),
                numeric.settle_member(WRONG_UNITS, WRONG_UNITS, grid),
            ]
            self.assertEqual([m.dropped for m in members], [False, False, True])
            cdf = numeric.pooled_submission(members, grid)
            check_site_limits(cdf, grid.bounds)
            self.assertEqual(cdf, to_submission_p2(mixture([members[0].cdf, members[1].cdf]), grid))
            if grid.bounds.open_lower:
                self.assertGreaterEqual(cdf[0], numeric.TAIL_FLOOR - 1e-9)
            if grid.bounds.open_upper:
                self.assertGreaterEqual(1 - cdf[-1], numeric.TAIL_FLOOR - 1e-9)
        with self.assertRaises(DistributionError):
            numeric.pooled_submission([numeric.settle_member(WRONG_UNITS, None, GRIDS["open"])], GRIDS["open"])


class DiscreteMemberTests(unittest.TestCase):
    """A probability for each outcome on a discrete question (SYNTHETIC: outcomes 0 to 10, open above)."""

    FINE = ([0.02, 0.05, 0.10, 0.18, 0.22, 0.18, 0.10, 0.07, 0.04, 0.02, 0.01], 0.0, 0.01)
    TOO_FEW = ([0.5, 0.5], 0.0, 0.0)
    MOSTLY_ABOVE = ([0.01] * 11, 0.0, 0.89)

    def test_the_format_lists_every_outcome_and_the_open_side(self):
        lines = numeric.discrete_answer_format(GRIDS["discrete"]).splitlines()
        self.assertEqual(len(lines), 12)
        self.assertEqual((lines[0], lines[10], lines[11]), ("0: XX%", "10: XX%", "Above 10: XX%"))
        with self.assertRaises(DistributionError):
            numeric.discrete_answer_format(GRIDS["open"])
        with self.assertRaises(DistributionError):
            numeric.discrete_answer_format(Grid(Bounds(-0.5, 60.5, False, False, inbound_outcome_count=61)))

    def test_the_checks_name_the_kind(self):
        grid = GRIDS["discrete"]
        pmf, below, above = self.FINE
        self.assertIsNone(numeric.discrete_problem(pmf, grid, below=below, above=above))
        self.assertEqual(numeric.discrete_problem(self.TOO_FEW[0], grid)[0], "invalid")
        self.assertEqual(numeric.discrete_problem(self.MOSTLY_ABOVE[0], grid, above=0.89)[0], "range")
        # Nothing can lie below a closed lower bound.
        self.assertEqual(numeric.discrete_problem(pmf, grid, below=0.2, above=above)[0], "invalid")
        self.assertEqual(numeric.discrete_problem([None] * 11, grid)[0], "invalid")

    def test_one_re_ask_then_the_member_stands_or_is_dropped_and_the_pool_meets_the_limits(self):
        grid = GRIDS["discrete"]
        fine = numeric.settle_discrete_member(self.FINE, None, grid)
        self.assertEqual((fine.dropped, fine.asked_again, fine.kind), (False, False, None))
        fixed = numeric.settle_discrete_member(self.TOO_FEW, self.FINE, grid)
        self.assertEqual((fixed.dropped, fixed.asked_again, fixed.kind), (False, True, "invalid"))
        gone = numeric.settle_discrete_member(self.TOO_FEW, self.TOO_FEW, grid)
        self.assertEqual((gone.dropped, gone.asked_again, gone.kind), (True, True, "invalid"))
        unanswered = numeric.settle_discrete_member(self.TOO_FEW, None, grid)
        self.assertEqual((unanswered.dropped, unanswered.kind), (True, "invalid"))
        held = numeric.settle_discrete_member(self.MOSTLY_ABOVE, self.MOSTLY_ABOVE, grid)
        self.assertEqual((held.dropped, held.asked_again, held.kind), (False, True, "range"))
        # A valid first answer survives a bad re-ask (finding 4).
        kept = numeric.settle_discrete_member(self.MOSTLY_ABOVE, self.TOO_FEW, grid)
        self.assertEqual((kept.dropped, kept.asked_again, kept.kind), (False, True, "range"))
        self.assertEqual(kept.cdf, cdf_from_pmf(self.MOSTLY_ABOVE[0], grid, above=self.MOSTLY_ABOVE[2]))
        cdf = numeric.pooled_submission([fine, fixed, gone], grid, even_floor=0.01)
        check_site_limits(cdf, grid.bounds)
        self.assertEqual(len(cdf), 12)
        self.assertEqual(cdf[0], 0.0)
        self.assertGreaterEqual(1 - cdf[-1], numeric.TAIL_FLOOR - 1e-9)
        # The most likely outcome (4) is still the most likely after the floors.
        masses = steps_of(cdf)
        self.assertEqual(masses.index(max(masses)), 4)


class WholePathSweepTests(unittest.TestCase):
    """
    Many SYNTHETIC questions through the whole P2 path: three members each, stated tails, the checks, the pooled
    forecast. Every CDF that would be sent must meet the site's limits, checked here a second way: straight from
    the numbers guardrails.py records from Metaculus's API documentation, not through numeric.check_site_limits.
    """

    def assert_the_site_would_accept(self, cdf, bounds):
        outcomes = len(cdf) - 1
        steps = steps_of(cdf)
        self.assertGreaterEqual(min(steps), guardrails.METACULUS_MIN_STEP / outcomes - guardrails.CDF_TOLERANCE)
        self.assertLessEqual(max(steps), guardrails.METACULUS_MAX_STEP / outcomes + guardrails.CDF_TOLERANCE)
        for is_open, value, closed_at in ((bounds.open_lower, cdf[0], 0.0), (bounds.open_upper, cdf[-1], 1.0)):
            if is_open:
                self.assertGreaterEqual(value, guardrails.METACULUS_OPEN_BOUND_MIN)
                self.assertLessEqual(value, 1 - guardrails.METACULUS_OPEN_BOUND_MIN)
            else:
                self.assertEqual(value, closed_at)

    def test_the_live_guardrails_check_is_stricter_than_the_site_and_refuses_a_p2_forecast(self):
        # A fact for the wiring. guardrails.check_cdf, which main.py runs today, also demands the live guardrail's
        # own floor: every step at least 5% / outcomes (its even spread). At a 1% floor (N1's lowest setting) P2
        # keeps only the site's 0.01 / outcomes and its spare, so a sharp P2 forecast fails the live check while the
        # site would take it. P2 forecasts need check_p2_cdf and check_site_limits as their last checks. At the 5%
        # default, and in spring-bot's to_submission, which keeps the 5%, a forecast passes both.
        grid = GRIDS["open"]
        sharp = {1: 40, 5: 44, 10: 46, 20: 48, 35: 49, 50: 50, 65: 51, 80: 52, 90: 54, 95: 56, 99: 60}
        raw = cdf_from_percentiles(sharp, grid)
        p2 = to_submission_p2(raw, grid, even_floor=0.01)
        self.assert_the_site_would_accept(p2, grid.bounds)
        with self.assertRaises(ValueError):
            guardrails.check_cdf(p2, open_lower=True, open_upper=True)
        guardrails.check_cdf(to_submission_p2(raw, grid), open_lower=True, open_upper=True)
        guardrails.check_cdf(to_submission(raw, grid), open_lower=True, open_upper=True)

    def test_every_pooled_forecast_meets_the_sites_limits(self):
        rng = random.Random(20261206)
        for name, grid in GRIDS.items():
            bounds, sent = grid.bounds, 0
            for _ in range(80):
                members = []
                for _member in range(3):
                    stated = numeric.with_tails(
                        random_stated(rng, name),
                        bounds,
                        below=rng.choice([None, 0.002, 0.03]),
                        above=rng.choice([None, 0.002, 0.03]),
                    )
                    members.append(numeric.settle_member(stated, None, grid))
                if all(m.dropped for m in members):
                    continue
                with self.subTest(name=name, kinds=[m.kind for m in members]):
                    cdf = numeric.pooled_submission(members, grid)
                    self.assertEqual(len(cdf), grid.points)
                    self.assert_the_site_would_accept(cdf, bounds)
                    check_site_limits(cdf, bounds)
                    if bounds.open_lower:
                        self.assertGreaterEqual(cdf[0], numeric.TAIL_FLOOR - 1e-9)
                    if bounds.open_upper:
                        self.assertGreaterEqual(1 - cdf[-1], numeric.TAIL_FLOOR - 1e-9)
                    sent += 1
            self.assertGreaterEqual(sent, 40, f"{name}: too few forecasts reached the check to mean anything")

    def test_a_date_question_is_the_same_path_on_timestamps(self):
        # SYNTHETIC: a date range of one year, open above, as seconds since 1970 (how main.py holds a date).
        start, year = 1_800_000_000.0, 365 * 86400.0
        grid = Grid(Bounds(start, start + year, False, True))
        shares = (0.02, 0.06, 0.10, 0.18, 0.30, 0.42, 0.55, 0.70, 0.84, 0.93, 1.05)
        first = {p: start + share * year for p, share in zip(PERCENTILES, shares)}
        second = {p: v + 20 * 86400.0 for p, v in first.items()}
        self.assertIsNone(numeric.member_problem(first, grid))
        # A date a thousand times too large (milliseconds for seconds) is a slip of units.
        self.assertEqual(numeric.member_problem({p: v * 1000 for p, v in first.items()}, grid)[0], "units")
        members = [numeric.settle_member(first, None, grid), numeric.settle_member(second, None, grid)]
        cdf = numeric.pooled_submission(members, grid)
        self.assert_the_site_would_accept(cdf, grid.bounds)
        self.assertEqual(cdf[0], 0.0)
        self.assertGreaterEqual(1 - cdf[-1], numeric.TAIL_FLOOR - 1e-9)
        # The pooled median lies between the two members' medians.
        middle = next(i for i, v in enumerate(cdf) if v >= 0.5) / (grid.points - 1)
        self.assertGreater(middle, 0.40)
        self.assertLess(middle, 0.50)


if __name__ == "__main__":
    unittest.main()
