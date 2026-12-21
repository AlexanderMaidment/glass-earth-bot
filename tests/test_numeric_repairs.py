"""
numeric.py's repairs for P2's audit findings 1 to 8, 10 and 12 (part 1 of
the P2 build). numeric.py is still not wired into main.py. Every number here
is SYNTHETIC: made-up answers on made-up ranges, no question or forecast of
ours, no network, no clock.
"""

import faulthandler
import itertools
import math
import unittest

import support  # noqa: F401  (blocks the network)
import numeric
from numeric import (
    PERCENTILES,
    Bounds,
    DistributionError,
    Grid,
    Member,
    cdf_from_percentiles,
    cdf_from_pmf,
    check_site_limits,
    floor_cdf,
    member_problem,
    pchip,
    pchip_slopes,
    range_check,
    settle_kinds,
    settle_member,
    to_submission_p2,
    units_slip,
    with_tails,
)

FLOORS = (0.01, 0.02, 0.05)
OPEN = Grid(Bounds(0, 100, True, True))
CLOSED_BELOW = Grid(Bounds(0, 100, False, True))
CLOSED = Grid(Bounds(0, 100, False, False))
CLOSED_ABOVE = Grid(Bounds(0, 100, True, False))
FINE = {1: 10, 5: 20, 10: 25, 20: 32, 35: 40, 50: 47, 65: 54, 80: 62, 90: 70, 95: 78, 99: 90}
MOSTLY_ABOVE = {1: 80, 5: 90, 10: 95, 20: 100, 35: 105, 50: 110, 65: 115, 80: 120, 90: 130, 95: 140, 99: 160}
WRONG_UNITS = {p: v * 1_000_000 for p, v in FINE.items()}


def setUpModule() -> None:
    faulthandler.dump_traceback_later(120, exit=True)


def tearDownModule() -> None:
    faulthandler.cancel_dump_traceback_later()


def steps_of(cdf):
    return [b - a for a, b in zip(cdf, cdf[1:])]


class ClosedBoundTests(unittest.TestCase):
    """Finding 1: probability stated at a closed bound stays in the step next to it."""

    def test_thirty_percent_under_a_closed_lower_bound_stays_in_bucket_one(self):
        # 30% at the closed lower bound 0, two of the values a hair under it
        # (within a hundredth of the scale, so held at the bound). Cell 1
        # would hold 31% (c), over the step cap of 38 / 200 = 0.19, so it
        # holds the cap at every floor.
        thirty = {1: -0.5, 5: -0.2, 10: 0, 20: 0, 30: 0, 50: 8, 65: 15, 80: 25, 90: 35, 95: 45, 99: 60}
        for grid in (CLOSED_BELOW, CLOSED):
            raw = cdf_from_percentiles(thirty, grid)
            self.assertEqual(raw[0], 0.0)
            self.assertGreater(raw[1], 0.30)
            for floor in FLOORS:
                with self.subTest(upper_open=grid.bounds.open_upper, floor=floor):
                    sent = to_submission_p2(raw, grid, even_floor=floor)
                    self.assertEqual(sent[0], 0.0)
                    self.assertAlmostEqual(sent[1] - sent[0], 0.19, delta=numeric.TOLERANCE)
                    check_site_limits(sent, grid.bounds)
        # 15% at the bound stays under the cap: at least 90% of it (e) stays in cell 1.
        fifteen = {1: 0, 5: 0, 10: 0, 15: 0, 30: 10, 50: 25, 70: 40, 90: 60, 99: 80}
        raw = cdf_from_percentiles(fifteen, CLOSED_BELOW)
        for floor in FLOORS:
            with self.subTest(case="15%", floor=floor):
                sent = to_submission_p2(raw, CLOSED_BELOW, even_floor=floor)
                self.assertEqual(sent[0], 0.0)
                self.assertGreaterEqual(sent[1], 0.135)
                self.assertLess(sent[1], 0.19)

    def test_held_mass_at_a_closed_lower_bound_is_not_read_as_beyond_the_range(self):
        half = {1: 0, 5: 0, 10: 0, 20: 0, 35: 0, 50: 0, 65: 5, 80: 10, 90: 20, 95: 30, 99: 50}
        cdf = cdf_from_percentiles(half, CLOSED_BELOW)
        self.assertEqual(cdf[0], 0.0)
        self.assertIsNone(range_check(cdf))
        self.assertIsNone(member_problem(half, CLOSED_BELOW))
        self.assertGreaterEqual(cdf[1], 0.50)

    def test_a_closed_upper_bound_keeps_its_mass_in_the_last_step(self):
        # 10% at the closed upper bound 100.
        top = {1: 20, 5: 30, 10: 40, 20: 50, 35: 60, 50: 70, 65: 80, 80: 90, 90: 100, 95: 100, 99: 100}
        for grid in (CLOSED_ABOVE, CLOSED):
            raw = cdf_from_percentiles(top, grid)
            self.assertEqual(raw[-1], 1.0)
            last = raw[-1] - raw[-2]
            self.assertGreater(last, 0.10)
            for floor in FLOORS:
                with self.subTest(lower_open=grid.bounds.open_lower, floor=floor):
                    sent = to_submission_p2(raw, grid, even_floor=floor)
                    self.assertEqual(sent[-1], 1.0)
                    self.assertGreaterEqual(sent[-1] - sent[-2], 0.9 * last)
                    check_site_limits(sent, grid.bounds)


class RefusalTests(unittest.TestCase):
    """Finding 2: numeric.py still refuses these four; the wiring sends each to today's path."""

    def test_the_four_refusals_still_raise_in_numeric(self):
        with self.assertRaisesRegex(DistributionError, "Every member was dropped"):
            numeric.pooled_submission([Member(None, True, "units"), Member(None, False, "invalid")], OPEN)
        mostly_below = [0.97 + 0.01 * i / 200 for i in range(201)]
        with self.assertRaisesRegex(DistributionError, "Almost all of the forecast lies beyond"):
            to_submission_p2(mostly_below, OPEN)
        same = {p: 40.0 for p in PERCENTILES}
        with self.assertRaisesRegex(DistributionError, "Every percentile has the same value"):
            cdf_from_percentiles(same, OPEN)
        self.assertEqual(member_problem(same, OPEN)[0], "invalid")
        # A median more than ten range-widths beyond a bound on a linear scale, given twice.
        far = {p: v + 6000 for p, v in FINE.items()}
        wide = Grid(Bounds(0, 500, True, True))
        self.assertEqual(member_problem(far, wide)[0], "units")
        dropped = settle_member(far, far, wide)
        self.assertEqual((dropped.dropped, dropped.kind), (True, "units"))


class SettleTests(unittest.TestCase):
    """Finding 4: a valid first answer is never thrown away for a bad re-ask."""

    def test_settle_kinds_follows_its_table(self):
        not_asked = "not asked"
        table = {
            (None, not_asked): "first",
            (None, None): "first",
            (None, "invalid"): "first",
            (None, "units"): "first",
            (None, "range"): "first",
            ("invalid", not_asked): "drop",
            ("invalid", None): "second",
            ("invalid", "invalid"): "drop",
            ("invalid", "units"): "drop",
            ("invalid", "range"): "second",
            ("units", not_asked): "drop",
            ("units", None): "second",
            ("units", "invalid"): "drop",
            ("units", "units"): "drop",
            ("units", "range"): "second",
            ("range", not_asked): "first",
            ("range", None): "second",
            ("range", "invalid"): "first",
            ("range", "units"): "first",
            ("range", "range"): "second",
        }
        firsts = (None, *numeric.PROBLEM_KINDS)
        seconds = (not_asked, None, *numeric.PROBLEM_KINDS)
        # Every soft problem leaves its answer usable, as range does: a table of the same shape.
        for kind in numeric.SOFT_KINDS:
            table |= {(kind if a == "range" else a, kind if b == "range" else b): won for (a, b), won in table.items()}
        for a, b in itertools.product(numeric.SOFT_KINDS, repeat=2):
            table[a, b] = "second"
        self.assertEqual(set(table), set(itertools.product(firsts, seconds)))
        for (first, second), expected in table.items():
            with self.subTest(first=first, second=second):
                asked = second != not_asked
                self.assertEqual(settle_kinds(first, second if asked else None, asked), expected)
        with self.assertRaises(ValueError):
            settle_kinds("garbled", None, True)

    def test_a_valid_first_answer_survives_a_bad_reask(self):
        for second in (WRONG_UNITS, {50: 3.0}, {p: 40.0 for p in PERCENTILES}):
            with self.subTest(second=sorted(second.items())[:2]):
                member = settle_member(MOSTLY_ABOVE, second, OPEN)
                self.assertEqual((member.dropped, member.asked_again, member.kind), (False, True, "range"))
                self.assertEqual(member.cdf, cdf_from_percentiles(MOSTLY_ABOVE, OPEN))
        # A first answer that was not valid is still dropped after a bad re-ask.
        gone = settle_member(WRONG_UNITS, {50: 3.0}, OPEN)
        self.assertEqual((gone.dropped, gone.kind), (True, "invalid"))

    def test_a_valid_first_discrete_answer_survives_a_bad_reask(self):
        grid = Grid(Bounds(-0.5, 10.5, False, True, inbound_outcome_count=11))
        mostly_above = ([0.01] * 11, 0.0, 0.89)
        for second in (([0.5, 0.5], 0.0, 0.0), ([0.3] * 11, 0.0, 0.0)):
            with self.subTest(second=len(second[0])):
                member = numeric.settle_discrete_member(mostly_above, second, grid)
                self.assertEqual((member.dropped, member.asked_again, member.kind), (False, True, "range"))
                self.assertEqual(member.cdf, cdf_from_pmf(mostly_above[0], grid, above=0.89))


class StatedTailTests(unittest.TestCase):
    """Findings 5 and 8: a stated tail is one more point, checked against the percentiles."""

    def test_a_stated_tail_of_5_percent_that_contradicts_the_5th_percentile_is_reasked(self):
        for level in (1, 5, 10, 20):
            with self.subTest(side="below", level=level):
                with self.assertRaisesRegex(
                    DistributionError, f"The stated probability below 0 contradicts the stated {level}th percentile"
                ):
                    with_tails(FINE, OPEN.bounds, below=level / 100)
                points, problem = numeric.answer_problem(FINE, OPEN, below=level / 100)
                self.assertIsNone(points)
                self.assertEqual(problem[0], "invalid")
                # Invalid is re-asked, and a second invalid answer drops the member.
                self.assertEqual(settle_kinds(problem[0], None, True), "second")
                self.assertEqual(settle_kinds(problem[0], "invalid", True), "drop")
        for level in (80, 90, 95, 99):
            with self.subTest(side="above", level=level):
                with self.assertRaisesRegex(
                    DistributionError, f"The stated probability above 100 contradicts the stated {level}th percentile"
                ):
                    with_tails(FINE, OPEN.bounds, above=(100 - level) / 100)
                self.assertEqual(numeric.answer_problem(FINE, OPEN, above=(100 - level) / 100)[1][0], "invalid")

    def test_a_stated_tail_that_agrees_with_its_percentile_stands(self):
        # The 5th percentile 0.5 lies within a hundredth of the scale of the
        # bound 0, and the 95th, 99.4, within a hundredth of 100.
        agree = {1: -3, 5: 0.5, 10: 25, 20: 32, 35: 40, 50: 47, 65: 54, 80: 62, 90: 70, 95: 99.4, 99: 104}
        points = with_tails(agree, OPEN.bounds, below=0.05, above=0.05)
        self.assertEqual((points[5.0], points[95.0]), (0.0, 100.0))
        self.assertEqual(len(points), 11)
        found, problem = numeric.answer_problem(agree, OPEN, below=0.05, above=0.05)
        self.assertIsNone(problem)
        self.assertEqual(found, points)
        cdf = cdf_from_percentiles(points, OPEN)
        self.assertAlmostEqual(cdf[0], 0.05, places=9)
        self.assertAlmostEqual(1 - cdf[-1], 0.05, places=9)

    def test_a_tail_of_zero_or_at_a_closed_bound_adds_nothing(self):
        as_floats = {float(p): float(v) for p, v in FINE.items()}
        self.assertEqual(with_tails(FINE, OPEN.bounds, below=0.0, above=0.0), as_floats)
        # At a closed bound a tail is ignored, even one that would contradict a percentile.
        self.assertEqual(with_tails(FINE, CLOSED.bounds, below=0.05, above=0.05), as_floats)
        self.assertEqual(with_tails(FINE, CLOSED_BELOW.bounds, below=0.05), as_floats)

    def test_a_tail_of_one_or_more_is_refused_not_ignored(self):
        for below, above in ((1.0, None), (None, 1.0), (1.5, None), (None, 2.0), (-0.01, None), (None, math.nan)):
            with self.subTest(below=below, above=above):
                with self.assertRaisesRegex(DistributionError, "under 100%"):
                    with_tails(FINE, OPEN.bounds, below=below, above=above)
                self.assertEqual(numeric.answer_problem(FINE, OPEN, below=below, above=above)[1][0], "invalid")


class LargeDiscreteGridTests(unittest.TestCase):
    """Finding 6: stated tails keep their size on a discrete grid read through percentiles."""

    def test_stated_tails_keep_their_size_on_a_51_outcome_grid(self):
        grid = Grid(Bounds(-0.5, 50.5, True, True, inbound_outcome_count=51))
        stated = {1: -6, 5: -2, 10: 1, 20: 5, 35: 12, 50: 20, 65: 28, 80: 36, 90: 44, 95: 49, 99: 56}
        points = with_tails(stated, grid.bounds, below=0.08, above=0.03)
        cdf = cdf_from_percentiles(points, grid)
        self.assertAlmostEqual(cdf[0], 0.08, delta=1e-9)
        self.assertAlmostEqual(1 - cdf[-1], 0.03, delta=1e-9)
        for floor in FLOORS:
            with self.subTest(floor=floor):
                sent = to_submission_p2(cdf, grid, even_floor=floor)
                self.assertAlmostEqual(sent[0], 0.08, delta=1e-9)
                self.assertAlmostEqual(1 - sent[-1], 0.03, delta=1e-9)
                check_site_limits(sent, grid.bounds)

    def test_a_value_held_at_a_closed_upper_bound_stays_in_order(self):
        # 10.55 and 10.6 lie within a hundredth of the scale above the closed
        # upper bound 10.5, so they are held at it; their knots stay at the
        # bound, before the closing point, not half a cell beyond it.
        grid = Grid(Bounds(-0.5, 10.5, True, False, inbound_outcome_count=11))
        stated = {1: 2, 5: 3, 10: 4, 20: 5, 35: 6, 50: 7, 65: 8, 80: 9, 90: 10, 95: 10.55, 99: 10.6}
        cdf = cdf_from_percentiles(stated, grid)
        self.assertEqual(cdf, sorted(cdf))
        self.assertEqual(cdf[-1], 1.0)
        self.assertGreaterEqual(cdf[-1] - cdf[-2], 0.10)
        self.assertIsNone(member_problem(stated, grid))
        for floor in FLOORS:
            with self.subTest(floor=floor):
                check_site_limits(to_submission_p2(cdf, grid, even_floor=floor), grid.bounds)


class UnitsTests(unittest.TestCase):
    """Finding 7: the units check's holes."""

    def test_a_factor_of_100_inside_the_range_is_caught_on_both_sides(self):
        ranges = (Bounds(0, 50_000, True, True), Bounds(1, 100_000, True, True, zero_point=0.0))
        for bounds in ranges:
            for median in (3.1, 2.9, 31_000.0, 29_000.0):
                with self.subTest(log=bounds.zero_point is not None, median=median):
                    found = units_slip(median, bounds, latest=300.0)
                    self.assertIsNotNone(found)
                    self.assertIn("times the latest value", found)
            self.assertIsNone(units_slip(310.0, bounds, latest=300.0))

    def test_a_real_move_under_fifty_times_the_latest_value_passes(self):
        bounds = Bounds(0, 10_000, True, True)
        for ratio in (2.0, 40.0, 49.9):
            with self.subTest(ratio=ratio):
                self.assertIsNone(units_slip(100.0 * ratio, bounds, latest=100.0))
                self.assertIsNone(units_slip(100.0 / ratio, bounds, latest=100.0))
        self.assertIn("50 times the latest value", units_slip(5000.0, bounds, latest=100.0))
        self.assertIn("times the latest value", units_slip(2.0, bounds, latest=100.0))
        # The bound rules keep their factor of 1,000 and ten widths.
        self.assertEqual((numeric.UNITS_FACTOR, numeric.UNITS_WIDTHS, numeric.UNITS_LATEST_FACTOR), (1000.0, 10.0, 50.0))

    def test_fractions_on_a_percent_question_are_a_units_slip(self):
        fractions = {1: 0.02, 5: 0.05, 10: 0.08, 20: 0.12, 35: 0.18, 50: 0.25, 65: 0.31, 80: 0.4, 90: 0.5, 95: 0.6,
                     99: 0.75}
        values = list(fractions.values())
        percent_range = Bounds(0, 100, False, False)
        found = units_slip(0.25, percent_range, percent=True, values=values)
        self.assertEqual(
            found, "every value is between 0 and 1, but the question's unit is percent and its range runs to 100"
        )
        self.assertEqual(member_problem(fractions, Grid(percent_range), percent=True)[0], "units")
        self.assertIsNone(member_problem(fractions, Grid(percent_range)))
        # Not in percent, or a range that runs only to 4: not flagged.
        self.assertIsNone(units_slip(0.25, percent_range, percent=False, values=values))
        self.assertIsNone(units_slip(0.25, Bounds(0, 4, False, False), percent=True, values=values))
        # Real percents are not flagged.
        self.assertIsNone(member_problem(FINE, Grid(percent_range), percent=True))
        member = settle_member(fractions, FINE, Grid(percent_range), percent=True)
        self.assertEqual((member.dropped, member.asked_again, member.kind), (False, True, "units"))


class BoundsTests(unittest.TestCase):
    """Finding 10: a Bounds is checked when it is made."""

    def test_a_bounds_that_cannot_be_a_range_is_refused_when_made(self):
        bad = (
            dict(lower=5, upper=5),
            dict(lower=6, upper=5),
            dict(lower=1, upper=10, zero_point=1),
            dict(lower=1, upper=10, zero_point=2),
            dict(lower=0, upper=10, inbound_outcome_count=0),
            dict(lower=0, upper=10, inbound_outcome_count=-3),
            dict(lower=0, upper=10, inbound_outcome_count=True),
            dict(lower=0, upper=10, inbound_outcome_count=2.5),
            dict(lower=math.nan, upper=10),
            dict(lower=0, upper=math.inf),
            dict(lower=-math.inf, upper=10),
            dict(lower=1, upper=10, zero_point=math.nan),
            dict(lower=True, upper=10),
        )
        for fields in bad:
            with self.subTest(**{k: repr(v) for k, v in fields.items()}):
                with self.assertRaises(DistributionError):
                    Bounds(open_lower=True, open_upper=True, **fields)
        # Good ones are still made.
        Bounds(0, 10, True, True)
        Bounds(1, 10, True, False, zero_point=0.0)
        Bounds(-0.5, 10.5, False, True, inbound_outcome_count=11)


class EvenShareTests(unittest.TestCase):
    """Finding 12: the even share is a share of all the probability, with 1% of the site's least to spare."""

    def test_the_even_share_is_a_share_of_all_the_probability(self):
        bounds = Bounds(0, 100, True, True)
        # 30% below, 30% above, and nothing at all between 40 and 60.
        heights = [0.3 + 0.2 * min(i, 80) / 80 + 0.2 * max(0, i - 120) / 80 for i in range(201)]
        for floor, share in ((0.01, 0.0101), (0.02, 0.02), (0.05, 0.05)):
            with self.subTest(floor=floor):
                self.assertAlmostEqual(numeric.even_share(floor), share, places=12)
                out = floor_cdf(heights, bounds, even_floor=floor)
                self.assertAlmostEqual(out[0], 0.3, delta=1e-10)
                self.assertAlmostEqual(1 - out[-1], 0.3, delta=1e-10)
                steps = steps_of(out)
                # Each step holds at least share / 200 of all the probability; the flat
                # stretch holds exactly that, and together the even parts make the share.
                self.assertGreaterEqual(min(steps), share / 200 - 1e-10)
                for step in steps[85:115]:
                    self.assertAlmostEqual(step, share / 200, delta=2e-10)
        self.assertEqual(numeric.EVEN_SPARE, 1.01)
        with self.assertRaises(DistributionError):
            floor_cdf(heights, bounds, even_floor=1.0)
        with self.assertRaises(DistributionError):
            floor_cdf(heights, bounds, tail_floor=-0.01)

    def test_a_grid_of_170_outcomes_clears_the_sites_least_step_with_1_percent_to_spare(self):
        grid = Grid(Bounds(-0.5, 169.5, False, True, inbound_outcome_count=170))
        flat_then_rising = [0.0] * 61 + [0.97 * i / 110 for i in range(1, 111)]
        xs, ys = [0.0, 0.3, 0.5, 0.7, 1.0], [0.0, 0.0, 0.4, 0.9, 0.98]
        slopes = pchip_slopes(xs, ys)
        smooth = [pchip(xs, ys, slopes, i / 170) for i in range(171)]
        site_least = 0.01 / 170
        for name, cdf in (("flat then rising", flat_then_rising), ("pchip", smooth)):
            self.assertEqual(len(cdf), grid.points)
            for floor in FLOORS:
                with self.subTest(case=name, floor=floor):
                    sent = to_submission_p2(cdf, grid, even_floor=floor)
                    steps = steps_of(sent)
                    self.assertGreaterEqual(min(steps), 1.01 * site_least - 1e-10)
                    self.assertTrue(all(round(step, 10) >= round(site_least, 10) for step in steps))
                    self.assertGreaterEqual(min(steps), numeric.even_share(floor) / 170 - 1e-10)
                    check_site_limits(sent, grid.bounds)


if __name__ == "__main__":
    unittest.main()
