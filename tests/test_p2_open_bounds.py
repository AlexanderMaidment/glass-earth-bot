"""
Percentiles tied at a bound of the range (numeric.cdf_from_percentiles). An outcome exactly on a bound scores in the
bin next to it, inside the range (numeric.outcome_cell), and only what lies beyond the bound scores outside. So the
weight tied at an open bound belongs in the first or the last bin, and the share beyond the bound is the stated one.

Every number here is SYNTHETIC: made-up answers on made-up ranges, no question or forecast of ours, no network.
"""

import unittest

import support  # noqa: F401  (blocks the network)
import p2_numeric
from numeric import PERCENTILES, Bounds, Grid, cdf_from_percentiles, mass_at, range_check, to_submission_p2

OPEN = Grid(Bounds(0, 100, True, True))
OPEN_BELOW = Grid(Bounds(0, 100, True, False))
OPEN_ABOVE = Grid(Bounds(0, 100, False, True))
CLOSED = Grid(Bounds(0, 100, False, False))
LOG = Grid(Bounds(1, 1000, True, True, zero_point=0))
SIXTY = Grid(Bounds(-0.5, 59.5, True, True, inbound_outcome_count=60))
# The owner's case: 5% to 20% tied at 0, 3% below it.
CASE_1 = (-1, 0, 0, 0, 10, 20, 30, 40, 50, 60, 80)
MIRROR = (20, 40, 50, 60, 70, 80, 90, 100, 100, 100, 101)


def answer(values, below=None, above=None, names=(0, 100)):
    lines = ["SYNTHETIC reasoning.", "Unit: points"]
    lines += [f"Percentile {p}: {v}" for p, v in zip(PERCENTILES, values, strict=True)]
    lines += [] if below is None else [f"Probability below {names[0]}: {below}%"]
    lines += [] if above is None else [f"Probability above {names[1]}: {above}%"]
    return "\n".join(lines)


def cdf(values, grid, below=None, above=None, names=(0, 100)):
    """The CDF before the floors, from the answer's text as P2 reads it."""
    _, points, problem = p2_numeric.read_answer(answer(values, below, above, names), grid, percent=False)
    assert points is not None, problem
    return cdf_from_percentiles(points, grid)


class TiedAtABoundTests(unittest.TestCase):
    def shares(self, heights, grid):
        """What scores below the range, in the first bin, in the last bin and above the range."""
        b = grid.bounds
        return tuple(
            round(mass_at(heights, outcome, grid), 6)
            for outcome in ("below_lower_bound", b.lower, b.upper, "above_upper_bound")
        )

    def test_the_owners_case_puts_the_stated_share_below_and_the_tied_weight_in_the_first_bin(self):
        for grid, above in ((OPEN_BELOW, None), (OPEN, 0.5)):
            with self.subTest(open_above=grid.bounds.open_upper):
                heights = cdf(CASE_1, grid, below=3, above=above)
                below, first, _, _ = self.shares(heights, grid)
                # 3% to 20% at 0, and a twentieth of the 15% between 0 and 10: 17% + 0.75% (c).
                self.assertEqual((below, first), (0.03, 0.1775))
                sent = to_submission_p2(heights, grid)
                self.assertAlmostEqual(sent[0], 0.03, places=9)
                self.assertGreater(sent[1] - sent[0], 0.16)

    def test_the_upper_bound_is_the_mirror(self):
        for grid, below in ((OPEN_ABOVE, None), (OPEN, 0.5)):
            with self.subTest(open_below=grid.bounds.open_lower):
                heights = cdf(MIRROR, grid, below=below, above=3)
                _, _, last, above = self.shares(heights, grid)
                self.assertEqual((last, above), (0.1775, 0.03))
                self.assertAlmostEqual(to_submission_p2(heights, grid)[-1], 0.97, places=9)

    def test_ties_at_both_ends_at_once(self):
        both = (-1, 0, 0, 0, 10, 50, 90, 100, 100, 100, 101)
        self.assertEqual(self.shares(cdf(both, OPEN, below=3, above=4), OPEN), (0.03, 0.1775, 0.1675, 0.04))

    def test_ties_with_no_tail_line_keep_the_lowest_and_highest_percentile_at_the_bound(self):
        both = (-1, 0, 0, 0, 10, 50, 90, 100, 100, 100, 101)
        self.assertEqual(self.shares(cdf(both, OPEN), OPEN), (0.05, 0.1575, 0.1575, 0.05))
        # The outermost percentiles themselves at the bounds: 1% lies at 0 or below it, and 1% at 100 or above.
        flat = (0, 0, 0, 0, 10, 50, 90, 100, 100, 100, 100)
        self.assertEqual(self.shares(cdf(flat, OPEN), OPEN), (0.01, 0.1975, 0.1975, 0.01))

    def test_a_stated_tail_that_contradicts_the_ties_is_not_forced_in(self):
        # The 1st percentile at 0 says at most 1% lies below it, whatever the tail line says; and the same above.
        flat = (0, 0, 0, 0, 10, 50, 90, 100, 100, 100, 100)
        self.assertEqual(self.shares(cdf(flat, OPEN, below=3, above=4), OPEN), (0.01, 0.1975, 0.1975, 0.01))

    def test_closed_ends_keep_their_ties_inside(self):
        both = (0, 0, 0, 0, 10, 50, 90, 100, 100, 100, 100)
        self.assertEqual(self.shares(cdf(both, CLOSED), CLOSED), (0.0, 0.2075, 0.2075, 0.0))
        one_open = (-1, 0, 0, 0, 10, 50, 90, 100, 100, 100, 100)
        self.assertEqual(self.shares(cdf(one_open, OPEN_BELOW, below=3), OPEN_BELOW), (0.03, 0.1775, 0.2075, 0.0))

    def test_a_log_scale(self):
        tied = (0.5, 1, 1, 1, 10, 50, 100, 500, 1000, 1000, 2000)
        names = (1, 1000)
        below, first, last, above = self.shares(cdf(tied, LOG, below=3, above=4, names=names), LOG)
        self.assertEqual((below, above), (0.03, 0.04))
        self.assertGreater(first, 0.17)
        self.assertGreater(last, 0.06)
        # The 1st percentile at the zero point itself lies below the range too.
        at_zero = (0,) + tied[1:]
        below, first, _, _ = self.shares(cdf(at_zero, LOG, below=3, above=4, names=names), LOG)
        self.assertEqual(below, 0.03)
        self.assertGreater(first, 0.17)

    def test_a_discrete_question_answered_in_percentiles(self):
        # Outcomes 0 to 59: ties at the first and the last outcome, and the stated shares beyond them.
        tied = (-1, 0, 0, 0, 10, 20, 30, 59, 59, 59, 60)
        heights = cdf(tied, SIXTY, below=3, above=4, names=(0, 59))
        below, first, last, above = self.shares(heights, SIXTY)
        self.assertEqual((below, above), (0.03, 0.04))
        self.assertGreater(first, 0.15)
        self.assertGreater(last, 0.15)
        # The same written at the edge of the range itself.
        edge = (-1, -0.5, -0.5, -0.5, 10, 20, 30, 40, 50, 55, 58)
        below, first, _, _ = self.shares(cdf(edge, SIXTY, below=3, above=0.5, names=(0, 59)), SIXTY)
        self.assertEqual(below, 0.03)
        self.assertGreater(first, 0.17)

    def test_ties_inside_the_range_stay_where_they_are(self):
        inside = (5, 10, 20, 40, 40, 40, 40, 60, 70, 80, 90)
        heights = cdf(inside, OPEN, below=0.5, above=0.5)
        self.assertGreater(mass_at(heights, 40, OPEN), 0.45)
        self.assertEqual((round(heights[0], 6), round(heights[-1], 6)), (0.005, 0.995))

    def test_weight_tied_at_an_open_bound_is_not_read_as_beyond_the_range(self):
        heights = cdf((-1, 0, 0, 0, 0, 0, 5, 10, 20, 30, 50), OPEN, below=3, above=0.5)
        self.assertIsNone(range_check(heights))
        self.assertGreater(mass_at(heights, 0, OPEN), 0.47)


if __name__ == "__main__":
    unittest.main()
