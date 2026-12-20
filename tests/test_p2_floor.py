"""
N1: P2's even floor as a setting, GLASS_EARTH_P2_EVEN_FLOOR, of 1, 2 or 5 percent (5 by default), read only while
GLASS_EARTH_P2_NUMERIC is on or in shadow. At each floor, every CDF P2 would send builds P2's guarded class (its own
final check, guardrails.check_p2_cdf, and the library's validators), passes numeric.check_site_limits and the site's
limits written out a second way (tests/p2_mix.py, site_problems), and at 5% passes the live guardrail's check_cdf too.
SYNTHETIC numbers from a fixed seed; fake models, a fake Metaculus and a virtual clock.
"""

import contextlib
import faulthandler
import io
import random
import unittest
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

from forecasting_tools import DiscreteQuestion, NumericQuestion

import guardrails
import numeric
import p2_numeric
from p2_mix import site_problems
from test_p2_wiring import FINE, P2Case, Script, numeric_question

SEED = 20261210
ANSWERS = 200
FLOORS = (0.01, 0.02, 0.05)
# name: (lower, upper, open lower, open upper, zero point, outcomes or None for the 201-point grid)
GRIDS = {
    "open": (0.0, 100.0, True, True, None, None),
    "closed": (0.0, 100.0, False, False, None, None),
    "half": (0.0, 100.0, False, True, None, None),
    "log": (1.0, 1000.0, True, True, 0.0, None),
    "discrete 11": (-0.5, 10.5, False, False, None, 11),
    "discrete 41": (-0.5, 40.5, True, False, None, 41),
    "discrete 170": (-0.5, 169.5, False, True, None, 170),
}


def setUpModule():
    faulthandler.dump_traceback_later(120, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


class Reached(Exception):
    """The run got past its settings."""


def grid_and_question(name, question_id):
    low, high, open_lower, open_upper, zero_point, outcomes = GRIDS[name]
    bounds = numeric.Bounds(low, high, open_lower, open_upper, zero_point=zero_point, inbound_outcome_count=outcomes)
    question = numeric_question(
        question_id, low=low, high=high, open_lower=open_lower, open_upper=open_upper, zero_point=zero_point,
        cdf_size=(outcomes + 1) if outcomes else 201, kind=DiscreteQuestion if outcomes else NumericQuestion,
    )
    return numeric.Grid(bounds), question


def random_answer(rng, grid):
    """
    One SYNTHETIC member CDF: eleven random percentiles (a quarter with a tie) and a random stated tail beyond each
    open bound, built as P2 builds them; on a discrete grid of up to 40 outcomes, half are one probability an outcome.
    None when P2 would not use the answer (its percentiles fall once the tails are added, say).
    """
    b = grid.bounds
    if b.inbound_outcome_count is not None and b.inbound_outcome_count <= numeric.PMF_MAX_OUTCOMES and rng.random() < 0.5:
        weights = [rng.random() ** 3 for _ in range(grid.outcomes)]
        below = rng.uniform(0, 0.1) if b.open_lower else 0.0
        above = rng.uniform(0, 0.1) if b.open_upper else 0.0
        inside = 1 - below - above
        pmf = [w / sum(weights) * inside for w in weights]
        return numeric.cdf_from_pmf(pmf, grid, below=below, above=above)
    low = -0.15 if b.open_lower else 0.0
    high = 1.15 if b.open_upper else 1.0
    locations = sorted(rng.uniform(low, high) for _ in numeric.PERCENTILES)
    if rng.random() < 0.25:
        k = rng.randrange(len(locations) - 1)
        locations[k + 1] = locations[k]
    stated = {p: grid.value(loc) for p, loc in zip(numeric.PERCENTILES, locations)}
    # Each stated tail lies between the levels of the percentiles on either side of its bound, as a coherent answer's.
    levels = [0.0] + [p / 100 for p in numeric.PERCENTILES] + [1.0]
    at_lower = sum(1 for loc in locations if loc < 0)
    at_upper = sum(1 for loc in locations if loc <= 1)
    below = round(rng.uniform(0.1, 0.9) * (levels[at_lower + 1] - levels[at_lower]) + levels[at_lower], 4)
    above = round(1 - (rng.uniform(0.1, 0.9) * (levels[at_upper + 1] - levels[at_upper]) + levels[at_upper]), 4)
    below = below if b.open_lower else None
    above = above if b.open_upper else None
    try:
        return numeric.cdf_from_percentiles(numeric.with_tails(stated, b, below=below, above=above), grid)
    except numeric.DistributionError:
        return None


class FloorMathTests(unittest.TestCase):
    def test_to_submission_p2_at_each_floor_passes_the_final_check_and_the_sites_limits(self):
        rng = random.Random(SEED)
        names = list(GRIDS)
        made = {name: grid_and_question(name, 93001 + i) for i, name in enumerate(names)}
        answers = []
        for k in range(ANSWERS):
            name = names[k % len(names)]
            answers.append((name, random_answer(rng, made[name][0])))
        usable = [(name, cdf) for name, cdf in answers if cdf is not None]
        # Every SYNTHETIC answer is one P2 would use (m: 200 of 200 with this seed).
        self.assertEqual(len(usable), ANSWERS)
        for floor in FLOORS:
            share = numeric.even_share(floor)
            sent = 0
            for case, (name, cdf) in enumerate(usable):
                grid, question = made[name]
                b = grid.bounds
                with self.subTest(floor=floor, grid=name, case=case):
                    out = numeric.to_submission_p2(cdf, grid, even_floor=floor)
                    sent += 1
                    built = p2_numeric.p2_distribution(out, question, even_floor=floor, member_heights=None)
                    self.assertEqual([p.percentile for p in built.declared_percentiles], out)
                    numeric.check_site_limits(out, b)
                    self.assertEqual(
                        site_problems(out, open_lower=b.open_lower, open_upper=b.open_upper, outcomes=grid.outcomes), []
                    )
                    steps = [y - x for x, y in zip(out, out[1:])]
                    self.assertGreaterEqual(min(steps), share / grid.outcomes - 1e-9)
                    if floor == 0.05:
                        guardrails.check_cdf(out, open_lower=b.open_lower, open_upper=b.open_upper)
            self.assertEqual(sent, len(usable))

    def test_the_even_floor_setting_reads_1_2_or_5_and_stops_on_anything_else(self):
        for raw, floor in ((None, 0.05), ("", 0.05), (" ", 0.05), ("1", 0.01), ("2", 0.02), ("5", 0.05),
                           ("1%", 0.01), (" 2 % ", 0.02), ("5%", 0.05)):
            with self.subTest(raw=raw):
                self.assertEqual(p2_numeric.p2_even_floor_from_env(raw), floor)
        for raw in ("3", "0.01", "1.0", "5 percent", "%", "junk", "10", "-1"):
            with self.subTest(raw=raw), self.assertRaises(p2_numeric.P2SettingError) as caught:
                p2_numeric.p2_even_floor_from_env(raw)
            self.assertEqual(
                str(caught.exception),
                f"GLASS_EARTH_P2_EVEN_FLOOR must be 1, 2 or 5 (percent), but it is {raw!r}. Leave it unset for 5.",
            )
        self.assertEqual(numeric.EVEN_FLOOR_DEFAULT, 0.05)
        # The share used: 1% runs as 1.01%, 2% as 2%, 5% as 5% (c).
        self.assertEqual([numeric.even_share(f) for f in FLOORS], [0.0101, 0.02, 0.05])


class FloorSettingTests(P2Case):
    def run_main(self):
        """main.run as a dry run, stopped once its settings are read (at check_environment, just after them)."""
        import main

        def stop_here(*args, **kwargs):
            raise Reached()

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(main, "check_environment", stop_here):
            main.run(["--dry-run"])

    def test_the_even_floor_is_not_read_while_the_switch_is_off(self):
        self.set_env(GLASS_EARTH_P2_NUMERIC="false", GLASS_EARTH_P2_EVEN_FLOOR="3")
        self.assertEqual(self.make_bot(publish=False)._p2_even_floor, numeric.EVEN_FLOOR_DEFAULT)
        with self.assertRaises(Reached):
            self.run_main()
        for mode in ("true", "shadow"):
            with self.subTest(mode=mode):
                self.set_env(GLASS_EARTH_P2_NUMERIC=mode)
                with self.assertRaises(SystemExit) as caught:
                    self.run_main()
                self.assertEqual(
                    str(caught.exception.code),
                    "Stopped before forecasting: GLASS_EARTH_P2_EVEN_FLOOR must be 1, 2 or 5 (percent), but it is "
                    "'3'. Leave it unset for 5.",
                )
                with self.assertRaises(p2_numeric.P2SettingError):
                    self.make_bot(publish=False)
        self.assertEqual(self.models.calls, [])
        self.assertEqual(self.metaculus.posts, [])
        self.set_env(GLASS_EARTH_P2_EVEN_FLOOR="2")
        with self.assertRaises(Reached):
            self.run_main()

    def test_the_bot_reads_the_three_floors(self):
        for mode in ("true", "shadow"):
            for raw, floor in (("1", 0.01), ("2%", 0.02), ("5", 0.05), ("", 0.05)):
                with self.subTest(mode=mode, raw=raw):
                    self.set_env(GLASS_EARTH_P2_NUMERIC=mode, GLASS_EARTH_P2_EVEN_FLOOR=raw)
                    self.assertEqual(self.make_bot(publish=False)._p2_even_floor, floor)

    def test_the_startup_line_states_the_floor(self):
        self.assertEqual(
            p2_numeric.p2_text("on", 0.02),
            "P2 numeric: on (GLASS_EARTH_P2_NUMERIC): numeric and discrete questions ask for eleven percentiles or "
            "one probability an outcome, with 2% spread evenly (GLASS_EARTH_P2_EVEN_FLOOR); any failure uses the "
            "six-percentile path.",
        )
        self.assertIn("with 5% spread evenly", p2_numeric.p2_text("on"))
        self.assertIn("with 1.01% spread evenly", p2_numeric.p2_text("on", 0.01))

    def test_one_percent_runs_as_one_point_zero_one(self):
        # A 1% floor runs as 1.01%, so every step clears the site's least step (0.01 / outcomes) whatever the
        # rounding, with 1% of it to spare (c).
        self.assertEqual(numeric.even_share(0.01), 0.0101)
        self.set_env(GLASS_EARTH_P2_EVEN_FLOOR="1")
        _, report, [forecast], [comment] = self.run_one("true", Script(first=FINE), numeric_question())
        self.assertEqual(report.prediction.even_floor, 0.0101)
        self.assertIn("with 1.01% of the probability spread evenly over the range", self.rule_line(comment))
        cdf = forecast["continuous_cdf"]
        least = round(0.01 / 200, 10)
        self.assertGreaterEqual(min(round(b - a, 10) for a, b in zip(cdf, cdf[1:])), round(1.01 * least, 10) - 1e-10)

    def test_the_comment_states_the_share_used(self):
        for raw, words, share in (("1", "with 1.01% of the probability", 0.0101), ("2", "with 2% of the probability", 0.02),
                                  ("5", "with 5% of the probability", 0.05), ("", "with 5% of the probability", 0.05)):
            with self.subTest(raw=raw):
                self.set_env(GLASS_EARTH_P2_EVEN_FLOOR=raw)
                _, report, [forecast], [comment] = self.run_one("true", Script(first=FINE), numeric_question())
                self.assertIn(words, self.rule_line(comment))
                self.assertEqual(report.prediction.even_floor, share)
                cdf = forecast["continuous_cdf"]
                steps = [y - x for x, y in zip(cdf, cdf[1:])]
                self.assertGreaterEqual(min(steps), share / 200 - 1e-9)
                self.assertEqual(site_problems(cdf, open_lower=True, open_upper=True, outcomes=200), [])
                self.assertEqual(self.sealed_records()[-1]["p2"]["even_floor"], share)


if __name__ == "__main__":
    unittest.main()
