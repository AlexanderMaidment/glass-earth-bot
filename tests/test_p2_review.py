"""
The P2 review's findings on reading and checking an answer, one class each (R2-1, R3-1 to R3-6, R4-1 to R4-10), and
R5-1 end to end, as the reviewers wrote them and fixed. Fake models (the wiring tests' Script, or a scripted ask), a
fake Metaculus and a virtual clock: nothing waits on the real clock, spends or leaves this computer. Every question,
unit and answer here is SYNTHETIC.
"""

import asyncio
import faulthandler
from datetime import datetime, timedelta
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

from forecasting_tools import NumericDistribution, Percentile

import guardrails
import numeric
import p2_numeric
from test_p2_discrete import ELEVEN, GRID_11, discrete, pmf_answer
from test_p2_wiring import EQUAL, FINE, MISSING, MOSTLY_ABOVE, P2Case, Script, numeric_question, p2_answer
from virtual_time import VirtualTimeLoop, run_virtual

HARD_LIMIT_SECONDS = 120
OPEN = numeric.Bounds(0.0, 100.0, True, True)
WORDS = "Percentile 50 has words after its number; give plain numbers in the question's unit"
# A first answer whose only problem is range (half of it above the open upper bound), which the floors accept.
WIDE = p2_answer([-4, 2, 8, 18, 30, 101, 110, 120, 130, 140, 150], above="60%")
# Today's six-percentile answers for the 0 to 10 discrete questions and the 0 to 0.5 question below.
LIVE11 = "SYNTHETIC live.\n" + "\n".join(f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (1, 2, 4, 6, 8, 9)))
LIVE_HALF = "SYNTHETIC live.\n" + "\n".join(
    f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (0.1, 0.15, 0.2, 0.25, 0.3, 0.35))
)


def setUpModule():
    faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS * 10, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def lines(values, *, unit="SYNTHETIC", after="", tails=()):
    """An eleven-percentile answer: its Unit line, each value with after written behind it, then any tail lines."""
    out = ["SYNTHETIC reasoning.", f"Unit: {unit}"]
    out += [f"Percentile {p}: {numeric.plain_number(v)}{after}" for p, v in zip(numeric.PERCENTILES, values)]
    return "\n".join(out + list(tails))


def member(bounds, texts, *, percent=False, unit="SYNTHETIC"):
    """ask_member with a scripted ask: texts[0], then texts[1] (or texts[0] again). Returns the result and the calls."""
    calls = []

    async def ask(prompt):
        calls.append(prompt)
        return texts[min(len(calls), len(texts)) - 1]

    result = run_virtual(
        asyncio.wait_for(
            p2_numeric.ask_member(
                ask, "SYNTHETIC prompt", numeric.Grid(bounds), member=1, even_floor=0.05, percent=percent,
                unit_text=unit, may_reask=lambda: True,
            ),
            60,
        ),
        VirtualTimeLoop(),
    )
    return result, calls


def problem(text, bounds, *, percent=False, unit=None):
    known = {} if unit is None else {"unit": unit}
    return p2_numeric.read_answer(text, numeric.Grid(bounds), percent=percent, **known)[2]


class Case(OfflineTestCase):
    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)


class R2_1_TheSiteCheckRoundsAsTheSiteDoes(Case):
    """A step a hair under the site's least (rounded to 10 places, as the site does) is refused, as check_p2_cdf does."""

    def test_a_step_a_hair_under_the_least_is_refused(self):
        short = 0.01 / 200 - 5e-10
        cdf = [round(i * short, 10) for i in range(200)] + [1.0]
        rest = 1.0 - cdf[193]
        for k in range(1, 7):
            cdf[193 + k] = round(cdf[193] + rest * k / 7, 10)
        self.assertTrue(any(round(b - a, 10) < 0.01 / 200 for a, b in zip(cdf, cdf[1:])))
        with self.assertRaises(ValueError):
            guardrails.check_p2_cdf(cdf, open_lower=False, open_upper=False, even_floor=0.0)
        with self.assertRaises(numeric.DistributionError):
            numeric.check_site_limits(cdf, numeric.Bounds(0.0, 100.0, False, False))

    def test_a_step_a_hair_over_the_most_is_refused(self):
        n = 200
        big = round(0.2 + 5e-10, 10)
        cdf = [0.0, big] + [big + (1 - big) * i / (n - 1) for i in range(1, n)]
        cdf[-1] = 1.0
        with self.assertRaises(numeric.DistributionError):
            numeric.check_site_limits(cdf, numeric.Bounds(0.0, 100.0, False, False))


class R3_1_ThePercentRuleRunsOnADiscretePercentQuestion(Case):
    """The percent rule reads the ends the prompt names: on outcomes 0 to 100 (half-step range -0.5 to 100.5) too."""

    DISCRETE = numeric.Bounds(-0.5, 100.5, False, False, inbound_outcome_count=101)
    FRACTIONS = [0.2, 0.25, 0.28, 0.31, 0.35, 0.4, 0.44, 0.5, 0.55, 0.58, 0.65]

    def test_fractions_for_percents_are_a_units_slip_on_both_twins(self):
        for bounds in (numeric.Bounds(0.0, 100.0, False, False), self.DISCRETE):
            with self.subTest(bounds=bounds):
                self.assertEqual(problem(lines(self.FRACTIONS, unit="%"), bounds, percent=True)[0], "units")

    def test_repeated_fractions_are_asked_about_once_and_not_posted(self):
        result, calls = member(self.DISCRETE, [lines(self.FRACTIONS, unit="%")], percent=True, unit="%")
        self.assertEqual(len(calls), 2)
        self.assertFalse(result.used)
        self.assertEqual(result.note["reason"], "units")


class R3_2_ARightAnswerUnderOnePercentIsNotASlip(Case):
    """Values under 1% stand where the range cannot hold them times 100; on 0 to 100 the rule still asks once."""

    PERCENT_0_TO_10 = numeric.Bounds(0.0, 10.0, False, True)
    RIGHT = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.32, 0.45, 0.6, 0.75, 1.0]

    def test_a_right_answer_under_one_percent_on_0_to_10_is_used_as_it_is(self):
        text = lines(self.RIGHT, unit="%", tails=["Probability above 10: 0.5%"])
        self.assertIsNone(problem(text, self.PERCENT_0_TO_10, percent=True))
        result, calls = member(self.PERCENT_0_TO_10, [text], percent=True, unit="%")
        self.assertTrue(result.used)
        self.assertEqual(len(calls), 1)
        self.assertLess(1.0 - result.submission[-1], 0.05)

    def test_on_0_to_100_values_under_1_are_still_asked_about(self):
        values = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.32, 0.45, 0.6, 0.75, 0.9]
        found = problem(lines(values, unit="%"), numeric.Bounds(0.0, 100.0, False, False), percent=True)
        self.assertEqual(found[0], "units")


class R3_2_OnZeroToHundredTheReaskAsksWhichReading(Case):
    """
    R3-2's sub-case (fix round 2). On a percent question whose range holds the values both as written and times 100 (0
    to 100), values all between 0 and 1 are a right answer under 1% or shares of 1 written for percents, and the two
    look the same. The re-ask names both readings and asks for a % sign after each value; only an answer with one after
    each value is used. So a model that follows the old message and multiplies, unmarked, is not posted.
    """

    PERCENT_0_TO_100 = numeric.Bounds(0.0, 100.0, False, False)
    UNDER_1 = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.32, 0.45, 0.6, 0.75, 0.9]
    # The most a posted CDF can hold at 1% on 0 to 100: two cells, each at most P2's largest step, 0.95 x 0.2 (c: 0.38).
    MOST_AT_ONE = 2 * numeric.OUR_MAX_STEP / (numeric.CONTINUOUS_POINTS - 1)

    def at_one(self, result):
        """The posted CDF at the value 1 (%): grid point 2 of 201 on 0 to 100."""
        grid = numeric.Grid(self.PERCENT_0_TO_100)
        return result.submission[round(grid.location(1.0) * (len(result.submission) - 1))]

    def run_member(self, texts, bounds=None):
        return member(bounds or self.PERCENT_0_TO_100, texts, percent=True, unit="%")

    def test_a_model_that_follows_the_reask_unmarked_is_not_posted_clean(self):
        # The reviewer's test (review question 3, R3-2), then what becomes of the member.
        followed = lines([100 * v for v in self.UNDER_1], unit="%")
        result, calls = self.run_member([lines(self.UNDER_1, unit="%"), followed])
        self.assertEqual(len(calls), 2)
        if result.used:
            self.assertGreater(self.at_one(result), 0.5, "posted shares of 1 for a forecaster who said under 0.9%")
        self.assertFalse(result.used)
        self.assertEqual(result.note["reason"], "units")

    def test_the_reask_names_both_readings_and_asks_for_a_percent_sign_after_each_value(self):
        _, calls = self.run_member([lines(self.UNDER_1, unit="%")])
        reask = calls[1][-1]["content"]
        self.assertIn("As percents, your median of 0.25 is 0.25%; as shares of 1, it is 25%.", reask)
        self.assertIn("with a % sign after each value", reask)
        self.assertNotIn("repeat it", reask)

    def test_a_repeated_unmarked_answer_falls_back(self):
        result, calls = self.run_member([lines(self.UNDER_1, unit="%")])
        self.assertEqual(len(calls), 2)
        self.assertFalse(result.used)
        self.assertEqual(result.note["reason"], "units")

    def test_a_right_answer_under_1_percent_marked_on_the_reask_is_used_as_it_is(self):
        marked = lines(self.UNDER_1, unit="%", after="%")
        result, calls = self.run_member([lines(self.UNDER_1, unit="%"), marked])
        self.assertEqual(len(calls), 2)
        self.assertTrue(result.used, result.note)
        self.assertAlmostEqual(self.MOST_AT_ONE, 0.38, places=9)
        self.assertGreaterEqual(self.at_one(result), self.MOST_AT_ONE - 1e-9)

    def test_shares_of_1_marked_as_percents_on_the_reask_are_used(self):
        for after in ("%", " %", " percent"):
            with self.subTest(after=after):
                fixed = lines([100 * v for v in self.UNDER_1], unit="%", after=after)
                result, _ = self.run_member([lines(self.UNDER_1, unit="%"), fixed])
                self.assertTrue(result.used, result.note)
                self.assertLess(self.at_one(result), 0.05)

    def test_a_sign_after_some_values_only_is_not_used(self):
        values = [numeric.plain_number(100 * v) for v in self.UNDER_1]
        mixed = lines([], unit="%") + "\n" + "\n".join(
            f"Percentile {p}: {v}{'' if p == 99 else '%'}" for p, v in zip(numeric.PERCENTILES, values)
        )
        result, _ = self.run_member([lines(self.UNDER_1, unit="%"), mixed])
        self.assertFalse(result.used)
        self.assertEqual(result.note["reason"], "units")

    def test_a_first_answer_with_a_percent_sign_after_each_value_is_taken_as_written(self):
        text = lines(self.UNDER_1, unit="%", after="%")
        self.assertIsNone(problem(text, self.PERCENT_0_TO_100, percent=True))
        result, calls = self.run_member([text])
        self.assertEqual(len(calls), 1)
        self.assertTrue(result.used, result.note)
        self.assertGreaterEqual(self.at_one(result), self.MOST_AT_ONE - 1e-9)

    def test_where_the_range_cannot_hold_the_values_as_written_the_plain_reask_stands(self):
        # Closed at 5%: values under 1 cannot be right as written, so they are a slip, and its fix is used unmarked.
        five_up = numeric.Bounds(5.0, 100.0, False, False)
        fractions = [0.06, 0.1, 0.14, 0.2, 0.26, 0.31, 0.36, 0.43, 0.5, 0.56, 0.65]
        fixed = lines([100 * v for v in fractions], unit="%")
        result, calls = self.run_member([lines(fractions, unit="%"), fixed], bounds=five_up)
        self.assertIn("Check the unit and the scale", calls[1][-1]["content"])
        self.assertTrue(result.used, result.note)

    def test_the_parser_says_whether_every_value_has_a_percent_sign(self):
        for after, marked in (("%", True), (" %", True), (" percent", True), (" per cent", True), ("", False)):
            with self.subTest(after=after):
                answer = numeric.parse_numeric_answer(lines(self.UNDER_1, unit="%", after=after), self.PERCENT_0_TO_100, "%")
                self.assertIsNone(answer.problem)
                self.assertEqual(answer.marked, marked)


class R3_3_ASlipOfAThousandOnALogScale(Case):
    """On a log scale a median ten times the upper bound or more is a units slip: asked once, then dropped."""

    LOG = numeric.Bounds(1.0, 1e6, False, True, zero_point=0.0)
    BELIEF = [100, 300, 1000, 3000, 12000, 50000, 120000, 300000, 600000, 800000, 950000]

    def test_the_right_answer_passes_and_the_slip_is_units(self):
        self.assertIsNone(problem(lines(self.BELIEF, tails=["Probability above 1000000: 0.5%"]), self.LOG))
        slip = lines([1000 * v for v in self.BELIEF])
        self.assertEqual(problem(slip, self.LOG)[0], "units")
        self.assertEqual(problem(slip, numeric.Bounds(0.0, 1e6, False, True))[0], "units")

    def test_a_repeated_slip_is_not_posted(self):
        result, calls = member(self.LOG, [lines([1000 * v for v in self.BELIEF])])
        self.assertEqual(len(calls), 2)
        self.assertFalse(result.used)


class R3_4_AValueAtTheZeroPointUnderAnOpenLowerBound(Case):
    """On a log count with an open lower bound, "Percentile 5: 0" is a chance of none: mass below the range."""

    LOG_COUNT = numeric.Bounds(1.0, 1000.0, True, True, zero_point=0.0)
    WITH_ZEROS = [0, 0, 1, 2, 4, 8, 15, 30, 60, 100, 300]

    def test_control_the_live_library_takes_a_value_at_the_zero_point(self):
        points = [Percentile(percentile=q, value=v) for q, v in ((0.1, 0.0), (0.2, 1.0), (0.4, 4.0), (0.6, 12.0),
                                                                 (0.8, 30.0), (0.9, 60.0))]
        live = NumericDistribution(declared_percentiles=points, open_upper_bound=True, open_lower_bound=True,
                                   upper_bound=1000.0, lower_bound=1.0, zero_point=0.0, cdf_size=201)
        self.assertGreater(live.get_cdf()[0].percentile, 0.1)

    def test_the_answer_is_used_and_keeps_its_mass_below_the_lower_bound(self):
        text = lines(self.WITH_ZEROS, tails=["Probability below 1: 7%", "Probability above 1000: 0.5%"])
        found = problem(text, self.LOG_COUNT)
        self.assertTrue(found is None or found[0] == "range", found)
        result, calls = member(self.LOG_COUNT, [text])
        self.assertTrue(result.used, result.note)
        self.assertAlmostEqual(result.submission[0], 0.07, places=9)

    def test_alone_below_the_first_value_it_still_holds_its_share(self):
        values = [0, 0, 2, 3, 4, 8, 15, 30, 60, 100, 300]
        cdf = numeric.cdf_from_percentiles(dict(zip(numeric.PERCENTILES, values)), numeric.Grid(self.LOG_COUNT))
        self.assertAlmostEqual(cdf[0], 0.05, places=9)

    def test_under_the_zero_point_or_at_it_under_a_closed_bound_is_refused(self):
        closed = numeric.Bounds(1.0, 1000.0, False, True, zero_point=0.0)
        with self.assertRaisesRegex(numeric.DistributionError, "below the closed lower bound 1"):
            numeric.cdf_from_percentiles(dict(zip(numeric.PERCENTILES, self.WITH_ZEROS)), numeric.Grid(closed))
        under = [-1] + self.WITH_ZEROS[1:]
        with self.assertRaisesRegex(numeric.DistributionError, "below the scale's zero point, 0"):
            numeric.cdf_from_percentiles(dict(zip(numeric.PERCENTILES, under)), numeric.Grid(self.LOG_COUNT))


class R3_5_TheQuestionsOwnUnitAfterANumber(Case):
    """A word after a number that is the answer's own unit (its Unit line) or the question's is no word of scale."""

    RAIN = numeric.Bounds(0.0, 500.0, False, True)
    BELIEF = [40, 80, 110, 150, 200, 240, 280, 330, 380, 420, 480]

    def text(self, unit):
        return lines(self.BELIEF, unit=unit, after=f" {unit}", tails=["Probability above 500: 0.5%"])

    def test_the_own_unit_is_read_whatever_it_is(self):
        for unit in ("km", "kg", "USD", "cm", "mm", "m", "t", "km2", "per 100,000 people"):
            with self.subTest(unit=unit):
                self.assertIsNone(problem(self.text(unit), self.RAIN))
                self.assertIsNone(problem(self.text(unit), self.RAIN, unit=unit))

    def test_the_questions_unit_is_read_without_a_unit_line_and_a_scale_is_not(self):
        text = "\n".join(line for line in self.text("mm").splitlines() if not line.startswith("Unit:"))
        self.assertIsNone(problem(text, self.RAIN, unit="mm"))
        self.assertEqual(problem(text, self.RAIN, unit="tonnes"), ("invalid", "Percentile 1 has words after its number; "
                                                                   "give plain numbers in the question's unit"))

    def test_a_right_answer_in_mm_is_used_at_once(self):
        result, calls = member(self.RAIN, [self.text("mm")], unit="mm")
        self.assertTrue(result.used, result.note)
        self.assertEqual(len(calls), 1)


class R3_6_DiscreteLabelsWithAPercentSignOrAUnitWord(Case):
    """ "3%: 10%" and "3 storms: 10%" are outcome lines; with none read, the problem says so."""

    BOUNDS = numeric.Bounds(-0.5, 30.5, False, False, inbound_outcome_count=31)
    PMF = [3] * 30 + [10]

    def text(self, label):
        return "\n".join(["SYNTHETIC reasoning."] + [f"{label(i)}: {p}%" for i, p in zip(range(31), self.PMF)])

    def test_labels_with_a_percent_sign_or_a_unit_word_are_read(self):
        for label in (str, lambda i: f"{i}%", lambda i: f"{i} storms", lambda i: f"{i} SYNTHETIC-storms"):
            with self.subTest(label=label(3)):
                self.assertIsNone(numeric.parse_discrete_answer(self.text(label), numeric.Grid(self.BOUNDS)).problem)

    def test_a_line_of_reasoning_with_figures_after_the_number_is_not_an_outcome(self):
        text = "10 of the last 20 years: 50%\n" + self.text(str)
        answer = numeric.parse_discrete_answer(text, numeric.Grid(self.BOUNDS))
        self.assertIsNone(answer.problem)
        self.assertAlmostEqual(answer.pmf[10], 0.03, places=9)

    def test_with_no_outcome_line_read_the_problem_says_so(self):
        answer = numeric.parse_discrete_answer("SYNTHETIC reasoning.\nthree: 10%", numeric.Grid(self.BOUNDS))
        self.assertEqual(answer.problem[0], "invalid")
        self.assertIn("no line for an outcome could be read", answer.problem[1])
        self.assertIn("such as 0: 3%", answer.problem[1])

    def test_a_percent_question_answered_with_percent_labels_is_used(self):
        result, calls = member(self.BOUNDS, [self.text(lambda i: f"{i}%")], percent=True, unit="%")
        self.assertTrue(result.used, result.note)
        self.assertEqual(len(calls), 1)


class R4_1_AWorseReaskKeepsAUsableFirstAnswer(P2Case):
    """When the floors refuse the re-ask's answer, a first answer whose only problem was range is used."""

    def test_the_first_answer_stands_when_the_floors_refuse_the_second(self):
        self.run_one("true", script := Script(first=WIDE, again=MOSTLY_ABOVE))
        self.assertEqual([k for k, _ in script.calls][:2], ["first", "again"])
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], note["reason"], note["first_problem"]), ("used", None, "range"))
        self.assertEqual(note["stated"][-1], [99, 150.0])

    def test_the_same_on_a_discrete_question(self):
        first = pmf_answer([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 2], above="80%")
        worse = pmf_answer([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1], above="97%")
        self.run_one("true", Script(first=first, again=worse, live=LIVE11), discrete(11, open_upper=True))
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], note["reason"]), ("used", None))


class R4_2_PluralAndOtherScaleWords(P2Case):
    """Plural and other words of scale after a number are refused, and a count in millions is not posted in ones."""

    def test_plural_and_other_scale_words_after_a_number_are_refused(self):
        for value in ("45 millions", "45 billions", "45 thousands", "45 trillions", "45 mln", "45 bln", "45 mil",
                      "45 Mio", "45 Mrd", "45 hundred", "45 hundreds", "45 (in millions)", "45 million"):
            with self.subTest(value=value):
                answer = numeric.parse_numeric_answer(FINE.replace("Percentile 50: 45", f"Percentile 50: {value}"), OPEN)
                self.assertEqual(answer.problem, ("invalid", WORDS))

    def test_a_count_in_millions_is_asked_about(self):
        visitors = numeric_question(93001, low=0.0, high=10_000_000.0, open_lower=False, open_upper=False,
                                    unit="visitors")
        millions = [1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 3.4, 3.9, 4.4, 4.8, 5.6]
        text = lines(millions, unit="visitors", after=" millions")
        self.run_one("true", Script(first=text, again=FINE), visitors)
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual(note["first_problem"], "invalid")


class R4_3_AUnitLineWithAScaleTheQuestionLacks(P2Case):
    """ "Unit: million visitors" on a question in visitors is a slip of units, asked about once."""

    MILLIONS = [1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 3.4, 3.9, 4.4, 4.8, 5.6]

    def test_it_is_a_units_problem_and_the_answer_is_not_used(self):
        visitors = numeric_question(93001, low=0.0, high=10_000_000.0, open_lower=False, open_upper=False,
                                    unit="visitors")
        self.run_one("true", script := Script(first=lines(self.MILLIONS, unit="million visitors"), again=FINE),
                     visitors)
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual(note["first_problem"], "units")
        self.assertEqual([k for k, _ in script.calls][:2], ["first", "again"])

    def test_a_scale_the_questions_unit_holds_too_is_fine(self):
        bounds = numeric.Bounds(0.0, 10.0, False, True)
        text = lines(self.MILLIONS, unit="million USD", tails=["Probability above 10: 0.5%"])
        self.assertIsNone(problem(text, bounds, unit="million USD"))
        self.assertIsNone(problem(text.replace("Unit: million USD", "Unit: millions of USD"), bounds,
                                  unit="millions of USD"))
        self.assertIsNone(problem(text.replace("Unit: million USD", "Unit: bn USD"), bounds, unit="billion USD"))
        found = problem(text, bounds, unit="USD")
        self.assertEqual(found, ("units", "the Unit line names a scale (million) that the question's unit does not have"))
        self.assertEqual(problem(text, bounds, unit="")[0], "units")
        # The question's unit not known: no check (read_answer's default).
        self.assertIsNone(problem(text, bounds))


class R4_4_AYearLineInTheReasoningOfADiscreteAnswer(P2Case):
    """A "<year>: <percent>" line more than a cell beyond the outcomes is not read; the complete answer stands."""

    YEARS = ELEVEN.replace("2026: a SYNTHETIC year line, not an answer.", "Base rate by year:\n- 2023: 30%\n- 2024: 35%")

    def test_the_answer_is_read_and_used(self):
        self.assertIsNone(numeric.parse_discrete_answer(self.YEARS, GRID_11).problem)
        self.run_one("true", script := Script(first=self.YEARS, live=LIVE11), discrete(11))
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], note["first_problem"]), ("used", None))
        self.assertEqual([k for k, _ in script.calls], ["first"])

    def test_a_label_inside_or_one_cell_beyond_that_is_no_outcome_is_still_refused(self):
        for extra in ("\n3.5: 1%", "\n11: 1%", "\n-1: 1%"):
            with self.subTest(extra=extra):
                self.assertEqual(numeric.parse_discrete_answer(ELEVEN + extra, GRID_11).problem[0], "invalid")


class R4_5_ARoundTailOnFortyOneToFiftyOutcomes(P2Case):
    """A stated tail at a percentile's level and that percentile at the end outcome agree on any discrete grid."""

    @staticmethod
    def text(n, p5):
        top = n - 1
        values = [-2, p5, 1, 3, 6, 9, 12, 16, 20, top, top + 2]
        body = [f"Percentile {p}: {v}" for p, v in zip(numeric.PERCENTILES, values)]
        return "\n".join(["SYNTHETIC."] + body + ["Probability below 0: 5%", f"Probability above {top}: 5%"])

    def test_41_to_51_outcomes_accept_it(self):
        for n in (41, 45, 50, 51):
            for p5 in (0, -1):
                with self.subTest(outcomes=n, p5=p5):
                    bounds = numeric.Bounds(-0.5, n - 0.5, True, True, inbound_outcome_count=n)
                    self.assertIsNone(problem(self.text(n, p5), bounds))

    def test_a_count_closed_below_and_open_above_on_41_outcomes(self):
        bounds = numeric.Bounds(-0.5, 40.5, False, True, inbound_outcome_count=41)
        values = [0, 1, 2, 4, 7, 10, 14, 19, 25, 40, 42]
        text = "\n".join(["SYNTHETIC."] + [f"Percentile {p}: {v}" for p, v in zip(numeric.PERCENTILES, values)]
                         + ["Probability above 40: 5%"])
        self.assertIsNone(problem(text, bounds))

    def test_a_percentile_two_cells_away_still_contradicts_the_tail(self):
        bounds = numeric.Bounds(-0.5, 44.5, True, True, inbound_outcome_count=45)
        self.assertEqual(problem(self.text(45, 1).replace("Percentile 10: 1", "Percentile 10: 2"), bounds)[0], "invalid")


class R4_6_AReadingErrorIsNotAFailedCall(P2Case):
    """An answer that cannot be read is invalid, asked about once, and never stands P2 down."""

    STRAY = "\nPercentile " + "1" * 5000 + ": 3"

    def test_a_stray_long_label_is_ignored(self):
        bot, _, _, _ = self.run_one("true", Script(first=FINE + self.STRAY))
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], note["reason"], bot._p2_stood_down), ("used", None, None))

    def test_a_huge_median_on_a_small_range_is_a_units_problem(self):
        question = numeric_question(93002, low=0.0, high=0.5)
        fixed = p2_answer([0.01, 0.03, 0.05, 0.08, 0.12, 0.18, 0.22, 0.28, 0.33, 0.38, 0.45], below=None, above=None)
        for huge in ("9e299", "1e308"):
            with self.subTest(huge=huge):
                bot, _, _, _ = self.run_one("true", Script(first=p2_answer([huge] * 11, below=None, above=None),
                                                           again=fixed, live=LIVE_HALF), question)
                [note] = self.sealed_records()[-1]["p2"]["members"]
                self.assertEqual((note["result"], note["first_problem"], bot._p2_stood_down), ("used", "units", None))

    def test_an_error_while_reading_is_an_invalid_answer(self):
        with mock.patch.object(p2_numeric, "read_answer", side_effect=OverflowError("SYNTHETIC reading error")):
            result, calls = member(OPEN, [FINE])
        self.assertFalse(result.used)
        self.assertEqual((len(calls), result.note["reason"], result.stand_down), (2, "invalid", None))
        self.assertIn("There is a problem with your answer: the answer could not be read.", calls[1][-1]["content"])

    def test_a_reading_error_on_the_reask_keeps_the_usable_first_answer(self):
        bot, _, _, _ = self.run_one("true", Script(first=WIDE, again=FINE + self.STRAY))
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], bot._p2_stood_down), ("used", None))


class R4_7_AFailedReaskThatStandsP2DownIsSaid(P2Case):
    """A re-ask call that fails after a usable first answer stands P2 down, and one alert says so."""

    def test_the_stand_down_raises_an_alert_though_the_member_is_used(self):
        bot = self.bot("true")
        self.run_one("true", Script(first=WIDE, again=RuntimeError("SYNTHETIC failure")), bot=bot)
        self.assertEqual(bot._p2_stood_down, "RuntimeError")
        self.assertEqual(self.sealed_records()[-1]["p2"]["members"][0]["result"], "used")
        self.assertEqual([a.detail for a in self.p2_alerts(bot)],
                         ["P2 stood down for the run after a failed call (RuntimeError)"])
        self.run_one("true", Script(first=FINE), numeric_question(91002), bot=bot)
        self.assertEqual(self.sealed_records()[-1]["p2"]["members"][0]["reason"], "stood_down")

    def test_in_shadow_it_is_a_note_only(self):
        # The shadow asks in its pass after the run's last live forecast (changed on purpose with its own allowance).
        bot, _, _, _, _ = self.run_shadow(Script(first=WIDE, again=RuntimeError("SYNTHETIC failure")))
        self.assertEqual(bot._p2_stood_down, "RuntimeError")
        self.assertEqual(self.shadow_records()[-1]["p2"]["members"][0]["result"], "used")
        self.assertEqual(self.p2_alerts(bot), [])


class R4_8_TheFirstAnswersReasoningIsPublished(P2Case):
    """When the re-ask's answer is used, the comment holds the first answer's reasoning, then the second reply."""

    HEAD = "SYNTHETIC FIRST REASONING: the five steps of the prompt."

    def test_both_replies_are_published_in_order(self):
        first = MISSING.replace("SYNTHETIC P2 reasoning.", self.HEAD)
        lines_only = "\n".join(line for line in FINE.splitlines() if line != "SYNTHETIC P2 reasoning.")
        _, _, _, [comment] = self.run_one("true", Script(first=first, again=lines_only))
        [note] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((note["result"], note["asked_again"]), ("used", True))
        text = comment["text"]
        self.assertIn(self.HEAD, text)
        self.assertLess(text.index(self.HEAD), text.rindex("Percentile 65: 58"))

    def test_a_first_answer_used_as_it_is_publishes_its_own_reasoning_once(self):
        _, _, _, [comment] = self.run_one("true", Script(first=FINE.replace("SYNTHETIC P2 reasoning.", self.HEAD)))
        self.assertEqual(comment["text"].count(self.HEAD), 1)


class R4_9_TypographicForms(Case):
    """A typographic minus reads as a minus; a vulgar fraction or a per mille sign is never dropped silently."""

    def test_a_typographic_minus_is_read(self):
        answer = numeric.parse_numeric_answer(FINE.replace("Percentile 1: -4", "Percentile 1: −4"), OPEN)
        self.assertIsNone(answer.problem)
        self.assertEqual(answer.stated[1], -4.0)

    def test_a_vulgar_fraction_or_a_per_mille_sign_is_refused(self):
        for value in ("45½", "45‰", "45 ‱"):
            with self.subTest(value=value):
                answer = numeric.parse_numeric_answer(FINE.replace("Percentile 50: 45", f"Percentile 50: {value}"), OPEN)
                self.assertEqual(answer.problem, ("invalid", WORDS))


class R4_10_OutcomeLabelsWithoutFloatNoise(Case):
    """The answer lines and the re-ask name outcome 0 as 0 on every discrete grid."""

    def test_outcome_0_is_written_0(self):
        b49 = numeric.Bounds(-0.5, 48.5, True, True, inbound_outcome_count=49)
        b29 = numeric.Bounds(-15.5, 13.5, False, False, inbound_outcome_count=29)
        self.assertIn("Probability below 0: XX%", numeric.answer_format(b49))
        self.assertIn("The question's range is 0 (open", numeric.reask_text(("invalid", "SYNTHETIC"), b49))
        self.assertIn("\n0: XX%\n", numeric.discrete_answer_format(numeric.Grid(b29)))
        for n in range(2, 120):
            with self.subTest(outcomes=n):
                values = numeric.Grid(numeric.Bounds(-0.5, n - 0.5, True, True, inbound_outcome_count=n)).outcome_values()
                self.assertEqual(numeric.plain_number(values[0]), "0")


def _f1_replay():
    """scripts/f1_replay.py as a module (as tests/test_f1_replay.py loads it)."""
    import importlib.util
    import sys

    from support import REPO

    if "f1_replay" not in sys.modules:
        spec = importlib.util.spec_from_file_location("f1_replay", REPO / "scripts" / "f1_replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["f1_replay"] = module
        spec.loader.exec_module(module)
    return sys.modules["f1_replay"]


def made_up_resolution(record, outcome):
    """
    A made-up resolution line for a record of the bot's own run, on its 0 to 100 range. The ledger stamps a record with
    the real clock, so the question closes a day after its record and resolves 12 hours later: a fixed date here would
    one day come before the record, and F1 would rightly leave the forecast out.
    """
    recorded = datetime.fromisoformat(record["recorded_at_utc"].replace("Z", "+00:00"))
    closed, resolved, fetched = (
        (recorded + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ") for hours in (24, 36, 60)
    )
    return {
        "question_id": record["question_id"], "post_id": record["post_id"], "type": record["type"],
        "status": "resolved", "resolution": outcome, "actual_resolve_time": resolved,
        "actual_close_time": closed, "scheduled_close_time": closed,
        "range_min": 0.0, "range_max": 100.0, "zero_point": None, "inbound_outcome_count": None,
        "open_lower_bound": True, "open_upper_bound": True, "group_post": None,
        "fetched_at_utc": fetched, "synthetic": "SYNTHETIC",
    }


class R5_1_APartlyUsedShadowNoteIsScoredByItsCdf(P2Case):
    """F1's R2 scores a shadow note's would-be CDF whenever it holds one, used or not."""

    def scored_row(self, script, ensemble):
        f1 = _f1_replay()
        # The note is in the shadow's own record (changed on purpose with its own allowance), a full record.
        self.run_shadow(script, ensemble=ensemble)
        record = self.shadow_records()[-1]
        resolution = f1.read_resolutions([(1, made_up_resolution(record, "50"))]).resolved[record["question_id"]]
        case = f1.make_case(resolution, record)
        return f1, record, case, f1._shadow_row("R2", [case], "numeric", f1.RULES["R2"], seed=f1.SEED, draws=40)

    def test_a_partly_used_note_is_scored_by_its_would_be_cdf(self):
        # Two members: member 1's P2 answer is used, member 2's falls back (eleven equal values twice).
        f1, record, case, row = self.scored_row(Script(first={1: FINE, 2: EQUAL}, again={2: EQUAL}), 2)
        note = record["p2"]
        self.assertEqual(([m["result"] for m in note["members"]], note["used"]), (["used", "fell_back"], False))
        self.assertNotEqual(note["cdf"], record["final_forecast"]["continuous_cdf"])
        [item] = row.comparisons[0].scored
        expected = f1.paired_gain(f1.mass_at(note["cdf"], case.bucket), case.p_posted)
        self.assertLess(expected, -0.01)
        self.assertAlmostEqual(item.gain, expected, places=9)
        self.assertEqual(row.verdict, "FAIL")

    def test_control_a_wholly_fallen_back_note_scores_0(self):
        f1, record, case, row = self.scored_row(Script(first=EQUAL, again=EQUAL), 1)
        self.assertEqual(record["p2"]["cdf"], record["final_forecast"]["continuous_cdf"])
        [item] = row.comparisons[0].scored
        self.assertEqual(item.gain, 0.0)
