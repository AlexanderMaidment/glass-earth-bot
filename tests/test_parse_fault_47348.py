"""
The parse fault of Metaculus question 47348 (post 47097), 14 December 2026:
no forecast in five runs, every try ending in a ValueError.

Measured, from the public logs of GitHub Actions runs 49403277053 and
49405230168: each of the 3 tries failed with a plain ValueError, and the
question made 11 model calls. That is the research, its summary, and for
each try 1 forecaster call and 2 parser calls. Two parser calls a try means
both readings of the answer came back well formed, and the ValueError was
raised after them. Three places raise one then:

- structure_output (forecasting-tools): the two readings are not equal;
- option_list_from_raw: no name read is one of the question's options;
- option_list_from_raw: the probabilities read sum too far from 1.

The logs show an exception's type, never its message, an answer or a
traceback (run_log.py), so which of the three it was is not known.
tests/fixtures/parse_fault_47348.json holds a made-up answer of each shape,
and the tests here check that each shape shows in a log as question 47348 did.

One kind of shape is a fault: two readings of one answer that are written
differently but give the same forecast, such as one in percentages and one in
fractions, or an option name written two ways. structure_output compares the
readings as written, so the try failed, though the bot reads both the same
(option_list_from_raw). The parser fix of 9 November 2026 named this as a
known limit. The bot now compares the readings by the forecast each gives
(option_parsing.agreed_reading), so such an answer gets its forecast. An
answer that names the options "Option_A", "Option_B" and on, as the prompt's
own last lines do, is read by place since 28 December 2026
(option_parsing.labels_as_options). The other shapes are answers the bot
cannot use, and they are refused as before.

Alex's answers of 20 December 2026 (rule), to the checker's questions, are
tested here too: two readings are one when the forecast sent is the same
after the rescale and the 1% floor; a list in percentages mostly on a name
that is no option, which was read as fractions and posted, is refused; and
binary, numeric and date parsing are not changed. Readings that differ,
where one names an option twice, are refused as well: that applies his
answer 2 to a case he was not asked about. So is one list that names an
option twice, first in percentages and last in fractions (the FUP review's
finding): it ends in a refusal, so his answer 2 keeps the code, and the tests
prove the refusal.
Everything here is SYNTHETIC; nothing reaches the network.
"""

import asyncio
import itertools
import json
import os
import subprocess
import sys
import tempfile
import traceback
import types
import unittest
from pathlib import Path
from unittest import mock

# First: no .env, no network, the fakes installed (tests/support.py).
from support import OfflineTestCase, load_fixture  # isort: skip

import forecasting_tools.util.misc as library_tries
from forecasting_tools import BinaryQuestion, ForecastReport, MultipleChoiceQuestion

from option_parsing import RawPredictedOptionList, agreed_reading, option_list_from_raw
from spend import SpendCapReached

import main  # noqa: E402  (after support, which clears the environment)

FAULT = load_fixture("parse_fault_47348.json")
OPTIONS = FAULT["options"]
SHAPES = FAULT["shapes"]
IN_PERCENTAGES, IN_FRACTIONS = SHAPES["one_answer_in_two_notations"]["parser_readings"]
AS_NAMED, NAMED_ANOTHER_WAY = SHAPES["one_answer_with_names_written_two_ways"]["parser_readings"]
# What those readings say, in the options' order.
SHARES = [0.46, 0.273, 0.145, 0.086, 0.036]
# SYNTHETIC base rates, stated before the final answer, in the options' order.
BASE_RATES = [0.3, 0.3, 0.2, 0.1, 0.1]
# The tries one forecast gets: its own model's, then the fallback forecaster's.
# On 14 December that was 3, and 11 model calls for a question whose every
# try failed after its two parser calls.
TRIES = main.MAIN_FORECAST_ATTEMPTS + 1
FORECASTER = main._model_label(main.DEFAULT_FORECASTER)
PARSER_PROMPT = "You are a data analyst helping to convert text into structured data"


def question():
    return MultipleChoiceQuestion(
        question_text="Which SYNTHETIC shade is chosen?",
        id_of_post=105,
        id_of_question=1005,
        page_url="https://www.metaculus.com/questions/105/",
        options=OPTIONS,
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=["bot-testing-area"],
    )


def read(reading):
    """A parser reading as the bot gets it: forecasting-tools validates the parser's JSON."""
    return RawPredictedOptionList.model_validate(reading)


def rows(pairs):
    return {"predicted_options": [{"option_name": name, "probability": value} for name, value in pairs]}


def values_of(raw_list):
    return [option.probability for option in raw_list.predicted_options]


def readings_in_turn(readings):
    """A SYNTHETIC parser: it gives these readings one after another, over and over."""
    served = itertools.count()

    def parse(prompt):
        return json.dumps(readings[next(served) % len(readings)])

    return parse


def root_causes(error):
    """The exceptions a failure started from: inside groups, and down each chain of causes."""
    while not isinstance(error, BaseExceptionGroup) and error.__cause__ is not None:
        error = error.__cause__
    if isinstance(error, BaseExceptionGroup):
        return [root for inner in error.exceptions for root in root_causes(inner)]
    return [error]


def raised_in(error):
    """Where an exception was raised: the last frame of its traceback."""
    return traceback.extract_tb(error.__traceback__)[-1]


class EachReadingOnItsOwn(unittest.TestCase):
    """How the bot reads one reading. None of this is changed by the fix."""

    def test_a_reading_is_kept_as_written(self):
        self.assertEqual(values_of(read(IN_PERCENTAGES)), [46, 27.3, 14.5, 8.6, 3.6])
        self.assertEqual(values_of(read(IN_FRACTIONS)), SHARES)

    def test_both_notations_give_the_same_forecast(self):
        first, second = (option_list_from_raw(OPTIONS, read(r)) for r in (IN_PERCENTAGES, IN_FRACTIONS))
        self.assertEqual([option.option_name for option in first.predicted_options], OPTIONS)
        for one, other, share in zip(first.predicted_options, second.predicted_options, SHARES):
            self.assertAlmostEqual(one.probability, share, places=9)
            self.assertAlmostEqual(other.probability, share, places=9)

    def test_both_spellings_give_the_same_forecast(self):
        first, second = (option_list_from_raw(OPTIONS, read(r)) for r in (AS_NAMED, NAMED_ANOTHER_WAY))
        self.assertEqual(first, second)

    def test_percentages_among_other_rows_are_still_divided_by_100(self):
        # The parser also returned the base rates, under other names. The
        # options' own values sum to about 100: option_list_from_raw divides them.
        base_rates = [(f"Base rate of {name}", 20) for name in OPTIONS]
        finals = [(name, share * 100) for name, share in zip(OPTIONS, SHARES)]
        with self.assertLogs("option_parsing", level="WARNING"):
            got = option_list_from_raw(OPTIONS, read(rows(base_rates + finals)))
        for option, share in zip(got.predicted_options, SHARES):
            self.assertAlmostEqual(option.probability, share, places=9)

    def test_readings_written_differently_are_unequal_as_written(self):
        # What structure_output compares: the readings as written.
        self.assertTrue(read(IN_FRACTIONS) != read(IN_PERCENTAGES))
        self.assertTrue(read(NAMED_ANOTHER_WAY) != read(AS_NAMED))


class AListInPercentagesMostlyOnANameThatIsNoOption(unittest.TestCase):
    """
    The checker's question 2: one reading in percentages, with about 99 on a
    name that is no option and 1 on an option. The name is dropped with its
    99, and the option's 1 is read as a fraction: Shade A gets 0.96 where the
    answer gave it 1%. Read alike twice, the readings are one, and through the
    bot that forecast was posted (measured at 78e26fe and at 12f6c0e). Alex's
    answer 2 of 20 December 2026 (rule): "Only if that case can post a wrong
    forecast." It can, so such a reading is refused.
    """

    def test_it_is_refused(self):
        for others in (
            [("Any other shade", 99)],
            [("Any other shade", 49), ("Another shade", 50)],
            [("Any other shade", 99), ("Total", 100)],
        ):
            for ours in ([("Shade A", 1)], [("Shade A", 0.5), ("Shade B", 0.5)]):
                with self.subTest(ours=ours, others=others), self.assertLogs("option_parsing", level="WARNING"):
                    with self.assertRaisesRegex(ValueError, "^A value read is above 1.1, so the list is in percentages"):
                        option_list_from_raw(OPTIONS, read(rows(ours + others)))

    def test_a_list_in_fractions_with_a_total_row_is_still_read(self):
        # A total row in fractions, at the sum of the options' values, is
        # dropped as before: 1.02 is within the sum's tolerance of 1.
        shares = [0.46, 0.273, 0.145, 0.086, 0.056]
        with self.assertLogs("option_parsing", level="WARNING"):
            got = option_list_from_raw(OPTIONS, read(rows(list(zip(OPTIONS, shares)) + [("Total", 1.02)])))
        for option, share in zip(got.predicted_options, shares):
            self.assertAlmostEqual(option.probability, share / 1.02, places=9)


def in_percentages(pairs):
    return [(name, value * 100) for name, value in pairs]


class AListThatNamesAnOptionTwiceInTwoNotations(unittest.TestCase):
    """
    The FUP review's finding of 20 December 2026: the check above also
    refuses a list read as fractions with a value above 1.1 under an option's
    own name, when a later row for that option replaces it. 78e26fe read such
    a list by its last values. The list does not show which notation holds
    the final answer: with the base rates in percentages and then the final
    answer in fractions, 78e26fe's option_list_from_raw gave the final answer;
    with the final answer in percentages and then the base rates in
    fractions, it gave the base rates (both measured). It ends in a refusal,
    so by Alex's answer 2 of 20 December 2026 (rule) the code stays, and this
    test proves the refusal. That applies his answer 2 to a form he was not
    asked about.
    """

    def test_it_is_refused_whichever_notation_holds_the_final_answer(self):
        final, base = list(zip(OPTIONS, SHARES)), list(zip(OPTIONS, BASE_RATES))
        for what, pairs in {
            "the base rates in percentages, then the final answer": in_percentages(base) + final,
            "the final answer in percentages, then the base rates": in_percentages(final) + base,
            "one option in percentages, then the final answer": [("Shade A", 46)] + final,
        }.items():
            with self.subTest(what=what):
                with self.assertRaisesRegex(ValueError, "^A value read is above 1.1, so the list is in percentages"):
                    option_list_from_raw(OPTIONS, read(rows(pairs)))

    def test_the_findings_two_option_example_is_refused(self):
        # The finding's own example: A 30, B 70, A 0.4, B 0.6.
        reading = read(rows([("Shade A", 30), ("Shade B", 70), ("Shade A", 0.4), ("Shade B", 0.6)]))
        with self.assertRaisesRegex(ValueError, "^A value read is above 1.1, so the list is in percentages"):
            option_list_from_raw(["Shade A", "Shade B"], reading)


class AgreedReading(unittest.TestCase):
    """The parser's two readings of one answer: one reading, or a failed try."""

    def agreed(self, *readings):
        return agreed_reading(OPTIONS, [read(reading) for reading in readings])

    def assert_refused(self, *readings):
        with self.assertRaises(ValueError):
            self.agreed(*readings)

    def test_readings_equal_as_written_are_one_reading_as_before(self):
        self.assertEqual(self.agreed(IN_FRACTIONS, IN_FRACTIONS), read(IN_FRACTIONS))
        # Not read here: the caller reads the first, and refuses it as before.
        empty = {"predicted_options": []}
        self.assertEqual(self.agreed(empty, empty), read(empty))

    def test_one_answer_in_two_notations_is_one_reading(self):
        for readings in ((IN_PERCENTAGES, IN_FRACTIONS), (IN_FRACTIONS, IN_PERCENTAGES)):
            with self.subTest(first=values_of(read(readings[0]))):
                with self.assertLogs("option_parsing", level="INFO") as logs:
                    self.assertEqual(self.agreed(*readings), read(readings[0]))
                self.assertIn("give the same forecast: read as one", logs.output[-1])

    def test_sums_within_the_tolerance_of_100_in_two_notations_are_one_reading(self):
        # 98.5 and 102, the sums of question 46579's case (tests/test_option_parsing.py).
        for total in (98.5, 102):
            with self.subTest(total=total):
                in_percentages = rows(zip(OPTIONS, [share * total for share in SHARES]))
                in_fractions = rows(zip(OPTIONS, [share * total / 100 for share in SHARES]))
                with self.assertLogs("option_parsing", level="INFO"):
                    self.agreed(in_percentages, in_fractions)

    def assert_one_reading_and_one_forecast(self, first, second):
        """
        In either order the readings are one, and the forecast the bot sends,
        read from the first, is the forecast the other gives on its own.
        """
        for readings in ((first, second), (second, first)):
            with self.subTest(first=values_of(read(readings[0]))):
                with self.assertLogs("option_parsing", level="INFO") as logs:
                    agreed = self.agreed(*readings)
                self.assertEqual(agreed, read(readings[0]))
                self.assertIn("give the same forecast: read as one", logs.output[-1])
                sent = option_list_from_raw(OPTIONS, agreed)
                alone = option_list_from_raw(OPTIONS, read(readings[1]))
                for one, other in zip(sent.predicted_options, alone.predicted_options):
                    self.assertAlmostEqual(one.probability, other.probability, places=9)

    # Alex's answer of 20 December 2026 (rule): "count two readings as one when
    # the forecast we would send is the same after the rescale and the 1%
    # floor". The next three tests pin it; the one after them shows readings
    # whose forecasts differ after the rescale and the floor still refused.

    def test_readings_that_differ_only_by_the_rescale_are_one_reading(self):
        # One option holds the whole list: 1.02 in fractions in one reading,
        # 98.5 in percentages in the other. Both rescale to all of it on Shade
        # A, and the floor gives each other option 1%.
        rest = [(name, 0) for name in OPTIONS[1:]]
        in_fractions, in_percentages = rows([("Shade A", 1.02)] + rest), rows([("Shade A", 98.5)] + rest)
        self.assert_one_reading_and_one_forecast(in_fractions, in_percentages)
        sent = option_list_from_raw(OPTIONS, read(in_fractions))
        for option, share in zip(sent.predicted_options, [0.96, 0.01, 0.01, 0.01, 0.01]):
            self.assertAlmostEqual(option.probability, share, places=9)
        # The whole list, at a sum of 1.02 in fractions and of 98.5 in percentages.
        self.assert_one_reading_and_one_forecast(
            rows(zip(OPTIONS, [share * 1.02 for share in SHARES])),
            rows(zip(OPTIONS, [share * 98.5 for share in SHARES])),
        )

    def test_readings_a_small_scale_up_apart_are_one_reading(self):
        # 5% more on every option, in fractions and in percentages: the
        # rescale takes it out.
        for scale in (1, 100):
            with self.subTest(scale=scale):
                self.assert_one_reading_and_one_forecast(
                    rows(zip(OPTIONS, [share * scale for share in SHARES])),
                    rows(zip(OPTIONS, [share * scale * 1.05 for share in SHARES])),
                )

    def test_readings_that_differ_only_below_the_floor_are_one_reading(self):
        # Half a percent moved between two options under the 1% floor, and one
        # such option at 0.5% or at 0: the floor raises each to 1%, and the
        # rescale takes up the rest.
        top = [("Shade A", 0.5), ("Shade B", 0.3), ("Shade C", 0.19)]
        self.assert_one_reading_and_one_forecast(
            rows(top + [("Shade D", 0.005), ("Shade E", 0.004)]),
            rows(top + [("Shade D", 0.0), ("Shade E", 0.009)]),
        )
        self.assert_one_reading_and_one_forecast(
            rows(top + [("Shade D", 0.005), ("Shade E", 0.005)]),
            rows(top + [("Shade D", 0.005), ("Shade E", 0.0)]),
        )

    def test_readings_whose_forecasts_differ_after_the_rescale_and_the_floor_are_refused(self):
        top = [("Shade A", 0.5), ("Shade B", 0.3), ("Shade C", 0.19)]
        under = [("Shade D", 0.005), ("Shade E", 0.005)]
        different = {
            # Half a percent moved between two options above the floor.
            "a shift above the floor": rows([("Shade A", 0.495), ("Shade B", 0.305), ("Shade C", 0.19)] + under),
            # Half a percent moved from an option under the floor to one above it.
            "a shift across the floor": rows(top[:2] + [("Shade C", 0.195), ("Shade D", 0.0), ("Shade E", 0.005)]),
            # Shade E at 2% here, under the floor in the reading it is compared with.
            "an option above the floor in one only": rows(top[:2] + [("Shade C", 0.18), ("Shade D", 0.0), ("Shade E", 0.02)]),
            # 15% more on every option: past the sum's tolerance, it cannot be read.
            "a scale-up past the tolerance": rows([(name, value * 1.15) for name, value in top + under]),
        }
        for what, other in different.items():
            with self.subTest(what=what):
                self.assert_refused(rows(top + under), other)
                self.assert_refused(other, rows(top + under))

    def test_names_written_two_ways_are_one_reading(self):
        with self.assertLogs("option_parsing", level="INFO"):
            self.assertEqual(self.agreed(AS_NAMED, NAMED_ANOTHER_WAY), read(AS_NAMED))

    def test_the_same_rows_in_another_order_are_one_reading(self):
        pairs = list(zip(OPTIONS, SHARES))
        with self.assertLogs("option_parsing", level="INFO"):
            self.agreed(rows(pairs), rows(pairs[::-1]))

    def test_an_option_at_0_written_or_left_out_is_one_reading(self):
        # The parser is told to write an option at 0%; one it leaves out gets 0.
        pairs = list(zip(OPTIONS[:4], [0.5, 0.3, 0.15, 0.05]))
        with self.assertLogs("option_parsing", level="INFO"):
            self.agreed(rows(pairs + [("Shade E", 0)]), rows(pairs))

    def test_readings_that_say_different_things_are_refused(self):
        pairs = list(zip(OPTIONS, SHARES))
        different = {
            "a number": [("Shade A", 0.41), ("Shade B", 0.323)] + pairs[2:],
            "ten times the numbers": [(name, share * 10) for name, share in pairs],
            "percentages that sum to 60": [(name, share * 60) for name, share in pairs],
            "fractions that sum to 0.6": [(name, share * 0.6) for name, share in pairs],
        }
        for what, other in different.items():
            with self.subTest(what=what):
                for reading in (IN_FRACTIONS, IN_PERCENTAGES):
                    self.assert_refused(reading, rows(other))
                    self.assert_refused(rows(other), reading)

    def test_a_row_left_out_that_held_a_share_is_refused(self):
        # Left out, Shade E gets 0 and then the floor, not its 3.6%.
        pairs = list(zip(OPTIONS, SHARES))
        for reading in (IN_FRACTIONS, IN_PERCENTAGES):
            with self.assertLogs("option_parsing", level="WARNING"):
                self.assert_refused(reading, rows(pairs[:-1]))

    def test_readings_that_differ_with_a_name_that_is_no_option_are_refused(self):
        pairs = list(zip(OPTIONS, SHARES))
        for other in (
            [("Shade Z", 0.46)] + pairs[1:],
            pairs + [("Total", 1.0)],
            [],
        ):
            with self.subTest(other=other):
                self.assert_refused(IN_FRACTIONS, rows(other))
                self.assert_refused(rows(other), IN_FRACTIONS)

    def test_percentages_mostly_on_a_name_that_is_no_option_are_refused(self):
        # Read on its own, a list in percentages with 99 on a name that is no
        # option and 1 on an option was read as fractions, so the option got
        # the whole forecast (measured at 78e26fe). option_list_from_raw now
        # refuses it (AListInPercentagesMostlyOnANameThatIsNoOption). Two
        # readings of such an answer never agree here either, in two
        # notations or with a name written another way.
        in_percentages = rows([("Shade A", 1), ("Shade Z", 99)])
        for other in (
            rows([("Shade A", 0.01), ("Shade Z", 0.99)]),
            rows([("shade a", 1), ("Shade Z", 99)]),
        ):
            with self.subTest(other=other):
                self.assert_refused(in_percentages, other)
                self.assert_refused(other, in_percentages)

    def test_readings_that_differ_where_one_names_an_option_twice_are_refused(self):
        # The checker's note: one reading gives the final answer and then the
        # base rates under the same names, the other the base rates only. Read
        # by its last values the first gives the base rates, so the two gave
        # one forecast, and the base rates were posted (measured at 12f6c0e;
        # at 78e26fe structure_output refused the pair). This applies Alex's
        # answer 2 of 20 December 2026 to a case he was not asked about.
        final, base = list(zip(OPTIONS, SHARES)), list(zip(OPTIONS, BASE_RATES))
        pairs = {
            "the final answer, then the base rates": (rows(final + base), rows(base)),
            # In the text's order the last values are the final answer, but a
            # reading that lists both does not show which it lists last.
            "the base rates, then the final answer": (rows(base + final), rows(final)),
        }
        for what, (twice, once) in pairs.items():
            for readings in ((twice, once), (once, twice)):
                with self.subTest(what=what, first=values_of(read(readings[0]))):
                    with self.assertRaisesRegex(
                        ValueError, "^The parser's readings differ, and one names an option more than once"
                    ):
                        self.agreed(*readings)

    def test_readings_a_little_apart_are_refused(self):
        # The same forecast is the same to 1e-9, option by option
        # (SAME_FORECAST_TOLERANCE). Here Shade B gains what Shade C loses,
        # so the sum stays the same.
        for apart in (1e-3, 1e-6, 1e-8):
            values = [0.46, 0.273 + apart, 0.145 - apart, 0.086, 0.036]
            other = rows(zip(OPTIONS, values))
            with self.subTest(apart=apart):
                for reading in (IN_FRACTIONS, IN_PERCENTAGES):
                    self.assert_refused(reading, other)
                    self.assert_refused(other, reading)

    def test_readings_that_give_two_options_each_others_values_are_refused(self):
        # The same numbers, but Shade B and Shade C swapped: the first option
        # and the set of numbers agree, the forecast does not.
        swapped = rows(zip(OPTIONS, [0.46, 0.145, 0.273, 0.086, 0.036]))
        for reading in (IN_FRACTIONS, IN_PERCENTAGES):
            self.assert_refused(reading, swapped)
            self.assert_refused(swapped, reading)

    def test_a_reading_that_differs_and_holds_no_option_is_refused_for_that(self):
        empty = {"predicted_options": []}
        for readings in ((IN_FRACTIONS, empty), (empty, IN_FRACTIONS)):
            with self.subTest(first=values_of(read(readings[0]))):
                with self.assertRaisesRegex(
                    ValueError, "^The parser's readings differ, and one holds no option or a name that is no option"
                ):
                    self.agreed(*readings)

    def test_a_reading_that_differs_and_cannot_be_read_is_refused_for_that(self):
        sum_of_60 = rows([(name, share * 0.6) for name, share in zip(OPTIONS, SHARES)])
        for readings in ((IN_FRACTIONS, sum_of_60), (sum_of_60, IN_FRACTIONS)):
            with self.subTest(first=values_of(read(readings[0]))):
                with self.assertRaisesRegex(
                    ValueError,
                    r"^The parser's readings differ, and one cannot be read: The parsed probabilities sum to 0\.6000",
                ) as refused:
                    self.agreed(*readings)
                self.assertIsInstance(refused.exception.__cause__, ValueError)


class WhatTheParserIsShown(unittest.TestCase):
    def test_the_schema_the_parser_must_fill(self):
        # The class docstring is prompt text: it is the description in the
        # schema the parser is shown. The schema sets no upper limit, so
        # percentages are valid as well as fractions.
        schema = RawPredictedOptionList.model_json_schema()
        self.assertEqual(
            schema["description"], "The option probabilities as the parser read them, not yet checked."
        )
        self.assertEqual(
            schema["$defs"]["RawPredictedOption"]["properties"]["probability"],
            {"minimum": 0, "title": "Probability", "type": "number"},
        )


class InsideTheBot(OfflineTestCase):
    def forecast(self, shape, readings=None):
        return self.forecast_with(
            SHAPES[shape]["forecaster_answer"], readings or SHAPES[shape]["parser_readings"]
        )

    def forecast_with(self, answer_lines, readings, publish=False):
        """The question forecast with this answer and these parser readings in turn; published if asked."""
        answer = "\n".join(answer_lines)
        self.models.forecast_answer = lambda model, prompt, n: answer
        self.models.parse_answer = readings_in_turn(readings)
        self.bot = self.make_bot(publish=publish, skip=False)
        [report] = asyncio.run(self.bot.forecast_questions([question()], return_exceptions=True))
        return report

    def parser_calls(self):
        return [call for call in self.models.calls if PARSER_PROMPT in call["prompt"]]

    def what_a_log_shows(self, report):
        """A failed question as a run's public log shows it, and where the error was raised."""
        if not isinstance(report, BaseException):
            return repr(report)
        alerts = "; ".join(f"{alert.kind}: {alert.detail}" for alert in self.bot.alerts.alerts)
        raised = "; ".join(
            f"{type(root).__name__} raised by {raised_in(root).name} "
            f"({Path(raised_in(root).filename).name} line {raised_in(root).lineno}): {str(root)[:70]}"
            for root in root_causes(report)
        )
        return (
            f"no forecast: failed ({main.error_kind(report)}), {self.bot._cost_text(question())}; "
            f"{alerts}; {raised}"
        )

    def assert_forecast(self, report, alerts=None):
        if not isinstance(report, ForecastReport):
            self.fail(self.what_a_log_shows(report))
        got = {option.option_name: option.probability for option in report.prediction.predicted_options}
        self.assertEqual(list(got), OPTIONS)
        for option, share in zip(OPTIONS, SHARES):
            self.assertAlmostEqual(got[option], share, places=9)
        # The first try gave the forecast: one forecaster call, and the
        # parser read it twice, from the same prompt.
        self.assertEqual(len(self.models.forecast_calls), 1)
        self.assertEqual(len({call["prompt"] for call in self.parser_calls()}), 1)
        self.assertIn("RawPredictedOptionList", self.parser_calls()[0]["prompt"])
        self.assertEqual(self.bot.alerts.counts(), alerts or {})

    def assert_fails_as_question_47348_did(self, report, error, function):
        """No forecast, shown in a log as question 47348 was, for an error of this type from this function."""
        self.assertIsInstance(report, BaseException, repr(report))
        # Every try was made, each with one forecaster call and two parser
        # calls, after the research and its summary: 11 model calls for 3 tries.
        self.assertEqual(len(self.models.forecast_calls), TRIES)
        self.assertEqual(len(self.parser_calls()), 2 * TRIES)
        self.assertEqual(len(self.models.calls), 2 + 3 * TRIES)
        self.assertTrue(
            self.bot._cost_text(question()).endswith(f"over {2 + 3 * TRIES} model calls"),
            self.bot._cost_text(question()),
        )
        # The alert lines: a retry for each try but the last, then the failure.
        retries = [
            ("retry_used", f"try {number} of {TRIES} with {FORECASTER} failed ({error}); the research is reused")
            for number in range(1, TRIES)
        ]
        self.assertEqual(
            [(alert.kind, alert.detail) for alert in self.bot.alerts.alerts],
            retries + [("question_failed", f"ExceptionGroup ({error})")],
        )
        [root] = root_causes(report)
        self.assertEqual(type(root).__name__, error)
        self.assertEqual(raised_in(root).name, function)

    def test_one_answer_read_in_two_notations_gets_a_forecast(self):
        report = self.forecast("one_answer_in_two_notations")
        self.assertEqual(len(self.parser_calls()), 2, self.what_a_log_shows(report))
        self.assert_forecast(report)

    def test_the_two_notations_in_the_other_order_get_the_same_forecast(self):
        report = self.forecast("one_answer_in_two_notations", [IN_FRACTIONS, IN_PERCENTAGES])
        self.assertEqual(len(self.parser_calls()), 2, self.what_a_log_shows(report))
        self.assert_forecast(report)

    def test_one_answer_with_names_written_two_ways_gets_a_forecast(self):
        report = self.forecast("one_answer_with_names_written_two_ways")
        self.assertEqual(len(self.parser_calls()), 2, self.what_a_log_shows(report))
        self.assert_forecast(report)

    def assert_sent_as_each_reading_gives_alone(self, answer_lines, readings):
        """
        Published: one try, the parser's two readings are one, and the forecast
        posted is the forecast each reading gives on its own.
        """
        report = self.forecast_with(answer_lines, readings, publish=True)
        self.assertIsInstance(report, ForecastReport, self.what_a_log_shows(report))
        self.assertEqual(len(self.models.forecast_calls), 1)
        self.assertEqual(len(self.parser_calls()), 2)
        [sent] = self.metaculus.forecasts()
        self.assertEqual(sent["question"], question().id_of_question)
        posted = sent["probability_yes_per_category"]
        self.assertEqual(list(posted), OPTIONS)
        for reading in readings:
            alone = option_list_from_raw(OPTIONS, read(reading))
            for option in alone.predicted_options:
                self.assertAlmostEqual(posted[option.option_name], option.probability, places=9)
        return posted

    def test_readings_that_differ_only_by_the_rescale_send_one_forecast(self):
        # Alex's answer of 20 December 2026, through the bot to what is posted.
        rest = [(name, 0) for name in OPTIONS[1:]]
        posted = self.assert_sent_as_each_reading_gives_alone(
            ["Adjusted forecast:", "Shade A: 98.5%"] + [f"{name}: 0%" for name in OPTIONS[1:]],
            [rows([("Shade A", 1.02)] + rest), rows([("Shade A", 98.5)] + rest)],
        )
        for option, share in zip(OPTIONS, [0.96, 0.01, 0.01, 0.01, 0.01]):
            self.assertAlmostEqual(posted[option], share, places=9)

    def test_readings_a_small_scale_up_apart_send_one_forecast(self):
        self.assert_sent_as_each_reading_gives_alone(
            SHAPES["one_answer_in_two_notations"]["forecaster_answer"],
            [IN_PERCENTAGES, rows(zip(OPTIONS, [share * 105 for share in SHARES]))],
        )

    def test_readings_that_differ_only_below_the_floor_send_one_forecast(self):
        top = [("Shade A", 0.5), ("Shade B", 0.3), ("Shade C", 0.19)]
        self.assert_sent_as_each_reading_gives_alone(
            ["Adjusted forecast:", "Shade A: 50%", "Shade B: 30%", "Shade C: 19%", "Shade D: 0.5%", "Shade E: 0.4%"],
            [rows(top + [("Shade D", 0.005), ("Shade E", 0.004)]), rows(top + [("Shade D", 0.0), ("Shade E", 0.009)])],
        )

    def test_a_list_in_percentages_mostly_on_a_name_that_is_no_option_is_not_posted(self):
        # Alex's answer 2 of 20 December 2026: the parser reads the list alike
        # twice, so the readings are one, and the list is refused when it is
        # read. Every try fails the same way, and nothing is posted.
        reading = rows([("Shade A", 1), ("Any other shade", 99)])
        # INFO: the bot's log is kept out of the output whether the try fails or not.
        with self.assertLogs("main", level="INFO"):
            report = self.forecast_with(
                ["Adjusted forecast:", "Shade A: 1%", "Any other shade: 99%"], [reading], publish=True
            )
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_the_final_answer_then_the_base_rates_against_the_base_rates_alone_is_not_posted(self):
        # The checker's note, through the bot with publish on: every try's two
        # readings are refused, and nothing is posted. This applies Alex's
        # answer 2 of 20 December 2026 to a case he was not asked about.
        final, base = list(zip(OPTIONS, SHARES)), list(zip(OPTIONS, BASE_RATES))
        answer = [
            "Reference class and base rate: SYNTHETIC. Base rates: Shade A 30%, Shade B 30%, "
            "Shade C 20%, Shade D 10%, Shade E 10%.",
            "Current evidence: SYNTHETIC.",
            "Adjusted forecast:",
        ] + [f"{name}: {share:.1%}" for name, share in final]
        with self.assertLogs("main", level="INFO"):
            report = self.forecast_with(answer, [rows(final + base), rows(base)], publish=True)
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assert_fails_as_question_47348_did(report, "ValueError", "agreed_reading")

    def test_a_list_that_names_each_option_twice_in_two_notations_is_not_posted(self):
        # The FUP review's finding of 20 December 2026, through the bot with
        # publish on: the parser reads the base rates in percentages and then
        # the final answer in fractions, alike twice, so the readings are one.
        # 78e26fe's option_list_from_raw read the last values (measured); now
        # the list is refused when it is read, every try fails the same way,
        # and nothing is posted (Alex's answer 2 of 20 December 2026, applied).
        final, base = list(zip(OPTIONS, SHARES)), list(zip(OPTIONS, BASE_RATES))
        answer = [
            "Reference class and base rate: SYNTHETIC. Base rates: Shade A 30%, Shade B 30%, "
            "Shade C 20%, Shade D 10%, Shade E 10%.",
            "Current evidence: SYNTHETIC.",
            "Adjusted forecast:",
        ] + [f"{name}: {share:.1%}" for name, share in final]
        with self.assertLogs("main", level="INFO"):
            report = self.forecast_with(answer, [rows(in_percentages(base) + final)], publish=True)
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_two_readings_that_differ_get_no_forecast(self):
        # Refused by agreed_reading now, where structure_output refused them
        # before: the bot reads each answer twice and compares the readings.
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("two_readings_that_differ")
        self.assert_fails_as_question_47348_did(report, "ValueError", "agreed_reading")

    def test_no_option_read_gets_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("no_option_read")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_the_prompts_placeholder_names_get_their_forecast(self):
        # Refused until 28 December 2026. Alex's answer of that day: a full
        # set of labels, in the order shown, is read by place.
        with self.assertLogs("option_parsing", level="INFO"):
            report = self.forecast("names_that_are_not_options")
        self.assert_forecast(report)

    def test_names_that_are_not_options_get_no_forecast(self):
        names = [f"Choice {number}" for number in range(1, 6)]
        answer = ["Adjusted forecast:"] + [f"{name}: {share:.1%}" for name, share in zip(names, SHARES)]
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast_with(answer, [rows(zip(names, SHARES))])
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_a_sum_far_from_1_gets_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("a_sum_far_from_1")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_with_the_second_lab_on_its_parser_reads_again_when_the_readings_differ(self):
        # L4: the second lab's parser stands in when the parser's readings
        # differ, and reads the answer twice itself. Here its readings agree.
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        differ = SHAPES["two_readings_that_differ"]["parser_readings"]
        report = self.forecast("two_readings_that_differ", differ + [IN_FRACTIONS, IN_FRACTIONS])
        self.assert_forecast(report, alerts={"second_lab": 1})
        self.assertEqual(
            [call["model"] for call in self.parser_calls()],
            [main.HELPER_MODEL] * 2 + [main.SECOND_PARSER_MODEL] * 2,
        )
        [alert] = self.bot.alerts.alerts
        self.assertEqual(alert.detail, f"parsing failed (ValueError); {main.SECOND_PARSER_MODEL} stands in")

    def test_with_the_second_lab_on_readings_that_agree_but_cannot_be_used_are_refused_as_before(self):
        # L4 as before: the second lab stands in for a parse that fails, not
        # for an answer that the parser read the same way twice and the bot
        # cannot use.
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("no_option_read")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")
        self.assertNotIn(main.SECOND_PARSER_MODEL, [call["model"] for call in self.models.calls])

    def test_with_the_second_lab_on_one_answer_in_two_notations_needs_no_second_lab(self):
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        self.assert_forecast(self.forecast("one_answer_in_two_notations"))
        self.assertEqual([call["model"] for call in self.parser_calls()], [main.HELPER_MODEL] * 2)


def yes_no_question():
    return BinaryQuestion(
        question_text="Will the SYNTHETIC event happen?",
        id_of_post=106,
        id_of_question=1006,
        page_url="https://www.metaculus.com/questions/106/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=["bot-testing-area"],
    )


class TheCapAndTheSecondLab(OfflineTestCase):
    """
    The daily cap is never retried past: a parse the cap refuses ends the
    question, and the second lab's parser does not stand in (_parse_with). The
    multiple choice path and the yes/no path both parse through _parse_with.
    """

    def setUp(self):
        super().setUp()
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        # forecasting-tools waits a second before it tries a failed parser
        # call again. Here the wait is noted, not taken.
        self.waits = []

        async def note_the_wait(seconds):
            self.waits.append(seconds)

        patch = mock.patch.object(library_tries, "asyncio", types.SimpleNamespace(sleep=note_the_wait))
        patch.start()
        self.addCleanup(patch.stop)

    def forecast_with_the_parser_refused(self, question, refusal):
        """The question forecast while the meter refuses every call made for the parser, with this error."""
        self.bot = self.make_bot(publish=False, skip=False)
        allow = self.bot.meter.ensure_affordable

        def refuse_the_parser(amount, model, purpose):
            if purpose == "parser":
                raise refusal
            return allow(amount, model, purpose)

        with mock.patch.object(self.bot.meter, "ensure_affordable", side_effect=refuse_the_parser):
            [report] = asyncio.run(self.bot.forecast_questions([question], return_exceptions=True))
        return report

    def parser_calls(self):
        return [call for call in self.models.calls if PARSER_PROMPT in call["prompt"]]

    def what_happened(self, report):
        called = [call["model"] for call in self.models.calls]
        return f"{type(report).__name__}; calls: {called}; alerts: {self.bot.alerts.counts()}"

    def assert_ended_by_the_cap(self, report):
        self.assertTrue(isinstance(report, BaseException), self.what_happened(report))
        self.assertTrue(main._caused_by(report, SpendCapReached), self.what_happened(report))
        self.assertEqual(self.parser_calls(), [])
        self.assertNotIn(main.SECOND_PARSER_MODEL, [call["model"] for call in self.models.calls])
        self.assertNotIn("second_lab", self.bot.alerts.counts())
        # No new try: the forecaster was asked once.
        self.assertEqual(len(self.models.forecast_calls), 1)

    def answer_the_multiple_choice_question(self):
        answer = "\n".join(SHAPES["one_answer_in_two_notations"]["forecaster_answer"])
        self.models.forecast_answer = lambda model, prompt, n: answer
        self.models.parse_answer = readings_in_turn([IN_FRACTIONS])

    def test_a_multiple_choice_parse_refused_by_the_cap_ends_the_question(self):
        self.answer_the_multiple_choice_question()
        refusal = SpendCapReached("SYNTHETIC: the cap has no room for the parser")
        self.assert_ended_by_the_cap(self.forecast_with_the_parser_refused(question(), refusal))

    def test_a_yes_no_parse_refused_by_the_cap_ends_the_question(self):
        refusal = SpendCapReached("SYNTHETIC: the cap has no room for the parser")
        self.assert_ended_by_the_cap(self.forecast_with_the_parser_refused(yes_no_question(), refusal))

    def test_a_parse_that_fails_for_another_reason_goes_to_the_second_lab(self):
        # The same refusal, but not the cap's: the second lab's parser stands
        # in, and the question gets its forecast.
        self.answer_the_multiple_choice_question()
        report = self.forecast_with_the_parser_refused(question(), RuntimeError("SYNTHETIC: the parser failed"))
        self.assertTrue(isinstance(report, ForecastReport), self.what_happened(report))
        self.assertEqual([call["model"] for call in self.parser_calls()], [main.SECOND_PARSER_MODEL] * 2)
        self.assertEqual(self.bot.alerts.counts(), {"second_lab": 1})
        self.assertEqual(len(self.models.forecast_calls), 1)


# Imports this module in a new Python with every connection that is not to
# this computer refused and noted, before anything else, and prints the
# connections tried. Its arguments are the tests folder and the top folder.
IMPORT_ON_ITS_OWN = """
import json, socket, sys
tried = []
here = ("127.0.0.1", "::1", "localhost")
real_getaddrinfo, real_connect, real_create = socket.getaddrinfo, socket.socket.connect, socket.create_connection

def refuse(address):
    tried.append(str(address))
    raise ConnectionRefusedError("SYNTHETIC: no network for a test module")

def getaddrinfo(host, *args, **kwargs):
    if host is not None and host not in here:
        refuse(host)
    return real_getaddrinfo(host, *args, **kwargs)

def connect(self, address):
    if (address[0] if isinstance(address, tuple) else address) not in here:
        refuse(address)
    return real_connect(self, address)

def create_connection(address, *args, **kwargs):
    if address[0] not in here:
        refuse(address)
    return real_create(address, *args, **kwargs)

socket.getaddrinfo, socket.socket.connect, socket.create_connection = getaddrinfo, connect, create_connection
sys.path[:0] = sys.argv[1:3]
import test_parse_fault_47348
print(json.dumps(tried))
"""


class ImportedOnItsOwn(unittest.TestCase):
    def test_this_module_imported_on_its_own_tries_no_connection(self):
        # Run on its own (unittest discover -s tests -p test_parse_fault_47348.py),
        # this module must import support before anything that imports
        # litellm: litellm, imported first, fetches its price list from the
        # network. The new Python gets the environment with litellm's local
        # price list switch taken out, so only this module's imports set it.
        environment = {name: value for name, value in os.environ.items() if name != "LITELLM_LOCAL_MODEL_COST_MAP"}
        # Neither litellm nor main may read a .env, whatever the order.
        environment.update(LITELLM_MODE="PRODUCTION", GLASS_EARTH_SKIP_DOTENV="1")
        tests = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-I", "-c", IMPORT_ON_ITS_OWN, str(tests), str(tests.parent)],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=folder,
                env=environment,
            )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]), [])


if __name__ == "__main__":
    unittest.main()
