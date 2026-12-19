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

The logs show an exception's type and never an answer (run_log.py), so which
of the three it was is not known. tests/fixtures/parse_fault_47348.json holds
a made-up answer of each shape, and the tests here check that each shape
shows in a log as question 47348 did.

One shape is a fault: an answer read once in percentages and once in
fractions. Both notations are valid in a RawPredictedOptionList, so the two
readings were unequal lists and the try failed, though they say the same
thing. A list in percentages is held in fractions, so the two readings are
equal and the question gets a forecast. The other shapes are answers the bot
cannot use, and they are refused as before. Everything here is SYNTHETIC;
nothing reaches the network.
"""

import asyncio
import itertools
import json
import traceback
import unittest
from pathlib import Path

from forecasting_tools import ForecastReport, MultipleChoiceQuestion

from option_parsing import RawPredictedOptionList, option_list_from_raw
from support import OfflineTestCase, load_fixture

import main  # noqa: E402  (after support, which clears the environment)

FAULT = load_fixture("parse_fault_47348.json")
OPTIONS = FAULT["options"]
SHAPES = FAULT["shapes"]
IN_PERCENTAGES, IN_FRACTIONS = SHAPES["one_answer_in_two_notations"]["parser_readings"]
# What both of those readings say, in the options' order.
SHARES = [0.46, 0.273, 0.145, 0.086, 0.036]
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


class TwoNotations(unittest.TestCase):
    def test_a_list_in_percentages_is_held_in_fractions(self):
        # 3.6 / 100 is 0.036000000000000004 in floating point: the list is
        # rounded, so it holds the same numbers as a reading in fractions.
        self.assertEqual(values_of(read(IN_PERCENTAGES)), SHARES)

    def test_a_list_in_fractions_is_kept_as_read(self):
        self.assertEqual(values_of(read(IN_FRACTIONS)), SHARES)

    def test_one_answer_in_two_notations_is_one_reading(self):
        in_percentages, in_fractions = read(IN_PERCENTAGES), read(IN_FRACTIONS)
        # What structure_output asks of each reading against the first.
        self.assertFalse(in_fractions != in_percentages)
        self.assertFalse(in_percentages != in_fractions)

    def test_both_notations_give_the_same_forecast(self):
        first, second = (option_list_from_raw(OPTIONS, read(r)) for r in (IN_PERCENTAGES, IN_FRACTIONS))
        self.assertEqual(first, second)
        self.assertEqual([option.option_name for option in first.predicted_options], OPTIONS)
        for option, share in zip(first.predicted_options, SHARES):
            self.assertAlmostEqual(option.probability, share, places=9)

    def test_a_sum_within_the_tolerance_of_100_is_percentages(self):
        # 98.5 and 102, the sums of question 46579's case (tests/test_option_parsing.py).
        for total in (98.5, 102):
            with self.subTest(total=total):
                in_percentages = read(rows(zip(OPTIONS, [share * total for share in SHARES])))
                in_fractions = read(rows(zip(OPTIONS, [share * total / 100 for share in SHARES])))
                for one, other in zip(values_of(in_percentages), values_of(in_fractions)):
                    self.assertAlmostEqual(one, other, places=9)

    def test_a_list_that_does_not_sum_to_about_100_is_kept_as_read(self):
        for factor in (0.6, 10, 60, 150):
            with self.subTest(factor=factor):
                values = [share * factor for share in SHARES]
                self.assertEqual(values_of(read(rows(zip(OPTIONS, values)))), values)

    def test_readings_that_differ_are_still_two_readings(self):
        # Only the notation of the whole list is brought to one form. A name
        # written another way in one reading still makes two readings.
        pairs = list(zip(OPTIONS, SHARES))
        different = {
            "a number": [("Shade A", 0.41), ("Shade B", 0.323)] + pairs[2:],
            "a name": [("Shade Z", 0.46)] + pairs[1:],
            "a name written another way": [("shade a.", 0.46)] + pairs[1:],
            "the order": pairs[::-1],
            "a row left out": pairs[:-1],
            "a row at 0 added": pairs + [("Shade F", 0)],
            "ten times the numbers": [(name, share * 10) for name, share in pairs],
            "percentages that sum to 60": [(name, share * 60) for name, share in pairs],
        }
        for what, other in different.items():
            with self.subTest(what=what):
                for reading in (IN_FRACTIONS, IN_PERCENTAGES):
                    self.assertTrue(read(rows(other)) != read(reading))
                    self.assertTrue(read(reading) != read(rows(other)))


class InsideTheBot(OfflineTestCase):
    def forecast(self, shape, readings=None):
        answer = "\n".join(SHAPES[shape]["forecaster_answer"])
        self.models.forecast_answer = lambda model, prompt, n: answer
        self.models.parse_answer = readings_in_turn(readings or SHAPES[shape]["parser_readings"])
        self.bot = self.make_bot(publish=False, skip=False)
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

    def assert_forecast(self, report):
        if not isinstance(report, ForecastReport):
            self.fail(self.what_a_log_shows(report))
        got = {option.option_name: option.probability for option in report.prediction.predicted_options}
        self.assertEqual(list(got), OPTIONS)
        for option, share in zip(OPTIONS, SHARES):
            self.assertAlmostEqual(got[option], share, places=9)
        # The first try gave the forecast: one forecaster call, one parser
        # call for each reading, no alert.
        self.assertEqual(len(self.models.forecast_calls), 1)
        self.assertEqual(len(self.parser_calls()), 2)
        self.assertEqual(self.bot.alerts.counts(), {})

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
        self.assert_forecast(self.forecast("one_answer_in_two_notations"))

    def test_the_two_notations_in_the_other_order_get_the_same_forecast(self):
        self.assert_forecast(self.forecast("one_answer_in_two_notations", [IN_FRACTIONS, IN_PERCENTAGES]))

    def test_two_readings_that_differ_get_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("two_readings_that_differ")
        self.assert_fails_as_question_47348_did(report, "ValueError", "structure_output")

    def test_no_option_read_gets_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("no_option_read")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_names_that_are_not_options_get_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("names_that_are_not_options")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

    def test_a_sum_far_from_1_gets_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            report = self.forecast("a_sum_far_from_1")
        self.assert_fails_as_question_47348_did(report, "ValueError", "option_list_from_raw")

