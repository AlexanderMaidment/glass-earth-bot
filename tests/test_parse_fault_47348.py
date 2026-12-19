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
known limit. The other shapes are answers the bot cannot use, and they are
refused as before. Everything here is SYNTHETIC; nothing reaches the network.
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
AS_NAMED, NAMED_ANOTHER_WAY = SHAPES["one_answer_with_names_written_two_ways"]["parser_readings"]
# What those readings say, in the options' order.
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


if __name__ == "__main__":
    unittest.main()
