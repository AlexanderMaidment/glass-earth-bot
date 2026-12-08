"""
Reading a multiple choice forecast's option probabilities (option_parsing.py),
on its own and inside the bot, with a SYNTHETIC question and SYNTHETIC model
answers. Metaculus question 46579 (8 November 2026) got no forecast because
the parsed probabilities of its 12 options failed forecasting-tools' strict
sum check on every parser try; the tests here hold that case.
"""

import asyncio
import unittest

from forecasting_tools import (
    BinaryQuestion,
    ForecastReport,
    MultipleChoiceQuestion,
    PredictedOption,
    PredictedOptionList,
)

from option_parsing import (
    FlatAnswer,
    RawPredictedOption,
    RawPredictedOptionList,
    option_list_from_raw,
    refuse_flat_options,
)
from support import OfflineTestCase, SyntheticModels

import main  # noqa: E402  (after support, which clears the environment)

# How many tries one forecast gets before the bot gives up on it: its own
# model's, then one from the fallback forecaster.
TRIES = main.MAIN_FORECAST_ATTEMPTS + 1

COMMON = dict(
    background_info="SYNTHETIC background.",
    resolution_criteria="SYNTHETIC criteria.",
    fine_print="SYNTHETIC fine print.",
    tournament_slugs=["bot-testing-area"],
)
# Twelve SYNTHETIC options, as many as question 46579 had.
OPTIONS = [f"Shade {letter}" for letter in "ABCDEFGHIJKL"]
# Percentages that sum to 98.5 and to 102: both fail forecasting-tools' check.
SHARES_98_5 = [20, 15, 12, 10, 8, 7, 6, 5, 5, 4, 3.5, 3]
SHARES_102 = [22, 16, 12, 10, 9, 8, 6, 5, 5, 4, 3, 2]
# The same options written as a forecaster might: case, punctuation, a
# trailing period, quotes, brackets, an underscore.
WRITTEN = [
    "shade a", "SHADE B", "Shade C.", "Shade-D", "Shade E", '"Shade F"',
    "Shade G", "shade_h", "Shade I", "(Shade J)", "Shade K", "SHADE L.",
]
PARSER_PROMPT = "You are a data analyst helping to convert text into structured data"


def twelve_options():
    return MultipleChoiceQuestion(
        question_text="Which SYNTHETIC shade is chosen?",
        id_of_post=103,
        id_of_question=1003,
        page_url="https://www.metaculus.com/questions/103/",
        options=OPTIONS,
        **COMMON,
    )


def binary(post_id=101, question_id=1001):
    return BinaryQuestion(
        question_text="Will the SYNTHETIC binary event happen?",
        id_of_post=post_id,
        id_of_question=question_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}/",
        **COMMON,
    )


def raw(pairs):
    return RawPredictedOptionList(
        predicted_options=[
            RawPredictedOption(option_name=name, probability=value) for name, value in pairs
        ]
    )


def fractions(shares):
    return [share / 100 for share in shares]


def final_lines(names, shares):
    head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
    return head + "Adjusted forecast:\n" + "\n".join(f"{n}: {s}%" for n, s in zip(names, shares))


class TheCause(unittest.TestCase):
    def test_forecasting_tools_refuses_probabilities_summing_to_98_5_percent(self):
        # What ended question 46579: the parser's faithful copy of the final
        # lines fails this validator on every try, and the ValueError ends
        # the question instead of a forecast.
        with self.assertRaises(ValueError):
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=name, probability=value)
                    for name, value in zip(OPTIONS, fractions(SHARES_98_5))
                ]
            )

    def test_the_raw_list_accepts_the_same_values(self):
        raw_list = raw(zip(OPTIONS, fractions(SHARES_98_5)))
        self.assertEqual(len(raw_list.predicted_options), 12)


class OptionListFromRaw(unittest.TestCase):
    def values_of(self, result):
        self.assertEqual([o.option_name for o in result.predicted_options], OPTIONS)
        values = [o.probability for o in result.predicted_options]
        self.assertAlmostEqual(sum(values), 1.0, places=9)
        return values

    def test_a_sum_below_1_is_rescaled(self):
        values = self.values_of(option_list_from_raw(OPTIONS, raw(zip(OPTIONS, fractions(SHARES_98_5)))))
        for value, share in zip(values, SHARES_98_5):
            self.assertAlmostEqual(value, share / 98.5, places=9)

    def test_a_sum_above_1_is_rescaled(self):
        values = self.values_of(option_list_from_raw(OPTIONS, raw(zip(OPTIONS, fractions(SHARES_102)))))
        for value, share in zip(values, SHARES_102):
            self.assertAlmostEqual(value, share / 102, places=9)

    def test_names_match_without_case_spaces_or_punctuation(self):
        values = self.values_of(option_list_from_raw(OPTIONS, raw(zip(WRITTEN, fractions(SHARES_102)))))
        for value, share in zip(values, SHARES_102):
            self.assertAlmostEqual(value, share / 102, places=9)

    def test_percentages_are_divided_by_100(self):
        values = self.values_of(option_list_from_raw(OPTIONS, raw(zip(OPTIONS, SHARES_98_5))))
        self.assertAlmostEqual(values[0], 20 / 98.5, places=9)

    def test_an_option_left_out_gets_the_floor(self):
        shares = [25, 15, 12, 10, 8, 7, 6, 5, 5, 4, 3]  # 11 options, summing to 100
        with self.assertLogs("option_parsing", level="WARNING"):
            result = option_list_from_raw(OPTIONS, raw(zip(OPTIONS[:11], fractions(shares))))
        values = self.values_of(result)
        self.assertEqual(values[11], 0.01)  # the floor for 12 options
        self.assertAlmostEqual(values[0], 0.25 * 0.99, places=9)

    def test_a_name_given_twice_keeps_its_last_value(self):
        pairs = [("Shade A", 0.5)] + list(zip(OPTIONS, fractions(SHARES_102)))
        values = self.values_of(option_list_from_raw(OPTIONS, raw(pairs)))
        self.assertAlmostEqual(values[0], 22 / 102, places=9)

    def test_names_that_are_not_options_are_dropped(self):
        pairs = list(zip(OPTIONS, fractions(SHARES_98_5))) + [("Reference class", 0.3)]
        with self.assertLogs("option_parsing", level="WARNING"):
            values = self.values_of(option_list_from_raw(OPTIONS, raw(pairs)))
        self.assertAlmostEqual(values[0], 20 / 98.5, places=9)

    def test_a_sum_too_far_from_1_is_refused(self):
        for factor in (0.6, 1.2, 0.5 * 100):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                option_list_from_raw(
                    OPTIONS, raw(zip(OPTIONS, [v * factor for v in fractions(SHARES_98_5)]))
                )

    def test_nothing_matching_is_refused(self):
        with self.assertRaises(ValueError):
            option_list_from_raw(OPTIONS, raw([]))
        with self.assertLogs("option_parsing", level="WARNING"), self.assertRaises(ValueError):
            option_list_from_raw(OPTIONS, raw([("Nothing", 1.0)]))

    def test_options_sharing_a_key_match_only_exactly(self):
        options = ["A.B", "AB", "C"]
        with self.assertLogs("option_parsing", level="WARNING"):
            result = option_list_from_raw(options, raw([("A.B", 0.6), ("ab", 0.1), ("c", 0.4)]))
        got = {o.option_name: o.probability for o in result.predicted_options}
        self.assertEqual(got["AB"], 0.01)
        self.assertAlmostEqual(got["A.B"], 0.6 * 0.99, places=9)

    def test_an_equal_split_is_refused_as_a_flat_answer(self):
        # L3: every option the same is a default, never a forecast, whether
        # written as fractions or as percentages that sum to 100.
        for values in ([1 / 12] * 12, [8.33] * 12):
            with self.subTest(values=values[0]), self.assertRaises(FlatAnswer):
                refuse_flat_options(option_list_from_raw(OPTIONS, raw(zip(OPTIONS, values))))
        self.assertTrue(issubclass(FlatAnswer, ValueError), "a failed try, like an unreadable answer")

    def test_a_list_with_any_difference_is_not_flat(self):
        values = [8.3] * 11 + [8.7]
        got = refuse_flat_options(option_list_from_raw(OPTIONS, raw(zip(OPTIONS, values))))
        self.assertEqual(len(got.predicted_options), 12)


class InsideTheBot(OfflineTestCase):
    def forecast(self, text, *questions):
        def answer(model, prompt, n):
            if "Option_A" in prompt:
                return text
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        self.bot = self.make_bot(publish=False, skip=False)
        return asyncio.run(
            self.bot.forecast_questions(list(questions) or [twelve_options()], return_exceptions=True)
        )

    def parser_calls(self):
        return [call for call in self.models.calls if PARSER_PROMPT in call["prompt"]]

    def assert_forecast(self, report):
        self.assertIsInstance(report, ForecastReport, repr(report))
        got = {o.option_name: o.probability for o in report.prediction.predicted_options}
        self.assertEqual(list(got), OPTIONS)
        self.assertAlmostEqual(sum(got.values()), 1.0, places=9)
        return got

    def test_final_lines_summing_to_98_5_percent_give_a_forecast(self):
        # Question 46579's case. Before the fix the question failed with
        # ExceptionGroup(ValueError) after three parser tries on one sample.
        [report] = self.forecast(final_lines(OPTIONS, SHARES_98_5))
        got = self.assert_forecast(report)
        self.assertAlmostEqual(got["Shade A"], 20 / 98.5, places=9)
        # One parser call per validation sample, each asking for the raw list.
        calls = self.parser_calls()
        self.assertEqual(len(calls), 2)
        self.assertIn("RawPredictedOptionList", calls[0]["prompt"])
        self.assertEqual(self.bot.alerts.counts(), {})

    def test_final_lines_summing_to_102_percent_give_a_forecast(self):
        [report] = self.forecast(final_lines(OPTIONS, SHARES_102))
        got = self.assert_forecast(report)
        self.assertAlmostEqual(got["Shade A"], 22 / 102, places=9)

    def test_option_names_written_differently_are_matched(self):
        [report] = self.forecast(final_lines(WRITTEN, SHARES_102))
        got = self.assert_forecast(report)
        self.assertAlmostEqual(got["Shade L"], 2 / 102, places=9)

    def test_unreadable_probabilities_give_no_forecast_and_an_alert(self):
        # L3: no default answer. Before it, the last try sent every option
        # the same probability.
        shares = [share * 0.6 for share in SHARES_98_5]  # sum 59.1%: not a forecast
        with self.assertLogs("main", level="WARNING"):
            [report] = self.forecast(final_lines(OPTIONS, shares))
        self.assertIsInstance(report, BaseException)
        # The raw list parsed first time, so one parser call per sample, for
        # each try: every try at a real forecast is made (tests/test_retries.py).
        self.assertEqual(len(self.parser_calls()), 2 * TRIES)
        counts = self.bot.alerts.counts()
        self.assertEqual(counts.get("question_failed"), 1)
        self.assertNotIn("weak_forecast", counts)

    def test_no_final_lines_give_no_forecast(self):
        with self.assertLogs("main", level="WARNING"):
            [report] = self.forecast(
                "Reference class and base rate: SYNTHETIC.\nNo final probabilities were written."
            )
        self.assertIsInstance(report, BaseException)
        self.assertNotIn("weak_forecast", self.bot.alerts.counts())

    def test_final_lines_that_give_every_option_the_same_are_not_sent(self):
        with self.assertLogs("main", level="WARNING"):
            [report] = self.forecast(final_lines(OPTIONS, [8.33] * 12))
        self.assertIsInstance(report, BaseException)
        self.assertIn("FlatAnswer", repr(report.__cause__) + repr(report))

    def test_the_other_questions_in_the_run_are_unaffected(self):
        shares = [share * 0.6 for share in SHARES_98_5]
        with self.assertLogs("main", level="WARNING"):
            reports = self.forecast(
                final_lines(OPTIONS, shares), binary(), twelve_options(), binary(104, 1004)
            )
        self.assertEqual([type(r).__name__ for r in (reports[0], reports[2])], ["BinaryReport", "BinaryReport"])
        self.assertIsInstance(reports[1], BaseException)
        # The synthetic forecaster answers 30%, 35%, 42% in turn. The first
        # question takes call 0, the unreadable one a call per try, and the
        # last question the call after those.
        last = [0.3, 0.35, 0.42][(1 + TRIES) % 3]
        self.assertEqual([reports[0].prediction, reports[2].prediction], [0.3, last])
