"""
The code reader (plain_reading.py, GLASS_EARTH_CODE_READER): a yes/no or
multiple choice answer's last lines are read by plain code first, and the
paid parser reads the answer only when code cannot.

Why: in the lab's runs of December 2026 the paid parser failed on 6 of 230
draws, where code that reads only the last lines failed on 0 of 193
(measured, glass-earth-lab). Off unless set, so a run with the setting unset
makes the calls it always made.
Everything here is SYNTHETIC; nothing reaches the network.
"""

import unittest
from pathlib import Path

# First: no .env, no network, the fakes installed (tests/support.py).
from support import OfflineTestCase  # isort: skip  # noqa: F401

import main
from option_parsing import option_list_from_raw
from plain_reading import (
    CODE_READER_ENV,
    NotRead,
    code_reader_from_env,
    code_reader_text,
    final_options,
    final_probability,
)
from season import SeasonSettingError
from test_parity_off import choice_post
from test_second_lab import RunCase

PARSER_PROMPT = "You are a data analyst helping to convert text into structured data"
HEAD = "Reference class and base rate: SYNTHETIC.\nBase rate: 40%\nCurrent evidence: SYNTHETIC.\n"
SHADES = ["SYNTHETIC Amber", "SYNTHETIC Blue", "SYNTHETIC Coral"]


def shares(raw):
    return {item.option_name: item.probability for item in raw.predicted_options}


class TheLastLineOfAYesNoAnswer(unittest.TestCase):
    def test_the_last_line_is_read_and_a_base_rate_above_it_is_not(self):
        self.assertAlmostEqual(final_probability(HEAD + "Probability: 63%"), 0.63)
        self.assertAlmostEqual(final_probability(HEAD + "Probability: 40%\nmore\nProbability: 7.5%"), 0.075)

    def test_bold_quotes_a_full_stop_and_a_closing_fence_are_fine(self):
        for last in ("**Probability: 63%**", '"Probability: 63%"', "Probability: 63%.", "probability:63 %",
                     "Probability: **63%**", "Probability: 63%\n```\n", "Probability: 63%\n\n  \n"):
            with self.subTest(last):
                self.assertAlmostEqual(final_probability(HEAD + last), 0.63)

    def test_anything_else_is_left_to_the_parser(self):
        for last in ("", "   ", "Probability: 63", "Probability: about 63%", "Probability: 63% or so",
                     "My probability: 63%", "Probability: 63%\nThat is my answer.", "Probability: 163%",
                     "Probability: -5%", "Probability: 60-65%", "63%", "Probability: sixty%"):
            with self.subTest(last), self.assertRaises(NotRead):
                final_probability(HEAD + last if last.strip() else last)

    def test_zero_and_a_hundred_are_read_and_the_guardrail_holds_them(self):
        self.assertEqual(final_probability("Probability: 0%"), 0.0)
        self.assertEqual(final_probability("Probability: 100%"), 1.0)
        held = main.guard_binary(final_probability("Probability: 100%"))
        self.assertEqual(held, main.guard_binary(1.0))
        self.assertLess(held, 1.0)


class TheLastLinesOfAMultipleChoiceAnswer(unittest.TestCase):
    def test_one_line_an_option_is_read_in_the_options_order(self):
        text = HEAD + "SYNTHETIC Amber: 30%\n" + "SYNTHETIC Blue: 50%\nSYNTHETIC Coral: 20%"
        self.assertEqual(shares(final_options(text, SHADES)), dict(zip(SHADES, [0.3, 0.5, 0.2])))
        swapped = HEAD + "SYNTHETIC Coral: 20%\nSYNTHETIC Amber: 30%\nSYNTHETIC Blue: 50%"
        raw = final_options(swapped, SHADES)
        self.assertEqual([item.option_name for item in raw.predicted_options], SHADES)
        self.assertEqual(shares(raw), dict(zip(SHADES, [0.3, 0.5, 0.2])))

    def test_base_rates_above_the_last_lines_are_not_read(self):
        rates = "SYNTHETIC Amber: 34%\nSYNTHETIC Blue: 33%\nSYNTHETIC Coral: 33%\nNow the evidence.\n"
        text = rates + "SYNTHETIC Amber: 10%\nSYNTHETIC Blue: 70%\nSYNTHETIC Coral: 20%"
        self.assertEqual(shares(final_options(text, SHADES)), dict(zip(SHADES, [0.1, 0.7, 0.2])))

    def test_bullets_bold_a_leading_option_and_fractions_are_fine(self):
        for lines, want in (
            ("- SYNTHETIC Amber: 30%\n- SYNTHETIC Blue: 50%\n- SYNTHETIC Coral: 20%", [0.3, 0.5, 0.2]),
            ("**SYNTHETIC Amber**: 30%\n**SYNTHETIC Blue**: 50%\n**SYNTHETIC Coral**: 20%", [0.3, 0.5, 0.2]),
            ("Option SYNTHETIC Amber: 30%\nOption SYNTHETIC Blue: 50%\nOption SYNTHETIC Coral: 20%", [0.3, 0.5, 0.2]),
            ("SYNTHETIC Amber: 0.3\nSYNTHETIC Blue: 0.5\nSYNTHETIC Coral: 0.2", [0.3, 0.5, 0.2]),
            ("synthetic amber: 30%\nsynthetic blue: 50%\nsynthetic coral: 20%\n```", [0.3, 0.5, 0.2]),
        ):
            with self.subTest(lines):
                got = shares(final_options(HEAD + lines, SHADES))
                for name, value in zip(SHADES, want):
                    self.assertAlmostEqual(got[name], value)

    def test_labels_in_place_of_names_are_read_by_place(self):
        text = HEAD + "Option_A: 30%\nOption_B: 50%\nOption_C: 20%"
        self.assertEqual(shares(final_options(text, SHADES)), dict(zip(SHADES, [0.3, 0.5, 0.2])))
        with self.assertRaises(NotRead):  # a fourth label above: more labels than options
            final_options(HEAD + "Option_A: 10%\nOption_B: 30%\nOption_C: 40%\nOption_D: 20%", SHADES)

    def test_anything_else_is_left_to_the_parser(self):
        for lines in (
            "",
            "SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 70%",  # one option missing
            "SYNTHETIC Amber: 30%\nSYNTHETIC Amber: 50%\nSYNTHETIC Coral: 20%",  # one named twice
            "SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 50%\nSYNTHETIC Green: 20%",  # a name that is no option
            "SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 0.5\nSYNTHETIC Coral: 20%",  # % on some lines only
            "SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 50%\nSYNTHETIC Coral: 20%\nThose are my numbers.",
            "SYNTHETIC Amber: about 30%\nSYNTHETIC Blue: 50%\nSYNTHETIC Coral: 20%",
            "Amber 30%, Blue 50%, Coral 20%",
        ):
            with self.subTest(lines), self.assertRaises(NotRead):
                final_options(HEAD + lines if lines else lines, SHADES)

    def test_what_code_reads_gets_the_bots_own_checks(self):
        # A sum of 98% is rescaled and a sum of 60% is refused, as for the parser's readings.
        close = final_options("SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 48%\nSYNTHETIC Coral: 20%", SHADES)
        self.assertAlmostEqual(sum(o.probability for o in option_list_from_raw(SHADES, close).predicted_options), 1.0)
        far = final_options("SYNTHETIC Amber: 30%\nSYNTHETIC Blue: 10%\nSYNTHETIC Coral: 20%", SHADES)
        with self.assertRaises(ValueError):
            option_list_from_raw(SHADES, far)


class TheSetting(unittest.TestCase):
    def test_off_unless_true(self):
        for raw, want in ((None, False), ("", False), ("  ", False), ("false", False), ("True", True), (" true ", True)):
            with self.subTest(raw):
                self.assertIs(code_reader_from_env(raw if raw is not None else ""), want)
        with self.assertRaises(SeasonSettingError):
            code_reader_from_env("yes")
        self.assertIn(CODE_READER_ENV, code_reader_text(True))
        self.assertIn("off", code_reader_text(False))


class InARun(RunCase):
    """main.py as the tournament workflow runs it, on one SYNTHETIC question."""

    def parser_calls(self):
        return [call for call in self.models.calls if PARSER_PROMPT in call["prompt"]]

    def test_off_by_default_the_parser_reads_the_answer_as_before(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertNotIn("Code reader", console)
        self.assertEqual(len(self.parser_calls()), main.GlassEarthBot._structure_output_validation_samples)
        [forecast] = self.metaculus.forecasts()
        self.assertAlmostEqual(forecast["probability_yes"], 0.30)

    def test_on_a_yes_no_answer_is_read_with_no_parser_call(self):
        self.set_env(GLASS_EARTH_CODE_READER="true")
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Code reader: on (GLASS_EARTH_CODE_READER)", console)
        self.assertEqual(self.parser_calls(), [])
        self.assertEqual(len(self.models.forecast_calls), 1)
        [forecast] = self.metaculus.forecasts()
        self.assertAlmostEqual(forecast["probability_yes"], 0.30)

    def test_on_the_same_forecast_is_sent_as_with_it_off(self):
        self.run_main()
        [off] = self.metaculus.forecasts()
        self.tearDown()
        self.setUp()
        self.set_env(GLASS_EARTH_CODE_READER="true")
        self.run_main()
        [on] = self.metaculus.forecasts()
        self.assertEqual(on["probability_yes"], off["probability_yes"])

    def test_on_an_answer_code_cannot_read_goes_to_the_parser(self):
        self.set_env(GLASS_EARTH_CODE_READER="true")
        self.models.forecast_answer = lambda model, prompt, n: HEAD + "Probability: 30%\nThat is my answer."
        _, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.parser_calls()), main.GlassEarthBot._structure_output_validation_samples)
        self.assertEqual(len(self.models.forecast_calls), 1)
        [forecast] = self.metaculus.forecasts()
        self.assertAlmostEqual(forecast["probability_yes"], 0.30)

    def test_on_a_multiple_choice_answer_is_read_with_no_parser_call(self):
        self.set_env(GLASS_EARTH_CODE_READER="true")
        self.metaculus.posts_page = {"next": None, "previous": None, "results": [choice_post(1)]}
        _, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.parser_calls(), [])
        [forecast] = self.metaculus.forecasts()
        values = forecast["probability_yes_per_category"]
        self.assertAlmostEqual(sum(values.values()), 1.0, places=6)
        self.assertEqual(max(values, key=values.get), list(values)[0])  # SYNTHETIC answer: 50, 30, 20

    def test_a_setting_the_bot_cannot_use_stops_the_run(self):
        self.set_env(GLASS_EARTH_CODE_READER="yes")
        _, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_CODE_READER"))
        self.assertEqual(self.models.calls, [])

    def test_the_workflow_passes_the_switch(self):
        workflow = Path(main.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        self.assertIn("GLASS_EARTH_CODE_READER: ${{ vars.GLASS_EARTH_CODE_READER }}", workflow.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
