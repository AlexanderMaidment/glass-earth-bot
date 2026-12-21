"""
Parity's dry run (tests/parity_dry_day.py, scripts/parity_dry_run.py) on a
made-up spend log: it reads the log as the bot does, runs the bot on fakes
for a day of questions under a cap, and prints the table. No model call, no
network, no real clock.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import parity_dry_day as dry

ROOT = Path(__file__).resolve().parent.parent
OPUS = "openrouter/anthropic/claude-opus-5.5"


def made_up_log(path: Path) -> None:
    """Forecast runs on three days: 40, 8 and 10 questions, each with today's five calls."""
    calls = (
        ("researcher", "openai/gpt-6.1-terra", "0.08", None),
        ("summarizer", "openai/gpt-6-luna", "0.0003", None),
        ("forecaster", "anthropic/claude-opus-5.5", "0.04", (3000, 1300)),
        ("parser", "openai/gpt-6-luna", "0.0002", None),
        ("parser", "openai/gpt-6-luna", "0.0002", None),
    )
    with path.open("w", encoding="utf-8") as out:
        for day, questions in (("2026-12-14", 40), ("2026-12-18", 8), ("2026-12-19", 10)):
            for n in range(questions):
                for purpose, model, cost, tokens in calls:
                    line = {
                        "event": "model_call", "utc_day": day, "run_mode": "tournament", "dry_run": False,
                        "question_id": 1000 + n, "purpose": purpose, "model": model, "outcome": "ok",
                        "cost_usd": cost, "cap_basis_usd": cost,
                        "prompt_tokens": tokens[0] if tokens else 100, "completion_tokens": tokens[1] if tokens else 10,
                    }
                    out.write(json.dumps(line) + "\n")


class DryRunTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.spend = Path(folder.name) / "spend.jsonl"
        made_up_log(self.spend)

    def test_the_inputs_are_read_from_the_spend_log_as_the_bot_reads_it(self):
        inputs = dry.measure(self.spend)
        self.assertEqual((inputs.day, inputs.first_day, inputs.last_day), ("2026-12-20", "2026-12-13", "2026-12-19"))
        self.assertEqual(inputs.cost["research"], Decimal("0.08"))
        self.assertEqual(inputs.cost["parser"], Decimal("0.0002"))
        self.assertEqual(inputs.forecast_tokens, (3000, 1300))
        # 0.1207 a question is under the floor; the busiest day had 40.
        self.assertEqual((inputs.history.single_call_price_usd, inputs.history.busiest_day), (Decimal("0.15"), 40))

    def test_the_seven_days_begin_on_the_seventh_day_before_the_day_modelled(self):
        # Reading 6, as the bot reads the log: 2026-12-13 is the first of the 7 complete UTC days before 2026-12-20.
        with self.spend.open("a", encoding="utf-8") as out:
            for n in range(2):
                line = {
                    "event": "model_call", "utc_day": "2026-12-13", "run_mode": "tournament", "dry_run": False,
                    "question_id": 5000 + n, "purpose": "researcher", "model": "openai/gpt-6.1-terra", "outcome": "ok",
                    "cost_usd": "0.38", "cap_basis_usd": "0.38", "prompt_tokens": 100, "completion_tokens": 10,
                }
                out.write(json.dumps(line) + "\n")
        inputs = dry.measure(self.spend)
        self.assertEqual((inputs.day, inputs.first_day), ("2026-12-20", "2026-12-13"))
        # The 58 questions' five calls each, and the two research calls of 2026-12-13.
        self.assertEqual(inputs.calls_read, 58 * 5 + 2)
        # 58 research calls at 0.08 and 2 at 0.38: a mean of 0.09.
        self.assertEqual(inputs.cost["research"], Decimal("0.09"))

    def test_a_draw_costs_its_listed_price_at_todays_tokens_or_its_output_limit(self):
        inputs = dry.measure(self.spend)
        self.assertEqual(dry.call_cost(OPUS, 3000, 1300), Decimal("0.038"))
        self.assertEqual(dry.draw_cost(inputs, OPUS, dry.SCENARIOS[0]), Decimal("0.038"))
        # 3,000 tokens in and the draws' 16,000-token limit out, at US$4 and US$20 a million.
        self.assertEqual(dry.draw_cost(inputs, OPUS, dry.SCENARIOS[1]), Decimal("0.332"))

    def test_a_day_with_room_gives_every_question_five_draws_and_a_day_without_gives_none(self):
        inputs = dry.measure(self.spend)
        roomy = dry.run_day(inputs, spend_path=self.spend, cap="50.00", questions=3)
        self.assertEqual((roomy.five_draws, roomy.levels[parity.LEVEL_FULL], roomy.skipped, roomy.failed), (3, 3, 0, 0))
        calls, cost = roomy.per_level[parity.LEVEL_FULL]
        # Five draws with their parsing, and today's single forecast with its parsing, kept unposted.
        self.assertEqual(
            calls, {"researcher": 1, "summarizer": 1, parity.FORECASTER_PURPOSE: 15, parity.OLD_FORECAST_PURPOSE: 3}
        )
        self.assertEqual(cost, Decimal("0.0803") + 5 * Decimal("0.038") + Decimal("0.04") + 12 * Decimal("0.0002"))
        # The reserve for the 40 of the busiest day, at US$0.15 each, leaves a US$6.00 cap no room.
        tight = dry.run_day(inputs, spend_path=self.spend, cap="6.00", questions=3)
        self.assertEqual((tight.five_draws, tight.levels[parity.LEVEL_SINGLE], tight.skipped), (0, 3, 0))

    def test_the_script_prints_the_table(self):
        spec = importlib.util.spec_from_file_location("parity_dry_run_script", ROOT / "scripts" / "parity_dry_run.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(script.main(["--spend", str(self.spend), "--questions", "2", "--caps", "50.00", "--at-once", "1"]), 0)
        text = shown.getvalue()
        self.assertIn("the 7 complete UTC days before 2026-12-20", text)
        self.assertIn("anthropic/claude-opus-5.5 high", text)
        self.assertIn("A 2-question MiniBench day", text)
        # Today's bot, then parity with draws at today's tokens, then at their output limit: at US$0.33 a
        # draw the per-question cap stops each question short of five draws, and those made are aggregated.
        # Every MiniBench question at full value is high value, so the cap is the high-value one (answer 6
        # of 21 Dec 2026, evening), and the table says so.
        self.assertRegex(text, r"parity off\s+0 of 2 ")
        self.assertRegex(text, r"today's tokens\s+2 of 2 ")
        self.assertRegex(text, r"output limit\s+0 of 2 ")
        self.assertIn("per-question cap US$0.80, US$1.60 for a high-value question, which every question here is", text)

    def test_the_mixed_day_has_the_mix_asked_for_and_the_switch_changes_only_the_ranged_questions(self):
        for count, wanted in ((40, (12, 10, 18)), (60, (18, 14, 28))):
            asked = dry.mixed_questions(count)
            self.assertEqual(tuple(sum(1 for name, _ in asked if name == kind) for kind in dry.KIND_NAMES), wanted)
            self.assertEqual(len({question.id_of_question for _, question in asked}), count)
        inputs = dry.measure(self.spend)
        days = {
            on: dry.run_day(inputs, spend_path=self.spend, cap="50.00", questions=10, at_once=8, mixed=True,
                            numeric_on=on, draw_usd=Decimal("0.0228"))
            for on in (True, False)
        }
        for on, day in days.items():
            self.assertEqual((day.failed, day.skipped), (0, 0))
            ranged = dry.FIVE_PAIR if on else dry.SINGLE
            self.assertEqual(day.kinds, {"numeric": {ranged: 3}, "discrete": {ranged: 2},
                                         "yes/no and multiple choice": {dry.FIVE_PAIR: 5}})
        # Five draws more for each of the five ranged questions; their single forecast was made either way.
        self.assertEqual(days[True].spent - days[False].spent, 25 * Decimal("0.0228"))

    def test_the_script_prints_the_mixed_day(self):
        inputs = dry.measure(self.spend)
        text = dry.mixed_days(inputs, self.spend, draw_usd=Decimal("0.0228"), questions=(6,), caps=("50.00",))
        self.assertIn("a yes/no or multiple choice draw at US$0.0228", text)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2 + 2 * (len(dry.KIND_NAMES) + 1))
        # The day's spend is the whole day's, so it stands on its own line and on no type's.
        for start in (2, 2 + len(dry.KIND_NAMES) + 1):
            types, day = lines[start : start + len(dry.KIND_NAMES)], lines[start + len(dry.KIND_NAMES)]
            self.assertFalse(any("US$" in line for line in types))
            self.assertRegex(day, r"the whole day's spend \(c\): US\$\d+\.\d\d, US\$\d+\.\d\d with the switch off")

    def test_a_numeric_draw_and_a_reask_have_costs_of_their_own(self):
        inputs = dry.measure(self.spend)

        def day(**given: str) -> dry.DayResult:
            return dry.run_day(inputs, spend_path=self.spend, cap="50.00", questions=10, mixed=True, numeric_on=True,
                               draw_usd=Decimal("0.02"), **{name: Decimal(value) for name, value in given.items()})

        plain = day()
        dearer = day(numeric_draw_usd="0.03")
        # Five ranged questions, 25 draws, a cent more each; the yes/no and multiple choice draws cost what they did.
        self.assertEqual(dearer.spent - plain.spent, 25 * Decimal("0.01"))
        self.assertEqual((plain.numeric_draws, plain.reasks_due, plain.reasks), (25, 0, 0))
        asked = day(numeric_draw_usd="0.03", reask_usd="0.05", reask_share="0.2")
        self.assertEqual((asked.numeric_draws, asked.reasks_due), (25, 5))
        # One question at a time, but its draws run side by side: a re-ask is made where its worst case has room.
        self.assertTrue(0 < asked.reasks <= 5, asked.reasks)
        self.assertEqual(asked.spent - dearer.spent, asked.reasks * Decimal("0.05"))
        # A fault in the lines leaves the first answer usable, so every draw is read whether or not it was asked again.
        self.assertEqual(asked.kinds, plain.kinds)
        for share in ("-0.1", "1.1"):
            with self.assertRaisesRegex(ValueError, "share"):
                day(reask_share=share)

    def test_the_script_takes_the_mixed_days_costs(self):
        spec = importlib.util.spec_from_file_location("parity_dry_run_script", ROOT / "scripts" / "parity_dry_run.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        given = ["--mixed", "0.02", "--numeric-draw", "0.03", "--reask", "0.05", "--reask-share", "0.2"]
        with mock.patch.object(dry, "mixed_days", return_value="SYNTHETIC table") as made, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(script.main(["--spend", str(self.spend), *given]), 0)
        self.assertEqual(
            made.call_args.kwargs,
            {"draw_usd": Decimal("0.02"), "numeric_draw_usd": Decimal("0.03"), "reask_usd": Decimal("0.05"),
             "reask_share": Decimal("0.2")},
        )

    def test_every_question_of_the_dry_day_has_the_high_value_cap(self):
        inputs = dry.measure(self.spend)
        day = dry.run_day(inputs, spend_path=self.spend, cap="50.00", questions=2, scenario=dry.SCENARIOS[1])
        as_before = dry.run_day(inputs, spend_path=self.spend, cap="50.00", questions=2, scenario=dry.SCENARIOS[1],
                                high_value_max_usd="0.80")
        # (c) At US$0.33 a draw the 1.60 cap leaves room for four draws (three calls each, with their
        # parsing) and the unposted single forecast, where 0.80 left two draws and no single forecast.
        self.assertEqual((day.five_draws, as_before.five_draws), (0, 0))
        calls = [found.per_level[parity.LEVEL_FULL][0] for found in (day, as_before)]
        self.assertEqual([c[parity.FORECASTER_PURPOSE] for c in calls], [12, 6])
        self.assertEqual([c[parity.OLD_FORECAST_PURPOSE] for c in calls], [3, 0])
