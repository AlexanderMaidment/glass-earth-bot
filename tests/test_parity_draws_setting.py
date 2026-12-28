"""
Parity's two settings of 28 Dec 2026 (parity.py): GLASS_EARTH_PARITY_DRAWS, five draws a question or three, and
GLASS_EARTH_PARITY_OLD_FORECAST, whether today's single forecast is made unposted beside them. Fakes and a virtual
clock only: no model, no network, no real waiting.

With neither set, nothing changes. tests/test_parity_off.py and NumericOffTests (tests/test_parity_numeric.py) hold
that against goldens recorded before either existed; SameAsUnsetTests here holds the defaults, written out, against
the same goldens.
"""

from __future__ import annotations

import contextlib
import io
from decimal import Decimal
from typing import Any

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import run_log
import test_parity_off as off
from parity_fakes import UNREADABLE, ParityTestCase, binary, choice, history_lines, numeric_q, shares, write_history, yes
from support import OfflineTestCase
from test_parity_numeric import COSTS, GOOD, SINGLE, NumericCase, NumericOffTests

DRAWS, OLD = "GLASS_EARTH_PARITY_DRAWS", "GLASS_EARTH_PARITY_OLD_FORECAST"
ON = {parity.PARITY_ENV: "true"}
D = Decimal


class SettingTests(OfflineTestCase):
    def test_unset_is_five_draws_and_the_old_forecast(self):
        for raw in (None, "", "  "):
            env = ON if raw is None else {**ON, DRAWS: raw, OLD: raw}
            found = parity.settings_from_env(env)
            self.assertEqual((found.draws, found.old_forecast), (5, True), raw)
            self.assertEqual(found, parity.ParitySettings(on=True))

    def test_the_values_they_take(self):
        for raw, wanted in (("3", 3), (" 3 ", 3), ("5", 5)):
            self.assertEqual(parity.settings_from_env({**ON, DRAWS: raw}).draws, wanted, raw)
        for raw, wanted in (("false", False), (" FALSE ", False), ("true", True), ("True", True)):
            self.assertIs(parity.settings_from_env({**ON, OLD: raw}).old_forecast, wanted, raw)

    def test_each_is_its_own_setting(self):
        three = parity.settings_from_env({**ON, DRAWS: "3"})
        self.assertEqual((three.draws, three.old_forecast), (3, True))
        no_old = parity.settings_from_env({**ON, OLD: "false"})
        self.assertEqual((no_old.draws, no_old.old_forecast), (5, False))

    def test_any_other_value_is_refused(self):
        for name, values in ((DRAWS, ("4", "1", "0", "-3", "3.0", "three", "true", "35", "³", "٣")),
                             (OLD, ("0", "no", "off", "3"))):
            for raw in values:
                with self.subTest(name=name, raw=raw), self.assertRaises(parity.ParitySettingError):
                    parity.settings_from_env({**ON, name: raw})

    def test_with_parity_off_neither_is_read(self):
        self.assertEqual(parity.settings_from_env({DRAWS: "nonsense", OLD: "nonsense"}), parity.ParitySettings())

    def test_a_bad_value_stops_the_run_before_anything_is_fetched_or_spent(self):
        import main

        for name in (DRAWS, OLD):
            with self.subTest(name=name):
                self.set_env(GLASS_EARTH_PARITY="true", OPENROUTER_API_KEY="sk-or-synthetic-key", **{name: "4"})
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
                    main.run(["--mode", "test_questions", "--dry-run"])
                self.assertIn(name, str(stop.exception))
                self.assertEqual((self.models.calls, self.metaculus.gets), ([], []))
                self.set_env(**{name: ""})

    def test_the_run_says_what_is_set(self):
        both = parity.settings_from_env({**ON, DRAWS: "3", OLD: "false", parity.NUMERIC_ENV: "true"})
        self.assertIn("gets 3 forecasts", both.describe())
        self.assertIn("Today's single forecast is not made beside them", both.describe())
        self.assertNotIn("plus today's single forecast", both.describe())
        self.assertIn("gets 3 forecasts", both.describe_numeric())
        unset = parity.settings_from_env(ON).describe()
        self.assertIn("gets 5 forecasts", unset)
        self.assertTrue(unset.endswith("a high-value one (GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD), plus today's "
                                       "single forecast, unposted."))

    def test_the_tournament_workflow_passes_both(self):
        text = (support.REPO / ".github" / "workflows" / "run_bot_on_tournament.yaml").read_text(encoding="utf-8")
        for name in (DRAWS, OLD):
            self.assertIn(f"{name}: ${{{{ vars.{name} }}}}", text)


class PlanLevelTests(OfflineTestCase):
    """Draws at US$0.20 and the old forecast at US$0.10, in worst cases."""

    def levels(self, **wanted: Any) -> list[tuple[str, int, bool, Decimal]]:
        found = []
        for room in ("9", "1.10", "1.09", "1.00", "0.99", "0.70", "0.69", "0.60", "0.59"):
            plan = parity.choose_plan(
                room=D(room), draw_worst=D("0.20"), old_worst=D("0.10"), max_usd=D("5"), **wanted
            )
            step = (plan.level, plan.draws, plan.old_forecast, plan.extra_usd)
            if not found or found[-1] != step:
                found.append(step)
        return found

    def test_five_and_the_old_forecast_is_the_default(self):
        wanted = [("five_and_old", 5, True, D("1.10")), ("five", 5, False, D("1.00")),
                  ("three", 3, False, D("0.60")), ("single", 0, False, D("0"))]
        self.assertEqual(self.levels(), wanted)
        self.assertEqual(self.levels(draws_wanted=5, old_wanted=True), wanted)

    def test_five_without_it(self):
        self.assertEqual(self.levels(old_wanted=False), [
            ("five", 5, False, D("1.00")), ("three", 3, False, D("0.60")), ("single", 0, False, D("0"))])

    def test_three_with_it(self):
        self.assertEqual(self.levels(draws_wanted=3), [
            ("three_and_old", 3, True, D("0.70")), ("three", 3, False, D("0.60")), ("single", 0, False, D("0"))])

    def test_three_without_it(self):
        self.assertEqual(self.levels(draws_wanted=3, old_wanted=False), [
            ("three", 3, False, D("0.60")), ("single", 0, False, D("0"))])

    def test_the_most_a_setting_allows_is_not_put_down_to_the_reserve(self):
        for draws in (5, 3):
            for old in (True, False):
                plan = parity.choose_plan(room=D("9"), draw_worst=D("0.20"), old_worst=D("0.10"), max_usd=D("5"),
                                          draws_wanted=draws, old_wanted=old)
                self.assertEqual(plan.why, "room above the reserve")


class QuestionTests(ParityTestCase):
    """A yes/no and a multiple choice question through the whole path."""

    def setUp(self):
        super().setUp()
        self.fakes.costs = dict(COSTS)
        self.fakes.draw_answers = {1: yes(10), 2: yes(50), 3: yes(30), 4: yes(80), 5: yes(90)}
        self.fakes.single_answer = yes(64)

    def one(self, question: Any = None, *, draws: str = "", old: str = "", **kwargs: Any):
        self.set_env(**{DRAWS: draws, OLD: old})
        kwargs.setdefault("max_usd", "5.00")
        question = question or binary(1)
        with contextlib.redirect_stdout(io.StringIO()):
            [report] = self.forecast(self.parity_bot(**kwargs), [question])
        self.assertNotIsInstance(report, BaseException, repr(report))
        return report, self.notes()[question.id_of_question]

    def made(self) -> tuple[int, int]:
        """The draws and the single forecasts asked for."""
        return len(self.fakes.of("draw")), len(self.fakes.of("forecast"))

    def test_the_four_combinations_make_what_they_say(self):
        for draws, old, calls, level, posted in (
            ("", "", (5, 1), "five_and_old", 0.5),
            ("", "false", (5, 0), "five", 0.5),
            ("3", "", (3, 1), "three_and_old", 0.3),
            ("3", "false", (3, 0), "three", 0.3),
        ):
            with self.subTest(draws=draws, old=old):
                case = QuestionTests("runTest")
                case.setUp()
                try:
                    report, note = case.one(draws=draws, old=old)
                    self.assertEqual(case.made(), calls)
                    self.assertEqual((note["level"], note["draws_read"], note["plan"]["draws"]),
                                     (level, calls[0], calls[0]))
                    self.assertEqual((note["posted"]["source"], report.prediction), ("draws", posted))
                    self.assertEqual(note["old"]["made"], bool(calls[1]))
                    booked = case.calls_by_purpose()
                    self.assertIn(parity.FORECASTER_PURPOSE, booked)
                    self.assertEqual(parity.OLD_FORECAST_PURPOSE in booked, bool(calls[1]))
                finally:
                    case.tearDown()
                    case.doCleanups()

    def test_the_note_says_the_old_forecast_was_switched_off(self):
        _, note = self.one(old="false")
        self.assertEqual(note["old"], {"made": False, "why": "switched off (GLASS_EARTH_PARITY_OLD_FORECAST)"})
        self.assertEqual(D(note["cost_usd"][parity.OLD_FORECAST_PURPOSE]), D("0"))

    def test_three_draws_of_a_multiple_choice_question(self):
        self.fakes.draw_answers = {1: shares(20, 30, 50), 2: shares(30, 30, 40), 3: shares(40, 30, 30)}
        report, note = self.one(choice(1), draws="3", old="false")
        self.assertEqual(self.made(), (3, 0))
        got = [option.probability for option in report.prediction.predicted_options]
        for value, wanted in zip(got, (0.3, 0.3, 0.4), strict=True):
            self.assertAlmostEqual(value, wanted, places=6)

    def test_three_draws_with_one_unreadable_gets_the_one_retry(self):
        self.fakes.draw_answers = {1: yes(10), 2: UNREADABLE, 3: yes(30), 4: yes(50)}
        report, note = self.one(draws="3", old="false")
        self.assertEqual(self.made(), (4, 0))
        self.assertEqual((note["retried"], note["draws_read"], report.prediction), (True, 3, 0.3))

    def test_when_the_draws_do_not_stand_todays_single_call_is_posted_with_the_old_forecast_off(self):
        # The switch stops the unposted forecast only. A question is never skipped.
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 60)}
        for draws in ("", "3"):
            with self.subTest(draws=draws):
                case = QuestionTests("runTest")
                case.setUp()
                try:
                    case.fakes.draw_answers = {n: UNREADABLE for n in range(1, 60)}
                    report, note = case.one(draws=draws, old="false")
                    self.assertEqual(case.made()[1], 1)
                    self.assertEqual((note["posted"]["source"], report.prediction), ("single call", 0.64))
                    self.assertEqual(note["old"]["why"], "the posted forecast is today's single call")
                finally:
                    case.tearDown()
                    case.doCleanups()

    def test_the_comment_counts_the_draws_made(self):
        self.one(draws="3", old="false")
        [line] = self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        self.assertIn("3", line["combined_by"])
        self.assertNotIn("5 draws", line["combined_by"])

    def test_the_runs_line_counts_against_the_three_asked_for(self):
        def lines(question: Any) -> list[str]:
            with self.assertLogs("run_log", level="INFO") as logs:
                run_log.note("SYNTHETIC line, so that the log is never empty")
                self.one(question, draws="3", old="false") if question.id_of_question < 95000 else self.forecast(
                    self.parity_bot(max_usd="5.00"), [question])
            return [r.getMessage() for r in logs.records if r.getMessage().startswith("Parity: question")]

        self.assertEqual(lines(binary(1)), [])
        [kept] = lines(numeric_q(1))
        self.assertIn(": 0 of 3 draws read: its type keeps today's path", kept)
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 60)}
        [none] = lines(binary(2))
        self.assertIn(": 0 of 3 draws read: 6 failed", none)
        self.assertTrue(none.endswith("posted: today's single call"), none)

    def test_three_read_of_three_wanted_is_not_reported_as_fewer(self):
        plan = parity.choose_plan(room=D("9"), draw_worst=D("0.2"), old_worst=D("0.1"), max_usd=D("5"), draws_wanted=3)
        run = parity.DrawRun(draws=[parity.DrawResult(n, "ok", None, None) for n in (1, 2, 3)])
        self.assertIsNone(parity.why_fewer_draws(plan, run, 3))
        self.assertTrue(parity.why_fewer_draws(plan, run).startswith("3 of 5 draws read"))
        run = parity.DrawRun(draws=[parity.DrawResult(1, "ok", None, None), parity.DrawResult(2, "failed", "X")])
        self.assertTrue(parity.why_fewer_draws(plan, run, 3).startswith("1 of 3 draws read: 1 failed (1 X)"))


class NumericQuestionTests(NumericCase):
    def test_three_draws_and_no_old_forecast(self):
        self.set_env(**{DRAWS: "3", OLD: "false"})
        _, posted, _, record = self.one(max_usd="5.00")
        note = record["parity"]
        self.assertEqual((note["level"], note["draws_read"], note["posted"]["source"]), ("three", 3, "draws"))
        self.assertEqual((len(self.fakes.of("draw")), len(self.fakes.of("forecast"))), (3, 0))
        self.assert_site_takes(posted, numeric_q(1))
        self.assertEqual(note["old"]["why"], "switched off (GLASS_EARTH_PARITY_OLD_FORECAST)")

    def test_with_the_old_forecast_off_draws_that_do_not_stand_leave_todays_forecast(self):
        self.set_env(**{DRAWS: "3", OLD: "false"})
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 60)}
        _, posted, _, record = self.one(max_usd="5.00")
        self.assertEqual(record["parity"]["posted"]["source"], "single call")
        self.assertEqual(len(self.fakes.of("forecast")), 1)
        self.assertEqual(posted, self.todays_cdf())


class ReserveTests(OfflineTestCase):
    def test_a_day_with_no_old_forecasts_still_counts_its_questions_and_prices_at_the_floor(self):
        # With no single forecast booked there is no single-call price to read, so the floor stands.
        write_history(history_lines("2026-12-20", 4, "0.30", purpose=parity.FORECASTER_PURPOSE))
        found = parity.read_history([support.Path("forecasts/spend.jsonl")], "2026-12-21")
        self.assertEqual((found.busiest_day, found.priced_questions), (4, 0))
        self.assertEqual(found.single_call_price_usd, parity.SINGLE_CALL_FLOOR_USD)


class SameAsUnsetTests(NumericOffTests):
    """The defaults written out, against the goldens recorded before the settings existed."""

    def live(self, **settings: str) -> dict[str, Any]:
        return super().live(**{DRAWS: "5", OLD: "true"}, **settings)


# The parent's four scenarios are enough: its false-or-blank test is about another switch.
setattr(SameAsUnsetTests, "test_false_or_blank_is_off", None)
del NumericCase, NumericOffTests, off, GOOD, SINGLE  # so that unittest does not run their tests here again


if __name__ == "__main__":
    import unittest

    unittest.main()
