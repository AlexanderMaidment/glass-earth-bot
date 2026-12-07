"""
A forecast that fails after its research is paid for is tried again on the
same research, inside the same attempt at the question (main.py,
_make_prediction_with): the model errors, returns nothing, or writes an
answer that cannot be read. Each failed try is an alert. All questions,
answers and costs are SYNTHETIC; nothing reaches the network.
"""

import asyncio
from decimal import Decimal
from unittest import mock

import main
from spend import SpendCapReached
from support import OfflineTestCase, SyntheticModels
from test_bot_basics import binary, multiple_choice

OPUS = "openrouter/anthropic/claude-opus-5.5"
RESEARCH = "openrouter/openai/gpt-6.1-terra:online"
NO_ANSWER = "Reference class and base rate: SYNTHETIC.\nThe SYNTHETIC forecaster forgot its final line."


class RetryTests(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.bot = self.make_bot(publish=False, skip=False)

    def forecast(self, question):
        (report,) = asyncio.run(self.bot.forecast_questions([question], return_exceptions=True))
        return report

    def answers(self, *early):
        """The forecaster gives these answers first (an exception is raised), then its usual ones."""

        def answer(model, prompt, n):
            if n < len(early):
                if isinstance(early[n], BaseException):
                    raise early[n]
                return early[n]
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer

    def calls_to(self, model):
        return [call for call in self.models.calls if call["model"] == model]

    def test_a_usual_question_makes_one_forecast_call_and_no_alert(self):
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(len(self.models.forecast_calls), 1)
        self.assertEqual(self.bot.alerts.counts(), {})

    def test_an_answer_that_cannot_be_read_is_tried_again_on_the_same_research(self):
        self.answers(NO_ANSWER)
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(report.prediction, 0.35)
        # One research call; two forecasts, both given the same research.
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)
        self.assertEqual(len(self.models.forecast_calls), 2)
        research = "SYNTHETIC research: nothing decisive has happened yet."
        for call in self.models.forecast_calls:
            self.assertIn(research, call["prompt"])
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})
        (alert,) = self.bot.alerts.alerts
        self.assertEqual(alert.level, "warning")
        self.assertEqual(alert.question_id, 1001)
        self.assertIn("try 1 of", alert.detail)
        self.assertIn("anthropic/claude-opus-5.5", alert.detail)
        self.assertIn("the research is reused", alert.detail)
        self.assertNotIn("SYNTHETIC", alert.detail)

    def test_no_text_from_the_forecaster_is_a_failure_and_is_tried_again(self):
        self.answers("   ")
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})

    def test_a_model_error_is_tried_again(self):
        # The model call itself is tried twice (allowed_tries); both fail,
        # so the first try at the forecast fails and the second succeeds.
        self.answers(RuntimeError("SYNTHETIC outage"), RuntimeError("SYNTHETIC outage"))
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})
        self.assertNotIn("SYNTHETIC", self.bot.alerts.alerts[0].detail)

    def test_every_try_failing_fails_the_question_with_both_alerts(self):
        self.models.forecast_answer = lambda model, prompt, n: NO_ANSWER
        report = self.forecast(binary())
        self.assertIsInstance(report, BaseException)
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)
        self.assertEqual(len(self.models.forecast_calls), len(self.bot._forecast_steps()))
        counts = self.bot.alerts.counts()
        self.assertEqual(counts["question_failed"], 1)
        self.assertEqual(counts["retry_used"], len(self.bot._forecast_steps()) - 1)

    def test_the_daily_caps_refusal_is_never_retried(self):
        refusal = SpendCapReached("SYNTHETIC: the cap has no room")
        wrapped = RuntimeError("SYNTHETIC wrapper")
        wrapped.__cause__ = refusal
        for error in (refusal, wrapped):
            with self.subTest(error=type(error).__name__):
                bot = self.make_bot(publish=False, skip=False)
                with mock.patch.object(bot, "_make_prediction", side_effect=error) as made:
                    with self.assertRaises(RuntimeError):
                        asyncio.run(bot._make_prediction_with(1, binary(), "SYNTHETIC research"))
                self.assertEqual(made.call_count, 1)
                self.assertEqual(bot.alerts.counts(), {})

    def test_multiple_choice_tries_again_before_it_forecasts_every_option_equally(self):
        self.answers(NO_ANSWER)
        report = self.forecast(multiple_choice())
        self.assertNotIsInstance(report, BaseException)
        probabilities = [o.probability for o in report.prediction.predicted_options]
        self.assertNotEqual(len(set(round(p, 6) for p in probabilities)), 1, "a real forecast, not every option equal")
        self.assertNotIn(main.EQUAL_OPTIONS_NOTE, report.explanation)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})

    def test_equal_options_are_the_last_resort_and_an_error_alert(self):
        self.models.forecast_answer = lambda model, prompt, n: NO_ANSWER
        report = self.forecast(multiple_choice())
        self.assertNotIsInstance(report, BaseException)
        probabilities = [o.probability for o in report.prediction.predicted_options]
        self.assertEqual(len(set(round(p, 6) for p in probabilities)), 1)
        self.assertIn(main.EQUAL_OPTIONS_NOTE, report.explanation)
        counts = self.bot.alerts.counts()
        self.assertEqual(counts["weak_forecast"], 1)
        self.assertEqual(counts["retry_used"], len(self.bot._forecast_steps()) - 1)
        weak = [a for a in self.bot.alerts.alerts if a.kind == "weak_forecast"][0]
        self.assertEqual(weak.level, "error")
        self.assertNotIn("SYNTHETIC", weak.detail)
        # Alerts are public. With the question, this one would say what was
        # forecast on an open question, so it names none and no forecast.
        self.assertIsNone(weak.question_id)
        self.assertIsNone(weak.url)
        for word in ("equal", "option", "1001", "1002", "1003"):
            self.assertNotIn(word, weak.detail + weak.title)

    def test_a_run_well_past_its_budget_makes_no_further_try(self):
        from run_budget import RETRY_GRACE_MINUTES, RunBudget

        now = [0.0]
        self.bot.run_budget = RunBudget(30, clock=lambda: now[0])

        def answer(model, prompt, n):
            # SYNTHETIC: the model hung, and the run is now well past its budget.
            now[0] = (30 + RETRY_GRACE_MINUTES) * 60
            return NO_ANSWER

        self.models.forecast_answer = answer
        report = self.forecast(binary())
        self.assertIsInstance(report, BaseException)
        self.assertEqual(len(self.models.forecast_calls), 1, "no second try and no fallback forecaster")
        counts = self.bot.alerts.counts()
        self.assertEqual(counts.get("retry_used", 0), 0)
        self.assertEqual(counts.get("fallback_forecaster", 0), 0)
        self.assertEqual(counts["question_failed"], 1)

    def test_a_run_inside_its_grace_still_tries_again(self):
        from run_budget import RETRY_GRACE_MINUTES, RunBudget

        now = [0.0]
        self.bot.run_budget = RunBudget(30, clock=lambda: now[0])

        def answer(model, prompt, n):
            now[0] = (30 + RETRY_GRACE_MINUTES) * 60 - 1
            return NO_ANSWER if n == 0 else SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})

    def test_retries_do_not_change_what_a_question_may_spend(self):
        # The worst case that the cap check and the allowance past the cap
        # use counts one try per forecast, however many tries a forecast gets.
        question = binary()
        usual = self.bot._worst_case_question_cost(question, OPUS)
        self.assertIsInstance(usual, Decimal)
        with mock.patch.object(main, "MAIN_FORECAST_ATTEMPTS", 5):
            self.assertGreaterEqual(len(self.bot._forecast_steps()), 5)
            self.assertEqual(self.bot._worst_case_question_cost(question, OPUS), usual)
        with mock.patch.object(main, "MAIN_FORECAST_ATTEMPTS", 1):
            self.assertEqual(self.bot._worst_case_question_cost(question, OPUS), usual)

    def test_a_retry_the_cap_has_no_room_for_is_refused_not_forced(self):
        # The cap is the question's worst case, and the first Opus forecast
        # (SYNTHETIC cost) uses all of it but ten cents. A second forecast
        # could cost more than is left, so the meter refuses it and the
        # question fails, as it would have before.
        self.models.forecast_answer = lambda model, prompt, n: NO_ANSWER
        question = binary()
        worst_case = self.bot._worst_case_question_cost(question, OPUS)
        self.models.cost_by_model = {
            RESEARCH: "0.039",
            OPUS: str(worst_case - Decimal("0.10")),
            "openrouter/openai/gpt-6-luna": "0.0004",
        }
        bot = self.make_bot(
            publish=False,
            skip=False,
            meter=self.make_meter(cap=str(worst_case), reserve="0.00", dry_run=True),
            question_reservation_usd=worst_case,
        )
        (report,) = asyncio.run(bot.forecast_questions([question], return_exceptions=True))
        self.assertIsInstance(report, BaseException)
        self.assertLessEqual(bot.meter.spent_today, worst_case)
        # The meter did refuse a call, and no try came after the refusal.
        events = [r["event"] for r in self.read_jsonl("forecasts/spend.jsonl")]
        self.assertIn("call_refused", events)
        self.assertEqual(events[-1], "call_refused", events)
