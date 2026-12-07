"""
What calls that fail may take from the daily cap (spend.py,
FAILED_CALL_SHARE), and what a lost line of the spend log counts as.

A call that fails reports no cost, so it is booked at its worst case. Before
this, an outage of the main model booked the whole cap away on calls that
most likely cost nothing, and the questions after it were skipped. Now, once
failed calls have booked a quarter of the cap, a model whose last call failed
is rested: a call to it is refused before it is made and books nothing. It
gets one call an hour to find out whether the outage is over, and none until
the next UTC day once failed calls have booked half the cap. All questions,
answers and costs are SYNTHETIC; nothing reaches the network.
"""

import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from support import OfflineTestCase  # first: it puts the bot's folder on the path

import spend
from test_bot_basics import binary

OPUS = "openrouter/anthropic/claude-opus-5.5"
TERRA = "openrouter/openai/gpt-6.1-terra"
RESEARCH = "openrouter/openai/gpt-6.1-terra:online"
OPUS_KEY = "anthropic/claude-opus-5.5"


class MeterCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "spend.jsonl"
        self.now = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self._tmp.cleanup()

    def meter(self, cap="4.00"):
        return spend.SpendMeter(
            cap=Decimal(cap),
            reserve=Decimal("0"),
            log_path=self.path,
            read_paths=[self.path],
            run_mode="offline-test",
            dry_run=True,
            clock=lambda: self.now,
        )

    def write(self, *lines):
        self.path.write_text(
            "".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines),
            encoding="utf-8",
        )

    def lines(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    @staticmethod
    def fail(meter, model, worst_case="0.25"):
        """One SYNTHETIC call that fails: booked at its worst case."""
        meter.settle_failed(meter.reserve_call(Decimal(worst_case), model, "forecaster"), "SyntheticOutage")

    @staticmethod
    def answer(meter, model, worst_case="0.25", cost="0.01"):
        """One SYNTHETIC call that answers: booked at its reported cost."""
        usage = spend.CallUsage(100, 100, 0, Decimal(cost))
        meter.settle(meter.reserve_call(Decimal(worst_case), model, "forecaster"), usage)


class FailedCallShareTests(MeterCase):
    def rested(self, meter, model=OPUS, worst_case="0.25"):
        """Whether a call to the model is refused now (the refusal is recorded, as in a run)."""
        try:
            meter.ensure_affordable(Decimal(worst_case), model, "forecaster")
        except spend.ModelRested:
            return True
        return False

    def test_failed_calls_book_half_the_cap_at_most(self):
        meter = self.meter("4.00")
        self.assertEqual((meter.failed_call_allowance, meter.failed_call_limit), (Decimal("1.00"), Decimal("2.00")))
        for _ in range(4):
            self.fail(meter, OPUS)
        # A quarter of the cap is booked: Opus is rested. Every call in the
        # next hour is refused before it is made, and books nothing.
        self.assertEqual(meter.failed_today, Decimal("1.00"))
        self.assertEqual(meter.rest_state(OPUS), spend.RESTED_FOR_NOW)
        for _ in range(50):
            with self.assertRaises(spend.ModelRested):
                meter.reserve_call(Decimal("0.25"), OPUS, "forecaster")
        self.now += timedelta(minutes=spend.REST_MINUTES - 1)
        self.assertTrue(self.rested(meter))
        self.assertEqual(meter.spent_today, Decimal("1.00"))
        self.assertEqual(meter.in_flight, Decimal("0"))
        # An hour after its last failed call it gets one call. The outage
        # goes on, so each hour books one more failed call, up to half the cap.
        for hour in range(1, 5):
            self.now += timedelta(minutes=spend.REST_MINUTES)
            self.fail(meter, OPUS)
            self.assertEqual(meter.failed_today, Decimal("1.00") + hour * Decimal("0.25"))
            self.assertTrue(self.rested(meter))
        # Half the cap is booked: no more calls to it today, however long it waits.
        self.assertEqual(meter.rest_state(OPUS), spend.RESTED_FOR_THE_DAY)
        self.now += timedelta(hours=6)
        self.assertTrue(self.rested(meter))
        self.assertEqual(meter.spent_today, Decimal("2.00"))
        refused = [line for line in self.lines() if line["event"] == "call_rested"]
        self.assertEqual({(line["model"], line["cap_basis_usd"]) for line in refused}, {(OPUS_KEY, "0")})
        self.assertEqual({line["rested"] for line in refused}, {spend.RESTED_FOR_NOW, spend.RESTED_FOR_THE_DAY})
        self.assertEqual(meter.rested, {OPUS_KEY: spend.RESTED_FOR_THE_DAY})
        # A model that answers is never refused, however long it goes on.
        for _ in range(20):
            self.answer(meter, TERRA)
        self.assertFalse(meter.is_rested(TERRA))
        # If it then fails, that one call is booked and it is rested too: the
        # most failed calls can book is half the cap plus one call for each model.
        self.fail(meter, TERRA, "0.06")
        self.assertTrue(self.rested(meter, TERRA, "0.06"))
        self.assertEqual(meter.failed_today, Decimal("2.06"))
        # The rest of the cap is still there for calls that answer.
        self.assertEqual(meter.spent_today, Decimal("2.26"))
        self.assertTrue(meter.can_afford(Decimal("1.74")))

    def test_a_model_that_answers_again_is_called_as_usual(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.fail(meter, OPUS)
        self.assertTrue(self.rested(meter))
        # Its one call after the rest answers: the outage is over.
        self.now += timedelta(minutes=spend.REST_MINUTES)
        self.answer(meter, OPUS)
        self.assertFalse(meter.is_failing(OPUS))
        for _ in range(10):
            self.answer(meter, OPUS)
        # A later failure rests it again from that call, not from the first.
        self.fail(meter, OPUS)
        self.assertTrue(self.rested(meter))
        self.assertEqual(meter.failed_today, Decimal("1.25"))

    def test_after_its_rest_a_model_gets_one_call_at_a_time(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.fail(meter, OPUS)
        self.now += timedelta(minutes=spend.REST_MINUTES)
        first = meter.reserve_call(Decimal("0.25"), OPUS, "forecaster")
        # A second forecast of the same question asks while the first is out.
        with self.assertRaises(spend.ModelRested):
            meter.reserve_call(Decimal("0.25"), OPUS, "forecaster")
        meter.settle_failed(first, "SyntheticOutage")
        self.assertEqual(meter.failed_today, Decimal("1.25"))
        self.assertTrue(self.rested(meter))

    def test_web_search_is_rested_apart_from_the_same_model_without_it(self):
        meter = self.meter("4.00")
        for _ in range(3):
            self.fail(meter, OPUS)
        self.answer(meter, OPUS)
        # The share runs out on the web search model: that one is rested, and
        # neither the same model without web search nor Opus is.
        self.fail(meter, RESEARCH)
        self.assertEqual(meter.failed_today, meter.failed_call_allowance)
        self.assertTrue(self.rested(meter, RESEARCH, "0.10"))
        self.assertFalse(meter.is_rested(TERRA))
        self.assertFalse(meter.is_rested(OPUS))
        self.answer(meter, OPUS)
        self.answer(meter, TERRA)
        self.assertEqual(meter.rested, {"openai/gpt-6.1-terra:online": spend.RESTED_FOR_NOW})

    def test_the_next_run_reads_it_from_the_log_and_the_next_day_starts_afresh(self):
        first = self.meter("4.00")
        for _ in range(4):
            self.fail(first, OPUS)
        self.assertTrue(self.rested(first))
        # The next run has only the committed log to go on.
        self.now += timedelta(minutes=20)
        later = self.meter("4.00")
        self.assertEqual(later.failed_today, Decimal("1.00"))
        self.assertTrue(self.rested(later))
        self.assertEqual(later.spent_today, Decimal("1.00"))
        # The share is a share of the cap, so a larger cap has room again.
        self.assertFalse(self.meter("8.00").is_rested(OPUS))
        # A run an hour after the last failed call may try the model once.
        self.now += timedelta(minutes=40)
        self.assertFalse(self.meter("4.00").is_rested(OPUS))
        # The next UTC day starts with nothing booked and no model rested.
        self.now += timedelta(days=1)
        self.answer(later, OPUS)
        fresh = self.meter("4.00")
        self.assertEqual(fresh.failed_today, Decimal("0"))
        self.assertFalse(fresh.is_failing(OPUS))


class OutageTests(OfflineTestCase):
    def opus_calls(self):
        return len([call for call in self.models.calls if call["model"] == OPUS])

    def test_an_outage_of_the_main_model_cannot_use_up_the_cap(self):
        self.models.fail_models = {OPUS}
        # A clock the test sets: no test waits on the real one.
        now = [datetime(2026, 11, 3, 3, 0, tzinfo=timezone.utc)]
        meter = self.make_meter(cap="4.00", reserve="1.00", dry_run=True, clock=lambda: now[0])
        bot = self.make_bot(publish=False, skip=False, meter=meter)

        def forecast(*questions):
            return asyncio.run(bot.forecast_questions(list(questions), return_exceptions=True))

        reports = forecast(*[binary(200 + n, 2000 + n) for n in range(8)])
        # Every question still got its forecast, from the fallback forecaster.
        for report in reports:
            self.assertNotIsInstance(report, BaseException)
        counts = bot.alerts.counts()
        self.assertEqual(counts["fallback_forecaster"], 8)
        self.assertEqual(meter.skips, [])
        lines = self.read_jsonl("forecasts/spend.jsonl")
        failed = [
            line for line in lines if line["event"] == "model_call" and line["outcome"].startswith("failed")
        ]
        booked = sum(Decimal(line["cap_basis_usd"]) for line in failed)
        one_call = max(Decimal(line["worst_case_usd"]) for line in failed)
        # Failed calls booked a quarter of the cap (US$1.00 of US$4.00) and
        # stopped within one call of it; before, eight questions with four
        # failed calls each would have booked the whole cap and more.
        self.assertEqual(booked, meter.failed_today)
        self.assertGreaterEqual(booked, meter.failed_call_allowance)
        self.assertLess(booked, meter.failed_call_allowance + one_call)
        self.assertGreater(8 * 4 * one_call, meter.cap)
        self.assertLess(meter.spent_today, Decimal("2.00"))
        # Opus was called until then and not after.
        self.assertEqual({line["model"] for line in failed}, {OPUS_KEY})
        self.assertEqual(self.opus_calls(), len(failed))
        refused = [line for line in lines if line["event"] == "call_rested"]
        self.assertTrue(refused)
        self.assertEqual({(line["model"], line["cap_basis_usd"]) for line in refused}, {(OPUS_KEY, "0")})
        # One error-level alert says so, in plain characters.
        self.assertEqual(counts["model_rested"], 1)
        (alert,) = [a for a in bot.alerts.alerts if a.kind == "model_rested"]
        self.assertEqual(alert.level, "error")
        self.assertIn(f"{OPUS_KEY} is rested and gets one call every 60 minutes", alert.detail)
        self.assertIn("US$1.0000", alert.detail)
        self.assertNotIn("?", alert.detail)
        # A later batch of the same run does not say it again, or call Opus.
        (report,) = forecast(binary(300, 3000))
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(bot.alerts.counts()["model_rested"], 1)
        self.assertEqual(self.opus_calls(), len(failed))
        # An hour on, the outage goes on: one more call to Opus, which is
        # booked, and the question goes to the fallback all the same.
        now[0] += timedelta(minutes=61)
        (report,) = forecast(binary(301, 3001))
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(self.opus_calls(), len(failed) + 1)
        # Another hour on Opus answers again: it forecasts, and the rest is over.
        self.models.fail_models = set()
        now[0] += timedelta(minutes=61)
        fallbacks = bot.alerts.counts()["fallback_forecaster"]
        (report,) = forecast(binary(302, 3002))
        self.assertNotIsInstance(report, BaseException)
        self.assertIn("1 forecast from anthropic/claude-opus-5.5", report.explanation)
        self.assertEqual(bot.alerts.counts()["fallback_forecaster"], fallbacks)
        self.assertFalse(meter.is_failing(OPUS))


class LostLineTests(MeterCase):
    def test_a_lost_line_counts_as_the_dearest_call_on_record(self):
        # Review finding 9: a failed call to the dearest model books more
        # than one question's reservation, so a lost line counted too little.
        self.write(
            {"utc_day": "2026-11-02", "event": "model_call", "worst_case_usd": "0.61", "cap_basis_usd": "0.02"},
            {"utc_day": "2026-11-03", "event": "model_call", "worst_case_usd": "0.25", "cap_basis_usd": "0.40"},
            "{broken",
            "also broken",
        )
        meter = self.meter("4.00")
        self.assertEqual(meter.unreadable_line_counts_as, Decimal("0.61"))
        self.assertEqual(meter.spent_today, Decimal("0.40") + 2 * Decimal("0.61"))
        self.assertEqual([(bad.line, bad.counted) for bad in meter.unreadable_lines], [(3, True), (4, True)])

    def test_it_never_counts_as_less_than_one_questions_reservation(self):
        self.write(
            {"utc_day": "2026-11-02", "event": "model_call", "worst_case_usd": "0.10", "cap_basis_usd": "0.10"},
            # A question's worst case is many calls: not what one line books.
            {"utc_day": "2026-11-02", "event": "question_skipped", "worst_case_usd": "1.50", "cap_basis_usd": "0"},
            # A worst case that is not an amount does not spoil its line.
            {"utc_day": "2026-11-03", "event": "model_call", "worst_case_usd": "a lot", "cap_basis_usd": "0.05"},
            "{broken",
        )
        meter = self.meter("4.00")
        self.assertEqual(meter.unreadable_line_counts_as, spend.QUESTION_RESERVATION_USD)
        self.assertEqual(meter.spent_today, Decimal("0.05") + Decimal("0.27"))
        self.assertEqual([bad.line for bad in meter.unreadable_lines], [4])
        # A call that was refused shows what a call of its kind can book.
        self.write(
            {"utc_day": "2026-11-03", "event": "call_refused", "worst_case_usd": "0.90", "cap_basis_usd": "0"},
            "{broken",
        )
        self.assertEqual(self.meter("4.00").spent_today, Decimal("0.90"))


if __name__ == "__main__":
    unittest.main()
