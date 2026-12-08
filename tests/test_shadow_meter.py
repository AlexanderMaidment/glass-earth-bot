"""
The shadow's meter (spend.ShadowSpendMeter): the question cap of US$1.50
(rule), checked before every call; no call outside a running question; a
question starts only when its whole cap fits in the run budget, checked and
registered at once; the run budget does not start again at midnight; and
every line goes to the shadow's own log with run mode "shadow", never to
forecasts/spend.jsonl. Amounts and prices are SYNTHETIC unless labelled.
"""

from support import OfflineTestCase  # isort: skip

import asyncio
import threading
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from spend import (
    CallUsage,
    QuestionCapReached,
    QuestionTag,
    ShadowSpendMeter,
    SpendCapReached,
    current_question,
    safe_token_estimate,
    worst_case_cached_call_cost,
)

OPUS = "openrouter/anthropic/claude-opus-5.5"
SEARCH = "openrouter/openai/gpt-6-luna:online"
NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)


def tag(n: int) -> QuestionTag:
    return QuestionTag(question_id=7000 + n, post_id=700 + n, url=f"https://www.metaculus.com/questions/{700 + n}/")


class ShadowMeter(OfflineTestCase):
    def meter(self, run_budget="12.00", *, at_once=1, clock=None):
        return ShadowSpendMeter(
            run_budget=Decimal(run_budget),
            log_path=Path("out/spend.jsonl"),
            at_once=at_once,
            clock=clock or (lambda: NOW),
        )

    def lines(self, event=None):
        lines = self.read_jsonl("out/spend.jsonl")
        return [line for line in lines if event is None or line.get("event") == event]

    def test_question_cap_checked_first(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            first = meter.reserve_call(Decimal("1.00"), OPUS, "shadow_research")
            meter.settle_fixed(first, Decimal("1.00"))
            # The run budget has US$11 left, but the question only US$0.50 of its cap.
            with self.assertRaises(QuestionCapReached) as refused:
                meter.reserve_call(Decimal("0.60"), OPUS, "shadow_research")
            self.assertIn("left of its US$1.5000 cap", str(refused.exception))
            self.assertEqual(meter.question_room(), Decimal("0.50"))
            meter.settle_fixed(meter.reserve_call(Decimal("0.50"), OPUS, "shadow_final"), Decimal("0.40"))
        [refused] = self.lines("call_refused")
        self.assertEqual((refused["question_id"], refused["worst_case_usd"]), (7001, "0.60"))
        self.assertTrue(issubclass(QuestionCapReached, SpendCapReached))

    def test_call_outside_a_question_is_refused(self):
        meter = self.meter("12.00")
        with self.assertRaises(QuestionCapReached):
            meter.reserve_call(Decimal("0.01"), OPUS, "shadow_research")
        with meter.shadow_question(tag(1)):
            pass
        with self.assertRaises(QuestionCapReached):
            meter.reserve_call(Decimal("0.01"), OPUS, "shadow_research")
        self.assertEqual(len(self.lines("call_refused")), 2)
        self.assertEqual(self.lines("model_call"), [])

    def test_shadow_question_checks_and_registers_atomically(self):
        # (c) A run budget of US$12.00 covers 8 questions at US$1.50: of 16
        # threads that try to start at once, exactly 8 start. The barriers'
        # time limits only stop a broken test from hanging.
        meter = self.meter("12.00", at_once=16)
        ready = threading.Barrier(16)
        decided = threading.Barrier(17)
        finished = threading.Event()
        started, refused = [], []

        def start(n):
            ready.wait(timeout=30)
            try:
                with meter.shadow_question(tag(n)):
                    started.append(n)
                    decided.wait(timeout=30)
                    finished.wait(timeout=30)
            except QuestionCapReached:
                refused.append(n)
                decided.wait(timeout=30)

        threads = [threading.Thread(target=start, args=(n,)) for n in range(16)]
        for thread in threads:
            thread.start()
        try:
            decided.wait(timeout=30)
            self.assertEqual((len(started), len(refused)), (8, 8))
            self.assertEqual(meter.questions_running(), 8)
            self.assertEqual(meter.held_worst_case(), Decimal("12.00"))
        finally:
            finished.set()
            for thread in threads:
                thread.join(timeout=30)
        self.assertEqual(meter.questions_running(), 0)

    def test_the_ninth_question_is_refused_by_the_budget_or_by_eight_at_once(self):
        async def hold(meter, n, gate, out):
            try:
                with meter.shadow_question(tag(n)):
                    out.append(n)
                    await gate.wait()
            except QuestionCapReached as error:
                out.append(str(error))

        async def nine(meter):
            gate, out = asyncio.Event(), []
            tasks = [asyncio.ensure_future(hold(meter, n, gate, out)) for n in range(9)]
            for _ in range(5):
                await asyncio.sleep(0)
            gate.set()
            await asyncio.gather(*tasks)
            return out

        by_budget = asyncio.run(nine(self.meter("12.00", at_once=9)))
        self.assertEqual(sum(isinstance(item, int) for item in by_budget), 8)
        self.assertIn("run budget", [item for item in by_budget if isinstance(item, str)][0])
        at_once = asyncio.run(nine(self.meter("13.50", at_once=8)))
        self.assertEqual(sum(isinstance(item, int) for item in at_once), 8)
        self.assertIn("at once", [item for item in at_once if isinstance(item, str)][0])

    def test_refresh_day_does_not_reset_at_midnight(self):
        moment = [datetime(2026, 12, 14, 23, 59, 30, tzinfo=timezone.utc)]
        meter = self.meter("3.00", at_once=2, clock=lambda: moment[0])
        with meter.shadow_question(tag(1)):
            meter.settle_fixed(meter.reserve_call(Decimal("1.40"), OPUS, "shadow_research"), Decimal("1.40"))
        moment[0] += timedelta(minutes=1)
        meter.refresh_day()
        self.assertEqual(meter.spent_today, Decimal("1.40"))
        # US$1.60 is left of the US$3.00 budget: one more question, not two.
        with meter.shadow_question(tag(2)):
            token = current_question.set(None)
            try:
                with self.assertRaises(QuestionCapReached) as refused:
                    with meter.shadow_question(tag(3)):
                        pass
            finally:
                current_question.reset(token)
        self.assertIn("run budget", str(refused.exception))

    def test_worst_case_cached_call_cost(self):
        # (c) Opus: 10,000 tokens in at 1.25 x US$4 a million, 6,000 out at US$20 a million.
        self.assertEqual(worst_case_cached_call_cost(OPUS, 10_000, 6_000), Decimal("0.17"))
        # (c) The final turn's worst case: 13,000 in and 10,000 out.
        self.assertEqual(worst_case_cached_call_cost(OPUS, 13_000, 10_000), Decimal("0.265"))
        # A search model adds its searches.
        with_searches = worst_case_cached_call_cost(SEARCH, 1_000, 1_000, max_searches=5)
        self.assertGreater(with_searches, worst_case_cached_call_cost(SEARCH, 1_000, 1_000))

    def test_safe_token_estimate_over_estimates(self):
        english = "SYNTHETIC research notes about a resolution source and its latest value. " * 40
        # English runs near 4 characters a token; the estimate counts 3.
        self.assertGreaterEqual(safe_token_estimate(english), len(english) // 3 + 50)
        self.assertGreater(safe_token_estimate(english), len(english) // 4)
        # Every character outside ASCII counts as a whole token.
        other = "合成的研究笔记" * 100
        self.assertEqual(safe_token_estimate(other), len(other) + 50)
        self.assertEqual(safe_token_estimate(""), 50)

    def test_settle_fixed_books_the_price(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            reservation = meter.reserve_call(Decimal("0.0576"), SEARCH, "shadow_search")
            self.assertEqual(meter.question_room(), Decimal("1.4424"))
            meter.settle_fixed(reservation, Decimal("0.02"))
            self.assertEqual(meter.question_room(), Decimal("1.48"))
            with self.assertRaises(ValueError):
                meter.settle_fixed(meter.reserve_call(Decimal("0.01"), SEARCH, "shadow_search"), Decimal("-1"))
        [line] = [line for line in self.lines("model_call") if line["cost_usd"] == "0.02"]
        self.assertEqual((line["cost_source"], line["cap_basis_usd"], line["worst_case_usd"]),
                         ("fixed_price", "0.02", "0.0576"))

    def test_settle_without_a_reported_cost_counts_cache_writes(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            reservation = meter.reserve_call(Decimal("0.20"), OPUS, "shadow_research")
            cost = meter.settle(reservation, CallUsage(prompt_tokens=10_000, completion_tokens=1_000,
                                                       cached_prompt_tokens=4_000, reported_cost=None))
        # (c) 6,000 uncached at 1.25 x US$4 a million, 4,000 cached at US$0.20 a million, 1,000 out at US$20 a million.
        self.assertEqual(cost, Decimal("0.0508"))
        [line] = self.lines("model_call")
        self.assertEqual(line["cost_source"], "calculated_as_cache_writes")

    def test_question_room_and_held_worst_case(self):
        meter = self.meter("12.00", at_once=2)
        self.assertEqual(meter.question_room(), Decimal("0"))
        with meter.shadow_question(tag(1)):
            self.assertEqual(meter.question_room(), Decimal("1.50"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.50"))
            reservation = meter.reserve_call(Decimal("0.30"), OPUS, "shadow_research")
            self.assertEqual(meter.question_room(), Decimal("1.20"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.20"))
            meter.settle_fixed(reservation, Decimal("0.10"))
            self.assertEqual(meter.question_room(), Decimal("1.40"))
            self.assertEqual(meter.held_worst_case(), Decimal("1.40"))
            token = current_question.set(None)
            try:
                with meter.shadow_question(tag(2)):
                    self.assertEqual(meter.question_room(), Decimal("1.50"))
                    self.assertEqual(meter.held_worst_case(), Decimal("2.90"))
            finally:
                current_question.reset(token)
            self.assertEqual(current_question.get(), tag(1))
        self.assertEqual(meter.held_worst_case(), Decimal("0"))

    def test_unbilled_worst_case_counts_calls_in_flight(self):
        meter = self.meter("12.00", at_once=2)
        with meter.shadow_question(tag(1)):
            self.assertEqual(meter.unbilled_worst_case(), Decimal("1.50"))
            reservation = meter.reserve_call(Decimal("0.30"), OPUS, "shadow_research")
            # (c) 1.20 held and 0.30 in flight: neither is billed yet.
            self.assertEqual((meter.held_worst_case(), meter.unbilled_worst_case()),
                             (Decimal("1.20"), Decimal("1.50")))
            meter.settle_fixed(reservation, Decimal("0.10"))
            # (c) The 0.10 booked is billed; 1.40 may still be.
            self.assertEqual(meter.unbilled_worst_case(), Decimal("1.40"))
        self.assertEqual(meter.unbilled_worst_case(), Decimal("0"))

    def test_logs_run_mode_shadow_to_its_own_file(self):
        meter = self.meter("12.00")
        with meter.shadow_question(tag(1)):
            meter.settle_fixed(meter.reserve_call(Decimal("0.05"), OPUS, "shadow_research"), Decimal("0.01"))
        lines = self.lines()
        self.assertTrue(lines)
        self.assertEqual({line["run_mode"] for line in lines}, {"shadow"})
        self.assertEqual({line["daily_cap_usd"] for line in lines}, {"12.00"})
        self.assertFalse(Path("forecasts/spend.jsonl").exists())
        self.assertEqual(meter.read_paths, [Path("out/spend.jsonl")])
        self.assertTrue(meter.is_side_run)


if __name__ == "__main__":
    unittest.main()
