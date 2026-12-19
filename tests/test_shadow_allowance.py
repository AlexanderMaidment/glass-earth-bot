"""
P2's shadow book (spend.ShadowAllowance). With GLASS_EARTH_P2_NUMERIC at
shadow, P2's calls are paid from an allowance of their own, in US dollars a
UTC day, never from the daily cap. These tests hold the book to the daily
cap's own rules for its own money, and every reader of the spend log to
counting each shadow line once, in the right place. Every question, answer,
amount and day is SYNTHETIC, on fake clocks; nothing reaches the network and
no test waits on the real clock.
"""

import asyncio
import contextlib
import faulthandler
import io
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support
from support import OfflineTestCase, load_fixture
from test_credit import FAKE_KEY, key_report
from test_learning_loop import MORNING, LearningLoopCase, binary, line, post, question
from test_runway import NOW as RUNWAY_NOW
from test_runway import TODAY as RUNWAY_TODAY
from test_runway import spend_line, week_of_spending
from virtual_time import run_virtual

import credit
import learning_loop
import spend
from metered_llm import MeteredLlm

HARD_LIMIT_SECONDS = 120

OPUS = "openrouter/anthropic/claude-opus-5.5"
OPUS_KEY = "anthropic/claude-opus-5.5"
# SYNTHETIC: a long answer, so one call's worst case (about US$0.60) is
# dearer than an unreadable line's least count (US$0.27).
MAX_TOKENS = 30_000
PROMPT = "You are a professional forecaster. SYNTHETIC question for P2's shadow book."
DAY = "2026-12-28"
START = datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)


def setUpModule():
    faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def shadow_line(day: str, cap_basis: str, *, worst_case: str = "0.60", outcome: str = "ok") -> dict:
    """A SYNTHETIC shadow call as the book writes it."""
    return {
        "event": spend.SHADOW_CALL_EVENT,
        "utc_day": day,
        "recorded_at_utc": f"{day}T08:00:00Z",
        "run_mode": "tournament",
        "model": OPUS_KEY,
        "purpose": "p2_forecaster",
        "outcome": outcome,
        "worst_case_usd": worst_case,
        "cap_basis_usd": cap_basis,
        "p2_shadow_allowance_usd": "3.00",
    }


def live_line(day: str, cap_basis: str, *, run_mode: str = "tournament", worst_case: str = "0.20") -> dict:
    """A SYNTHETIC call booked on the daily cap."""
    return {
        "event": "model_call",
        "utc_day": day,
        "recorded_at_utc": f"{day}T08:00:00Z",
        "run_mode": run_mode,
        "model": "openai/gpt-6.1-terra",
        "outcome": "ok",
        "worst_case_usd": worst_case,
        "cap_basis_usd": cap_basis,
    }


class ShadowBookCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.now = START
        self.path = Path("forecasts/spend.jsonl")
        # Each SYNTHETIC answer reports US$0.05 unless a test says otherwise.
        self.models.cost_by_model[OPUS] = "0.05"
        self.seen: list[tuple[Decimal, Decimal]] = []
        self.wait_seconds = 0.0
        self.fail_with: BaseException | None = None
        self.clock_moves = timedelta(0)
        synthetic = self.models.acompletion

        async def acompletion(messages, **kwargs):
            # What the book held when the call went out: booked and in flight.
            book = self.current_book
            self.seen.append((book.spent_today, book.in_flight))
            if self.wait_seconds:
                await asyncio.sleep(self.wait_seconds)  # virtual: no real wait
            self.now += self.clock_moves
            if self.fail_with is not None:
                raise self.fail_with
            return await synthetic(messages, **kwargs)

        support.general_llm.acompletion = acompletion  # tearDown puts the real one back
        self.current_book = None

    def book(self, allowance: str) -> spend.ShadowAllowance:
        book = spend.ShadowAllowance(
            allowance=Decimal(allowance),
            log_path=self.path,
            read_paths=[self.path],
            run_mode="tournament",
            dry_run=False,
            clock=lambda: self.now,
        )
        self.current_book = book
        return book

    def meter(self, cap: str = "4.00", *, run_mode: str = "tournament") -> spend.SpendMeter:
        return spend.SpendMeter(
            cap=Decimal(cap),
            reserve=Decimal("0"),
            log_path=self.path,
            read_paths=[self.path],
            run_mode=run_mode,
            dry_run=False,
            clock=lambda: self.now,
            side_allowance=Decimal("0.30"),
        )

    @staticmethod
    def llm(meter) -> MeteredLlm:
        return MeteredLlm(OPUS, purpose="p2_forecaster", meter=meter, max_tokens=MAX_TOKENS, allowed_tries=1, timeout=300)

    def write(self, *lines):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            "".join((entry if isinstance(entry, str) else json.dumps(entry)) + "\n" for entry in lines),
            encoding="utf-8",
        )

    def lines(self, event: str | None = None) -> list[dict]:
        found = self.read_jsonl(self.path)
        return [entry for entry in found if event is None or entry.get("event") == event]

    def ask(self, llm: MeteredLlm, times: int = 1) -> list[object]:
        """Make the calls at once, on the virtual clock: each call's answer or its error."""

        async def all_at_once():
            return await asyncio.gather(*(llm.invoke(PROMPT) for _ in range(times)), return_exceptions=True)

        return run_virtual(all_at_once())


class ShadowBookTests(ShadowBookCase):
    def test_each_call_reserves_its_worst_case_before_it_runs(self):
        book = self.book("1.00")
        llm = self.llm(book)
        worst = llm.worst_case_for_prompt(PROMPT)
        self.assertGreater(worst, Decimal("0.27"))
        [answer] = self.ask(llm)
        self.assertIsInstance(answer, str)
        # When the call went out, its worst case was already held.
        self.assertEqual(self.seen, [(Decimal("0"), worst)])
        self.assertEqual((book.in_flight, book.spent_today, book.calls), (Decimal("0"), Decimal("0.05"), 1))
        [booked] = self.lines()
        self.assertEqual(booked["event"], spend.SHADOW_CALL_EVENT)
        self.assertEqual((booked["purpose"], booked["model"], booked["outcome"]), ("p2_forecaster", OPUS_KEY, "ok"))
        self.assertEqual(Decimal(booked["worst_case_usd"]), worst)
        self.assertEqual(Decimal(booked["cap_basis_usd"]), Decimal("0.05"))
        self.assertEqual(booked["p2_shadow_allowance_usd"], "1.00")
        # Its own allowance, never the daily cap or a part of it.
        self.assertNotIn("daily_cap_usd", booked)
        self.assertNotIn("part_cap_usd", booked)
        # A call whose worst case the day's allowance cannot hold is refused
        # before it is made: no model call, no line, nothing booked.
        small = self.book(str(worst - Decimal("0.0001")))
        calls_before = len(self.models.calls)
        [refused] = self.ask(self.llm(small))
        self.assertIsInstance(refused, spend.ShadowAllowanceReached)
        self.assertIsInstance(refused, spend.SpendCapReached)
        self.assertIn(spend.SHADOW_ALLOWANCE_ENV, str(refused))
        self.assertEqual(len(self.models.calls), calls_before)
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual((small.in_flight, small.calls, small.refused), (Decimal("0"), 0, 1))

    def test_a_call_that_fills_the_allowance_to_the_cent_is_held(self):
        # SYNTHETIC: an earlier run booked US$0.60 today, and nothing is in flight.
        self.write(shadow_line(DAY, "0.60"))
        book = self.book("1.00")
        self.assertEqual((book.spent_today, book.in_flight, book.refused), (Decimal("0.60"), Decimal("0"), 0))
        # A worst case that brings the day to the allowance exactly is held.
        self.assertEqual(book.ensure_affordable(Decimal("0.40"), OPUS, "p2_forecaster"), Decimal("0"))
        self.assertEqual(book.refused, 0)
        # A cent more is refused, and counted.
        with self.assertRaises(spend.ShadowAllowanceReached):
            book.ensure_affordable(Decimal("0.41"), OPUS, "p2_forecaster")
        self.assertEqual(book.refused, 1)
        # Reserved, the same call fills the day: then a hundredth of a cent more is refused.
        book.reserve_call(Decimal("0.40"), OPUS, "p2_forecaster")
        self.assertEqual((book.in_flight, book.remaining()), (Decimal("0.40"), Decimal("0")))
        with self.assertRaises(spend.ShadowAllowanceReached):
            book.reserve_call(Decimal("0.0001"), OPUS, "p2_forecaster")
        self.assertEqual((book.in_flight, book.refused, book.calls), (Decimal("0.40"), 2, 0))

    def test_eight_calls_at_once_never_pass_the_allowance(self):
        book = self.book("1.50")
        llm = self.llm(book)
        worst = llm.worst_case_for_prompt(PROMPT)
        self.wait_seconds = 30.0  # every call is still running when the last one starts
        held_at_once = int(Decimal("1.50") // worst)
        results = self.ask(llm, times=8)
        made = [r for r in results if isinstance(r, str)]
        refused = [r for r in results if isinstance(r, spend.ShadowAllowanceReached)]
        self.assertEqual((len(made), len(refused)), (held_at_once, 8 - held_at_once))
        for spent, in_flight in self.seen:
            self.assertLessEqual(spent + in_flight, Decimal("1.50"))
        # A second wave once the first has settled: the calls cost less than
        # their worst case, so more fit, and the day still stays within it.
        results = self.ask(llm, times=8)
        for spent, in_flight in self.seen:
            self.assertLessEqual(spent + in_flight, Decimal("1.50"))
        booked = sum(Decimal(entry["cap_basis_usd"]) for entry in self.lines(spend.SHADOW_CALL_EVENT))
        self.assertLessEqual(booked, Decimal("1.50"))
        self.assertEqual(booked, book.spent_today)
        self.assertEqual(len(self.lines()), book.calls)
        self.assertEqual(book.in_flight, Decimal("0"))

    def test_earlier_runs_today_count_and_yesterday_does_not(self):
        yesterday = "2026-12-27"
        self.write(
            shadow_line(yesterday, "5.00"),
            shadow_line(DAY, "0.40"),
            # The daily cap's own lines never count against the allowance.
            live_line(DAY, "3.00"),
            live_line(DAY, "0.20", run_mode="learning_loop"),
        )
        book = self.book("1.05")
        self.assertEqual(book.spent_before_run, Decimal("0.40"))
        self.assertEqual(book.remaining(), Decimal("0.65"))
        [answer] = self.ask(self.llm(book))
        self.assertIsInstance(answer, str)
        # A later run the same day counts this run's call too, so US$0.60
        # is left: less than one call's worst case (about US$0.6003).
        later = self.book("1.05")
        self.assertEqual(later.spent_before_run, Decimal("0.45"))
        [refused] = self.ask(self.llm(later))
        self.assertIsInstance(refused, spend.ShadowAllowanceReached)
        # The next UTC day starts from that day's lines only.
        self.now += timedelta(days=1)
        self.assertEqual(self.book("1.05").spent_before_run, Decimal("0"))

    def test_a_failed_or_cancelled_call_is_booked_at_its_worst_case(self):
        book = self.book("3.00")
        llm = self.llm(book)
        worst = llm.worst_case_for_prompt(PROMPT)
        self.fail_with = RuntimeError("SYNTHETIC outage")
        [failed] = self.ask(llm)
        self.assertIsInstance(failed, RuntimeError)
        self.fail_with = None
        # A call cut off (by a timeout here) is booked the same way.
        self.wait_seconds = 600.0

        async def cut_off():
            return await asyncio.wait_for(llm.invoke(PROMPT), timeout=60)

        with self.assertRaises(asyncio.TimeoutError):
            run_virtual(cut_off())
        outcomes = [(entry["outcome"], entry["cost_usd"], Decimal(entry["cap_basis_usd"])) for entry in self.lines()]
        self.assertEqual(
            outcomes,
            [("failed (RuntimeError)", "Unknown", worst), ("failed (CancelledError)", "Unknown", worst)],
        )
        self.assertEqual((book.spent_today, book.in_flight), (2 * worst, Decimal("0")))
        # The book rests no model: the next call goes ahead.
        self.wait_seconds = 0.0
        [answer] = self.ask(llm)
        self.assertIsInstance(answer, str)
        self.assertEqual({entry["event"] for entry in self.lines()}, {spend.SHADOW_CALL_EVENT})

    def test_an_unreadable_line_counts_against_both_books(self):
        torn = '{"event": "p2_shadow_call", "utc_day": "2026-12-28", "cap_basis_usd": '
        self.write(live_line(DAY, "0.10"), shadow_line(DAY, "0.30", worst_case="0.61"), torn)
        meter = self.meter()
        book = self.book("3.00")
        # The daily cap counts it at its own dearest call on record, never the shadow's.
        self.assertEqual(meter.unreadable_line_counts_as, Decimal("0.27"))
        self.assertEqual(meter.spent_today, Decimal("0.10") + Decimal("0.27"))
        # The shadow counts it at the dearest shadow call on record.
        self.assertEqual(book.unreadable_line_counts_as, Decimal("0.61"))
        self.assertEqual(book.spent_today, Decimal("0.30") + Decimal("0.61"))
        self.assertEqual([bad.counted for bad in meter.unreadable_lines], [True])
        self.assertEqual(book.unreadable_lines, meter.unreadable_lines)
        # Between lines of earlier days it could not be today's: neither counts it.
        self.write(shadow_line("2026-12-26", "0.30"), torn, shadow_line("2026-12-27", "0.30"), shadow_line(DAY, "0.30"))
        meter, book = self.meter(), self.book("3.00")
        self.assertEqual([bad.counted for bad in book.unreadable_lines], [False])
        self.assertEqual(book.unreadable_lines, meter.unreadable_lines)
        self.assertEqual((meter.spent_today, book.spent_today), (Decimal("0"), Decimal("0.30")))

    def test_a_call_across_midnight_utc_books_on_the_day_it_ends(self):
        self.now = datetime(2026, 12, 28, 23, 59, 30, tzinfo=timezone.utc)
        self.write(shadow_line(DAY, "0.80"))
        book = self.book("1.50")
        self.assertEqual(book.spent_today, Decimal("0.80"))
        self.clock_moves = timedelta(seconds=60)  # the answer comes at 00:00:30 UTC
        [answer] = self.ask(self.llm(book))
        self.assertIsInstance(answer, str)
        [_, booked] = self.lines()
        self.assertEqual(booked["utc_day"], "2026-12-29")
        self.assertEqual((book.day, book.spent_today), ("2026-12-29", Decimal("0.05")))
        self.assertEqual(self.book("1.50").spent_today, Decimal("0.05"))


class ReadersTests(ShadowBookCase):
    def test_the_live_and_side_meters_leave_shadow_lines_out(self):
        # Shadow calls of the live forecaster's own model: one answers, one
        # fails and is booked at its worst case (about US$0.60).
        book = self.book("3.00")
        llm = self.llm(book)
        worst = llm.worst_case_for_prompt(PROMPT)
        self.ask(llm)
        self.fail_with = RuntimeError("SYNTHETIC outage")
        self.ask(llm)
        self.fail_with = None
        # One call on each part of the daily cap.
        live = self.meter("1.00")
        live.settle(live.reserve_call(Decimal("0.25"), OPUS, "forecaster"), spend.CallUsage(10, 10, 0, Decimal("0.25")))
        side = self.meter("1.00", run_mode="learning_loop")
        side.settle(side.reserve_call(Decimal("0.10"), OPUS, "learning_review"), spend.CallUsage(10, 10, 0, Decimal("0.10")))
        for run_mode, part in (("tournament", Decimal("0.25")), ("learning_loop", Decimal("0.10"))):
            with self.subTest(run_mode=run_mode):
                meter = self.meter("1.00", run_mode=run_mode)
                self.assertEqual(meter.spent_today, Decimal("0.35"))
                self.assertEqual(meter.part_spent_today, part)
                # The failed shadow call would rest Opus if it counted: the
                # failed calls' share of a US$1.00 cap is US$0.25.
                self.assertEqual(meter.failed_today, Decimal("0"))
                self.assertIsNone(meter.rest_state(OPUS))
                meter.ensure_affordable(Decimal("0.10"), OPUS, "forecaster")
                self.assertEqual(meter.unreadable_line_counts_as, Decimal("0.27"))
                self.assertEqual(meter.shadow_booked_today, Decimal("0.05") + worst)
        # The book, in turn, counts only its own lines.
        self.assertEqual(self.book("3.00").spent_today, Decimal("0.05") + worst)

    def test_a_reader_summing_every_line_counts_each_shadow_call_once(self):
        book = self.book("3.00")
        llm = self.llm(book)
        self.ask(llm, times=2)
        self.book("0.01")  # a book that holds nothing: its refusal writes no line
        self.ask(self.llm(self.current_book))
        self.assertEqual(len(self.lines()), 2)
        # Seven whole days before today: US$1.00 a day on the cap, US$0.50 a day on the shadow.
        week = []
        for n in range(1, 8):
            day = (datetime(2026, 12, 28) - timedelta(days=n)).date().isoformat()
            week += [live_line(day, "1.00"), shadow_line(day, "0.25"), shadow_line(day, "0.25")]
        self.write(*week, *self.lines())
        self.assertEqual(credit.daily_burn([self.path], DAY), Decimal("1.50"))
        self.assertEqual(credit.daily_burn([self.path], DAY, only_event=spend.SHADOW_CALL_EVENT), Decimal("0.50"))

    def test_the_runway_names_the_shadows_part_only_when_there_is_one(self):
        short = credit.Credit(Decimal("10.00"), None)
        plain = (
            "OpenRouter credit runs short: US$10.0000 left on the bot's key covers 6.6 days at the last "
            "7 days' spending of US$1.5000 a day, under 14 days. Top up the key before it runs out."
        )
        for shadow_burn in (None, Decimal("0")):
            self.assertEqual(credit.runway_warning(short, Decimal("1.50"), shadow_burn), plain)
        self.assertEqual(
            credit.runway_warning(short, Decimal("1.50"), Decimal("0.50")),
            plain.replace(
                "US$1.5000 a day,", "US$1.5000 a day (of which US$0.5000 a day was P2's shadow allowance),"
            ),
        )
        self.assertIsNone(credit.runway_warning(credit.Credit(Decimal("40.00"), None), Decimal("1.50"), Decimal("0.50")))


class ShadowRunwayInARunTests(OfflineTestCase):
    """The run's runway line names the shadow's part (main.run on the bot's fake clock)."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY=FAKE_KEY,
            GITHUB_STEP_SUMMARY=str(Path(self._tmp.name) / "step_summary.md"),
            GLASS_EARTH_LEDGER_KEY=support.FAKE_LEDGER_KEY_TEXT,
        )
        page = load_fixture("synthetic_group_posts.json")
        for entry in page["results"]:
            entry["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page
        self.openrouter_key.report = key_report("10.00", limit="40")

    def run_bot(self) -> str:
        import main

        with mock.patch.object(main, "_utc_now", return_value=RUNWAY_NOW), contextlib.redirect_stdout(
            io.StringIO()
        ) as console:
            try:
                main.run(["--mode", "test_questions", "--max-questions", "1"])
            except SystemExit:
                pass
        return console.getvalue()

    def test_the_runway_line_names_the_shadows_part(self):
        Path("forecasts").mkdir()
        shadow = [
            json.dumps(shadow_line(json.loads(entry)["utc_day"], "0.50")) for entry in week_of_spending("1.00", RUNWAY_TODAY)
        ]
        Path("forecasts/spend.jsonl").write_text(
            "\n".join(week_of_spending("1.00", RUNWAY_TODAY) + shadow) + "\n", encoding="utf-8"
        )
        console = self.run_bot()
        self.assertIn(
            "OpenRouter credit runs short: US$10.0000 left on the bot's key covers 6.6 days at the last 7 days' "
            "spending of US$1.5000 a day (of which US$0.5000 a day was P2's shadow allowance), under 14 days.",
            console,
        )
        self.assertEqual(len(self.metaculus.forecasts()), 1)


class LearningLoopShadowTests(LearningLoopCase):
    def setUp(self):
        super().setUp()
        self.write_ledger(line(830001, 73001, binary(0.2)))
        self.api.add(post(73001, question(830001, resolution="yes", title="SYNTHETIC reviewed question")))
        self.with_model()
        # A cap the review fits under only if the shadow's line is left out.
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="0.80", GLASS_EARTH_HIGH_VALUE_RESERVE_USD="0")

    def run_on_the_mornings_day(self):
        # The loop's meter on the morning's clock, so no test reads the real one.
        real = spend.SpendMeter

        def meter_at_morning(**kwargs):
            return real(clock=lambda: MORNING, **kwargs)

        with mock.patch.object(learning_loop, "SpendMeter", meter_at_morning):
            return self.run_loop()

    def test_the_learning_loop_names_the_shadows_part(self):
        Path("forecasts").mkdir(exist_ok=True)
        today = MORNING.date().isoformat()
        Path("forecasts/spend.jsonl").write_text(json.dumps(shadow_line(today, "5.00")) + "\n", encoding="utf-8")
        self.run_on_the_mornings_day()
        self.assertEqual(len(self.review_prompts), 1)
        self.assertIn(
            "P2 shadow (p2_shadow_call lines): US$5.0000 spent today on its own allowance "
            "(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), apart from the daily cap above.",
            self.printed,
        )

    def test_without_shadow_lines_the_learning_loop_says_nothing_of_it(self):
        self.run_on_the_mornings_day()
        self.assertEqual(len(self.review_prompts), 1)
        self.assertNotIn("P2 shadow", self.printed)


if __name__ == "__main__":
    import unittest

    unittest.main()
