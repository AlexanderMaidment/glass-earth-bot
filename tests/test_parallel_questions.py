"""
L2: several questions at once (GLASS_EARTH_PARALLEL_QUESTIONS), soonest close
first, each holding its reservation of the cap (spend.py); and a question
that failed in GLASS_EARTH_MAX_FAILED_RUNS runs in the last 24 hours, not
for an outage, given up. Question durations
are measured ones (tests/fixtures/question_durations_s.json: 140 live
questions, median 62 s), on a virtual clock (tests/virtual_time.py), so no
test waits on the real clock. Models and Metaculus are fakes; nothing spends.
"""

import asyncio
import contextlib
import io
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import forecasting_tools.ai_models.general_llm as general_llm
import requests
from forecasting_tools import BinaryQuestion

import main
from run_budget import (
    RunBudget,
    RunBudgetSettingError,
    max_failed_runs_from_env,
    parallel_questions_from_env,
)
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS, binary_post
from virtual_time import VirtualTimeLoop, run_virtual

FUTUREEVAL = "fall-futureeval-2026"
MINIBENCH = "minibench"
DURATIONS = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "question_durations_s.json").read_text(encoding="utf-8")
)["seconds"]
FAR = datetime(2099, 1, 1, tzinfo=timezone.utc)


def question(n, *, slug=FUTUREEVAL, post=None):
    q = BinaryQuestion(
        question_text=f"SYNTHETIC: Will made-up event number {n} happen?",
        id_of_post=post if post is not None else 9000 + n,
        id_of_question=90000 + n,
        page_url=f"https://www.metaculus.com/questions/{post if post is not None else 9000 + n}/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=[slug],
        # Soonest close first is the order the questions are taken in.
        close_time=FAR + timedelta(minutes=n),
    )
    q.already_forecasted = False
    return q


class Settings(OfflineTestCase):
    def test_how_many_at_once_defaults_to_one_and_takes_one_to_eight(self):
        self.assertEqual(parallel_questions_from_env(""), 1)
        self.assertEqual(parallel_questions_from_env(" 8 "), 8)
        for bad in ("0", "9", "two", "-1", "1.5"):
            with self.assertRaises(RunBudgetSettingError):
                parallel_questions_from_env(bad)

    def test_the_failed_run_limit_defaults_to_none(self):
        self.assertIsNone(max_failed_runs_from_env(""))
        self.assertEqual(max_failed_runs_from_env("3"), 3)
        for bad in ("0", "21", "three"):
            with self.assertRaises(RunBudgetSettingError):
                max_failed_runs_from_env(bad)

    def test_the_bot_reads_them_and_tells_the_meter(self):
        self.set_env(GLASS_EARTH_PARALLEL_QUESTIONS="8", GLASS_EARTH_MAX_FAILED_RUNS="3")
        bot = self.make_bot(publish=False)
        self.assertEqual((bot.parallel_questions, bot.max_failed_runs), (8, 3))
        self.assertEqual(bot.meter.max_questions_at_once, 8)
        self.set_env(GLASS_EARTH_PARALLEL_QUESTIONS="", GLASS_EARTH_MAX_FAILED_RUNS="")
        bot = self.make_bot(publish=False)
        self.assertEqual((bot.parallel_questions, bot.max_failed_runs), (1, None))
        self.assertEqual(bot.meter.max_questions_at_once, 1)


class OnAVirtualClock(OfflineTestCase):
    """Each question's research call takes its measured duration on the virtual clock."""

    def setUp(self):
        super().setUp()
        self.models.cost_by_model = dict(TYPICAL_COSTS)
        self.loop = VirtualTimeLoop()
        self.posted_at = {}
        self.running = 0
        self.most_running = 0
        synthetic = self.models.acompletion

        async def timed(messages, **kwargs):
            text = " ".join(str(m.get("content", "")) for m in messages)
            if "You are an assistant to a superforecaster" in text:
                n = int(text.split("made-up event number ")[1].split(" ")[0])
                await asyncio.sleep(DURATIONS[(n * 37) % len(DURATIONS)])
            return await synthetic(messages, **kwargs)

        general_llm.acompletion = timed
        fake_post = requests.post

        def post(url, json=None, **kwargs):
            if url.endswith("/questions/forecast/"):
                for item in json:
                    self.posted_at[item["question"]] = self.loop.time()
            return fake_post(url, json=json, **kwargs)

        requests.post = post

    def bot(self, *, at_once, cap="20.00", reserve="0.00"):
        self.set_env(GLASS_EARTH_PARALLEL_QUESTIONS=str(at_once))
        bot = self.make_bot(publish=True, meter=self.make_meter(cap=cap, reserve=reserve))
        bot.clock = lambda: datetime(2026, 12, 14, tzinfo=timezone.utc) + timedelta(seconds=self.loop.time())
        real = bot.meter.question_running

        @contextlib.contextmanager
        def counted(**kwargs):
            with real(**kwargs) as allowance:
                self.running += 1
                self.most_running = max(self.most_running, self.running)
                try:
                    yield allowance
                finally:
                    self.running -= 1

        bot.meter.question_running = counted
        return bot

    def runs_until_done(self, bot, questions, *, limit_minutes=240):
        """
        Forecast runs as the workflow makes them: each with a 30-minute run
        budget; GitHub's cron every 20 minutes; a run that comes due while
        another is going waits for it in the concurrency group and starts as
        it ends. Returns the start of each run, in virtual minutes.
        """

        self.loop = VirtualTimeLoop()

        async def runs():
            starts = []
            start = 0.0
            while len(self.posted_at) < len(questions) and start < limit_minutes * 60:
                await asyncio.sleep(start - self.loop.time())
                starts.append(start / 60)
                bot.run_budget = RunBudget(30, clock=self.loop.time)
                with contextlib.redirect_stdout(io.StringIO()):
                    await bot.forecast_questions(questions, return_exceptions=True)
                end = self.loop.time()
                next_slot = (int(start // 1200) + 1) * 1200
                start = end if next_slot <= end else float(next_slot)
            return starts

        return run_virtual(runs(), self.loop)

    def test_forty_questions_opening_together_finish_inside_120_minutes(self):
        questions = [question(n) for n in range(1, 41)]
        bot = self.bot(at_once=8)
        starts = self.runs_until_done(bot, questions)
        self.assertEqual(len(self.posted_at), 40)
        last = max(self.posted_at.values()) / 60
        self.assertLess(last, 120)
        self.assertEqual(self.most_running, 8)
        self.assertEqual(len(starts), 1)  # one run does them all
        # With the measured durations the last forecast comes 5.5 minutes in
        # (c, 8 Dec); one at a time the same 40 take two runs and 41.7 minutes.
        self.assertLess(last, 10)

    def test_one_at_a_time_the_same_forty_take_two_runs(self):
        questions = [question(n) for n in range(1, 41)]
        bot = self.bot(at_once=1)
        starts = self.runs_until_done(bot, questions)
        self.assertEqual(len(self.posted_at), 40)
        self.assertEqual(self.most_running, 1)
        self.assertEqual(len(starts), 2)
        self.assertLess(max(self.posted_at.values()) / 60, 120)

    def test_eight_workers_against_a_cap_that_fits_five_never_overspend(self):
        # Side by side, each question holds its calculated worst case, so the
        # cap is five of those and a cent: five fit at once, six do not.
        questions = [question(n) for n in range(1, 13)]
        from routing import DEFAULT_FORECASTER

        worst = self.make_bot(publish=False)._worst_case_question_cost(questions[0], DEFAULT_FORECASTER)
        cap = str(5 * worst + Decimal("0.01"))
        side_by_side = self.bot(at_once=8, cap=cap)
        self.runs_until_done(side_by_side, questions, limit_minutes=1)
        self.assertEqual(self.most_running, 5)
        self.assertLessEqual(side_by_side.meter.spent_today, Decimal(cap))
        forecast_side_by_side = len(self.posted_at)
        skips_side_by_side = len(side_by_side.meter.skips)
        # None is skipped while the cap has room: the same number get a
        # forecast as one at a time, from the same cap.
        Path("forecasts").rename("forecasts-side-by-side")
        self.posted_at.clear()
        self.most_running = 0
        one_at_a_time = self.bot(at_once=1, cap=cap)
        self.runs_until_done(one_at_a_time, questions, limit_minutes=1)
        self.assertEqual(forecast_side_by_side, len(self.posted_at))
        self.assertEqual(skips_side_by_side, len(one_at_a_time.meter.skips))

    def test_questions_of_one_post_run_one_after_another(self):
        group = [question(n, post=9999) for n in range(1, 5)]
        bot = self.bot(at_once=8)
        self.runs_until_done(bot, group)
        self.assertEqual(len(self.posted_at), 4)
        self.assertEqual(self.most_running, 1)
        times = sorted(self.posted_at.values())
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))


NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


class FailedRuns(OfflineTestCase):
    """
    GLASS_EARTH_MAX_FAILED_RUNS counts a question's failed runs of the last
    24 hours, leaving out those that failed for an outage (review finding 2).
    """

    def write_failures(self, question_id, runs, *, hours_ago=1.0, detail="RuntimeError", stamped=True):
        from alerts import alerts_path

        path = alerts_path(github_actions=False, dry_run=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for n in range(runs):
                when = NOW - timedelta(hours=hours_ago, minutes=20 * n)
                line = {"kind": "question_failed", "question_id": question_id, "utc_day": when.strftime("%Y-%m-%d"),
                        "level": "error", "detail": detail}
                if stamped:
                    line["recorded_at_utc"] = when.strftime("%Y-%m-%dT%H:%M:%SZ")
                f.write(json.dumps(line) + "\n")

    def batch(self, limit):
        self.set_env(GLASS_EARTH_MAX_FAILED_RUNS=limit)
        bot = self.make_bot(publish=True, meter=self.make_meter(cap="5.00"))
        bot.clock = lambda: NOW
        with contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(bot.forecast_questions([question(1), question(2)], return_exceptions=True))
        return bot

    def posted(self):
        return sorted(f["question"] for f in self.metaculus.forecasts())

    def test_a_question_that_failed_in_three_runs_is_given_up_with_an_alert(self):
        self.write_failures(90001, 3)
        bot = self.batch("3")
        self.assertEqual(self.posted(), [90002])
        given_up = [a for a in bot.alerts.alerts if a.kind == "question_given_up"]
        self.assertEqual([a.question_id for a in given_up], [90001])
        self.assertEqual(given_up[0].level, "error")
        self.assertIn("failed in 3 runs in the last 24 hours, not for an outage", given_up[0].detail)

    def test_two_failed_runs_and_it_is_tried_again(self):
        self.write_failures(90001, 2)
        self.batch("3")
        self.assertEqual(self.posted(), [90001, 90002])

    def test_no_limit_by_default(self):
        self.write_failures(90001, 9)
        self.batch("")
        self.assertEqual(self.posted(), [90001, 90002])

    def test_failures_older_than_24_hours_do_not_count(self):
        self.write_failures(90001, 2, hours_ago=25)
        self.write_failures(90001, 2)
        self.batch("3")
        self.assertEqual(self.posted(), [90001, 90002])

    def test_failures_in_an_outage_do_not_count(self):
        for detail in (
            "APIConnectionError",
            "ExceptionGroup (APIConnectionError, ModelRested)",
            "ServiceUnavailableError",
            "SpendCapReached",
            "Timeout",
        ):
            self.write_failures(90001, 1, detail=detail)
        self.write_failures(90001, 2)
        self.batch("3")
        self.assertEqual(self.posted(), [90001, 90002])

    def test_a_line_with_no_time_does_not_count(self):
        self.write_failures(90001, 3, stamped=False)
        self.batch("3")
        self.assertEqual(self.posted(), [90001, 90002])


class MeterHolds(OfflineTestCase):
    """spend.py directly: what running questions hold, and what each call is checked against."""

    @staticmethod
    def run_as(n):
        from spend import QuestionTag

        return QuestionTag(90000 + n, 9000 + n, None)

    def test_side_by_side_each_counts_the_others_at_their_worst_case(self):
        from spend import SpendCapReached, current_question

        meter = self.make_meter(cap="1.00", reserve="0.00")
        meter.max_questions_at_once = 3
        # Both tags are kept, as a running question's own context keeps its
        # tag: a hold is named by its tag's identity (review finding 12).
        tag_a, tag_b = self.run_as(1), self.run_as(2)
        a = meter.question_running(reservation=Decimal("0.27"), worst_case=Decimal("0.40"), whole=True)
        token_a = current_question.set(tag_a)
        a.__enter__()
        current_question.reset(token_a)
        token_b = current_question.set(tag_b)
        with meter.question_running(reservation=Decimal("0.27"), worst_case=Decimal("0.40"), whole=True) as allowance:
            self.assertEqual(allowance, Decimal("0"))  # whole: no allowance past the cap
            self.assertEqual(meter.committed, Decimal("0.80"))
            # B's own call draws on B's hold: 0.40 (A) + 0.40 (B) fits in 1.00.
            booking = meter.reserve_call(Decimal("0.30"), "openrouter/anthropic/claude-opus-5.5", "forecaster")
            self.assertEqual(meter.committed, Decimal("0.80"))
            # Past its own worst case, beside A: 0.40 + 0.30 + 0.35 > 1.00.
            with self.assertRaises(SpendCapReached):
                meter.reserve_call(Decimal("0.35"), "openrouter/anthropic/claude-opus-5.5", "forecaster")
            meter.settle_failed(booking, "SyntheticError")
        current_question.reset(token_b)
        a.__exit__(None, None, None)
        self.assertEqual(meter.questions_running(), 0)
        self.assertEqual(meter.committed, meter.counted_today)

    def test_a_hold_keeps_its_tag_while_it_lasts(self):
        # Review finding 12: no other tag can take a held tag's identity,
        # even once the question's context lets the tag go.
        import gc
        import weakref

        from spend import current_question

        meter = self.make_meter(cap="1.00", reserve="0.00")
        meter.max_questions_at_once = 3
        tag = self.run_as(1)
        alive = weakref.ref(tag)
        token = current_question.set(tag)
        hold = meter.question_running(reservation=Decimal("0.27"), worst_case=Decimal("0.40"), whole=True)
        hold.__enter__()
        current_question.reset(token)
        del tag, token
        gc.collect()
        self.assertIsNotNone(alive())
        hold.__exit__(None, None, None)
        gc.collect()
        self.assertIsNone(alive())
        self.assertEqual(meter.questions_running(), 0)

    def test_one_at_a_time_the_check_is_the_one_it_always_was(self):
        meter = self.make_meter(cap="1.00", reserve="0.00")
        self.assertEqual(meter.max_questions_at_once, 1)
        with meter.question_running(reservation=Decimal("0.27"), worst_case=Decimal("0.60"), whole=True) as allowance:
            # whole is ignored: reservation and allowance as before.
            self.assertEqual(allowance, Decimal("0.33"))
            with self.assertRaises(RuntimeError):
                with meter.question_running(reservation=Decimal("0.27"), worst_case=Decimal("0.60")):
                    pass


class InTheRunLog(OfflineTestCase):
    """main.py as the workflow runs it: both settings in one run-log line (review finding 5)."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-l2-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_DAILY_CAP_USD="20.00",
        )
        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(1)]}

    def run_main(self):
        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run([])
                stop = None
            except (SystemExit, RuntimeError) as error:
                stop = error
        return console.getvalue(), stop

    def test_both_settings_are_in_one_line(self):
        self.set_env(GLASS_EARTH_PARALLEL_QUESTIONS="8", GLASS_EARTH_MAX_FAILED_RUNS="3")
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn(
            "Questions at once: up to 8, soonest close first (GLASS_EARTH_PARALLEL_QUESTIONS). A question that "
            "failed in 3 runs in the last 24 hours, not for an outage, is not tried again "
            "(GLASS_EARTH_MAX_FAILED_RUNS).",
            console,
        )
        self.assertEqual(len(self.metaculus.forecasts()), 1)

    def test_unset_one_at_a_time_and_no_limit(self):
        console, _ = self.run_main()
        self.assertIn(
            "Questions at once: 1, one at a time (GLASS_EARTH_PARALLEL_QUESTIONS). A question that fails is "
            "tried again in every run (GLASS_EARTH_MAX_FAILED_RUNS).",
            console,
        )

    def test_a_value_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        for name in ("GLASS_EARTH_PARALLEL_QUESTIONS", "GLASS_EARTH_MAX_FAILED_RUNS"):
            with self.subTest(name):
                self.set_env(**{"GLASS_EARTH_PARALLEL_QUESTIONS": "", "GLASS_EARTH_MAX_FAILED_RUNS": "", name: "eight"})
                _, stop = self.run_main()
                self.assertTrue(str(stop.code).startswith(f"Stopped before forecasting: {name} must be"))
                self.assertEqual(self.models.calls, [])


class FailureBeforeTheStart(OfflineTestCase):
    """
    Review finding 8: a question whose checks before it starts raise fails
    on its own, with its alert; the questions beside it go on.
    """

    def batch(self, at_once):
        self.set_env(GLASS_EARTH_PARALLEL_QUESTIONS=str(at_once))
        bot = self.make_bot(publish=True, meter=self.make_meter(cap="5.00"))
        real = bot._worst_case_question_cost

        def worst_case(question, *args, **kwargs):
            if question.id_of_question == 90002:
                raise RuntimeError("SYNTHETIC: no worst case")
            return real(question, *args, **kwargs)

        bot._worst_case_question_cost = worst_case
        with contextlib.redirect_stdout(io.StringIO()):
            reports = asyncio.run(bot.forecast_questions([question(n) for n in range(1, 5)], return_exceptions=True))
        self.assertEqual(sorted(f["question"] for f in self.metaculus.forecasts()), [90001, 90003, 90004])
        failed = [(a.question_id, a.detail) for a in bot.alerts.alerts if a.kind == "question_failed"]
        self.assertEqual(failed, [(90002, "RuntimeError")])
        self.assertEqual(sum(isinstance(r, BaseException) for r in reports), 1)

    def test_one_at_a_time(self):
        self.batch(1)

    def test_side_by_side(self):
        self.batch(4)
