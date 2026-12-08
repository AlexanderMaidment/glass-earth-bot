"""
The dry run of a 60-question MiniBench launch (Phase 0), on recorded fixtures
and a virtual clock (tests/virtual_time.py), so no test waits on the real
clock or depends on the time of day. Each question takes a measured time
(fixtures/question_durations_s.json) and costs a measured amount
(fixtures/question_costs_usd.json). Runs come as the workflow makes them: a
30-minute run budget each, a start every 20 minutes, and a run that comes
due while another is going starts as it ends.

The settings are the ones planned for the launch: 8 questions at once
(GLASS_EARTH_PARALLEL_QUESTIONS), MiniBench at full value
(GLASS_EARTH_MINIBENCH_FULL_VALUE), the US$1.00 high-value reserve and the
US$0.30 side allowance, on an otherwise empty UTC day; degrade before skip
and the fallback forecaster at their defaults (on), as in production. The
questions open at the launch and close the same UTC day, before the cap
resets. Models and Metaculus are fakes; nothing spends.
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

from run_budget import RunBudget
from spend import QUESTION_RESERVATION_USD, current_question
from support import OfflineTestCase
from test_bot_batch import TYPICAL_COSTS
from test_parallel_questions import DURATIONS, question
from virtual_time import VirtualTimeLoop, run_virtual

FIXTURES = Path(__file__).resolve().parent / "fixtures"
COSTS = [Decimal(x) for x in json.loads((FIXTURES / "question_costs_usd.json").read_text(encoding="utf-8"))["usd"]]
# A SYNTHETIC launch moment: the questions open here, at virtual second 0.
LAUNCH = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
QUESTIONS = 60
RESERVE = "1.00"
SIDE_ALLOWANCE = Decimal("0.30")
# What one SYNTHETIC question costs at TYPICAL_COSTS, research and forecast:
# each call of question n is scaled by its measured cost over this.
TYPICAL_QUESTION = Decimal(TYPICAL_COSTS["openrouter/openai/gpt-6.1-terra:online"]) + Decimal(
    TYPICAL_COSTS["openrouter/anthropic/claude-opus-5.5"]
)
# The least daily cap (GLASS_EARTH_DAILY_CAP_USD, the side allowance
# included) that starts all 60 on the usual path, with MiniBench at full value on an
# otherwise empty UTC day: measured on this dry run, 8 Dec 2026. With
# MiniBench at low value the reserve is kept back too: US$8.54 (measured).
LEAST_CAP = Decimal("7.54")
# The cap proposed for the launch day (calculated): 60 questions at their
# reservation (US$0.27 each, more than any measured question cost), the side
# allowance, and the most the other forecast runs spent in a day in the two
# weeks to 7 Dec (US$2.86, measured), rounded up to ten cents.
LAUNCH_CAP = "19.40"


def measured_cost(n: int) -> Decimal:
    return COSTS[(n * 53) % len(COSTS)]


# The round's questions open together at the launch and stay open three
# hours (estimate; the 14 Dec run log shows the real close times), soonest
# close first. With open and close times on the launch's clock, the
# watchdog and the closing checks are reached (review finding 10).
OPEN_HOURS = 3


def minibench_questions() -> list:
    questions = []
    for n in range(1, QUESTIONS + 1):
        q = question(n, slug="minibench").model_copy(
            update={"open_time": LAUNCH, "close_time": LAUNCH + timedelta(hours=OPEN_HOURS, minutes=n)}
        )
        q.already_forecasted = False
        questions.append(q)
    return questions


class LaunchDryRun(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.models.cost_by_model = dict(TYPICAL_COSTS)
        self.loop = VirtualTimeLoop()
        self.posted_at = {}
        self.running = 0
        self.most_running = 0
        self.skips_with_room = []
        synthetic = self.models.acompletion

        async def measured(messages, **kwargs):
            text = " ".join(str(m.get("content", "")) for m in messages)
            tag = current_question.get()
            n = tag.question_id - 90000 if tag is not None and tag.question_id else None
            if n is not None and "You are an assistant to a superforecaster" in text:
                await asyncio.sleep(DURATIONS[(n * 37) % len(DURATIONS)])
            response = await synthetic(messages, **kwargs)
            if n is not None:
                headers = response._hidden_params["additional_headers"]
                key = "llm_provider-x-litellm-response-cost"
                scaled = Decimal(str(headers[key])) * measured_cost(n) / TYPICAL_QUESTION
                headers[key] = float(round(scaled, 8))
            return response

        general_llm.acompletion = measured
        fake_post = requests.post

        def post(url, json=None, **kwargs):
            if url.endswith("/questions/forecast/"):
                for item in json:
                    self.posted_at[item["question"]] = self.loop.time()
            return fake_post(url, json=json, **kwargs)

        requests.post = post

    def bot(self, *, cap, at_once=8, full_value=True, degrade=True):
        self.set_env(
            GLASS_EARTH_PARALLEL_QUESTIONS=str(at_once),
            GLASS_EARTH_MINIBENCH_FULL_VALUE="true" if full_value else "false",
            GLASS_EARTH_DEGRADE_BEFORE_SKIP="true" if degrade else "false",
        )
        meter = self.make_meter(
            cap=cap,
            reserve=RESERVE,
            run_mode="tournament",
            side_allowance=SIDE_ALLOWANCE,
            clock=lambda: LAUNCH + timedelta(seconds=self.loop.time()),
        )
        bot = self.make_bot(publish=True, meter=meter, run_mode="tournament")
        bot.clock = lambda: LAUNCH + timedelta(seconds=self.loop.time())
        real_running = meter.question_running

        @contextlib.contextmanager
        def counted(**kwargs):
            with real_running(**kwargs) as allowance:
                self.running += 1
                self.most_running = max(self.most_running, self.running)
                try:
                    yield allowance
                finally:
                    self.running -= 1

        meter.question_running = counted
        real_skip = meter.record_skip

        def skip(tag, reason, reservation, worst_case):
            # A skip is fair only when nothing runs and what is left of the
            # forecast runs' part is less than the question needs to start
            # (at low value, beside the reserve kept for high-value ones).
            room = meter.cap - meter.committed
            needed = reservation if full_value else reservation + meter.reserve
            if meter.questions_running() or room >= needed:
                self.skips_with_room.append((tag.question_id, str(room), str(reservation)))
            real_skip(tag, reason, reservation, worst_case)

        meter.record_skip = skip
        return bot

    def launch(self, bot, questions, *, first_run_minutes=20, limit_minutes=240):
        """
        The forecast runs from the launch: the first starts first_run_minutes
        after the questions open. Returns the start of each run, in minutes.
        """
        self.loop = VirtualTimeLoop()

        async def runs():
            starts = []
            start = first_run_minutes * 60.0
            while len(self.posted_at) < len(questions) and start < limit_minutes * 60:
                await asyncio.sleep(start - self.loop.time())
                starts.append(start / 60)
                bot.run_budget = RunBudget(30, clock=self.loop.time)
                with contextlib.redirect_stdout(io.StringIO()):
                    await bot.forecast_questions(questions, return_exceptions=True)
                end = self.loop.time()
                # Runs come due every 20 minutes; one that came due while
                # this one went starts as it ends.
                next_slot = (int(start // 1200) + 1) * 1200
                start = end if next_slot <= end else float(next_slot)
            return starts

        return run_virtual(runs(), self.loop)

    def last_minutes(self):
        return max(self.posted_at.values()) / 60

    # ------------------------------------------------------------ the tests

    def test_the_recorded_costs_are_the_live_ones(self):
        self.assertEqual(len(COSTS), 325)
        ordered = sorted(COSTS)
        self.assertEqual(ordered[len(ordered) // 2], Decimal("0.116780"))
        # Every measured question cost less than the reservation of one.
        self.assertLess(ordered[-1], QUESTION_RESERVATION_USD)

    def test_sixty_questions_all_forecast_inside_an_hour_at_the_launch_cap(self):
        for first_run in (20, 40):
            with self.subTest(first_run_minutes=first_run):
                self.posted_at.clear()
                self.most_running = 0
                with self.subTest_folder(first_run):
                    bot = self.bot(cap=LAUNCH_CAP)
                    starts = self.launch(bot, minibench_questions(), first_run_minutes=first_run)
                    self.assertEqual(len(self.posted_at), QUESTIONS)
                    self.assertEqual(bot.meter.skips, [])
                    self.assertEqual(starts, [first_run])  # one run takes all 60
                    self.assertEqual(self.most_running, 8)
                    self.assertLess(self.last_minutes(), 60)
                    self.assertLessEqual(bot.meter.spent_today, Decimal(LAUNCH_CAP) - SIDE_ALLOWANCE)
                    # None an hour open without a forecast, none closed first.
                    counts = bot.alerts.counts()
                    for kind in ("forecast_overdue", "closed_before_forecast", "left_closing_soon", "degraded"):
                        self.assertNotIn(kind, counts)

    def test_the_least_cap_starts_all_sixty_on_the_usual_path(self):
        bot = self.bot(cap=str(LEAST_CAP))
        self.launch(bot, minibench_questions(), limit_minutes=30)
        self.assertEqual(len(self.posted_at), QUESTIONS)
        self.assertNotIn("degraded", bot.alerts.counts())
        with self.subTest_folder("cent less"):
            # A cent less: the last ones close before the cap resets, so
            # degrade before skip forecasts them on the cheaper path.
            self.posted_at.clear()
            bot = self.bot(cap=str(LEAST_CAP - Decimal("0.01")))
            self.launch(bot, minibench_questions(), limit_minutes=30)
            self.assertEqual(len(self.posted_at), QUESTIONS)
            self.assertGreater(bot.alerts.counts().get("degraded", 0), 0)
            self.assertEqual(bot.meter.skips, [])
        with self.subTest_folder("cent less, degrade off"):
            self.posted_at.clear()
            bot = self.bot(cap=str(LEAST_CAP - Decimal("0.01")), degrade=False)
            self.launch(bot, minibench_questions(), limit_minutes=30)
            self.assertLess(len(self.posted_at), QUESTIONS)
            self.assertEqual(self.skips_with_room, [])

    def test_at_todays_cap_every_question_is_forecast_some_on_the_cheaper_path(self):
        # US$4.30, the cap since 7 Dec. The questions close before the cap
        # resets, so those the cap has no room for go on the cheaper path
        # (degrade before skip, on by default) and none is skipped.
        bot = self.bot(cap="4.30")
        self.launch(bot, minibench_questions())
        self.assertEqual(len(self.posted_at), QUESTIONS)
        self.assertGreater(bot.alerts.counts().get("degraded", 0), 0)
        self.assertEqual(bot.meter.skips, [])
        self.assertLessEqual(bot.meter.spent_today, Decimal("4.30") - SIDE_ALLOWANCE)

    def test_at_todays_cap_with_degrade_off_none_is_skipped_while_the_cap_has_room(self):
        # Side by side, a question is skipped only when nothing runs and less
        # than its reservation is left, and at least as many get a forecast
        # as one at a time from the same cap. Runs come for four hours, so the
        # cap is the only limit (a question forecast in one run is in the
        # ledger and not taken again).
        bot = self.bot(cap="4.30", degrade=False)
        self.launch(bot, minibench_questions())
        side_by_side = len(self.posted_at)
        self.assertGreater(side_by_side, 0)
        self.assertLess(side_by_side, QUESTIONS)
        self.assertTrue(bot.meter.skips)
        self.assertEqual(self.skips_with_room, [])
        self.assertLessEqual(bot.meter.spent_today, Decimal("4.30") - SIDE_ALLOWANCE)
        with self.subTest_folder("one at a time"):
            self.posted_at.clear()
            one = self.bot(cap="4.30", at_once=1, degrade=False)
            self.launch(one, minibench_questions())
            self.assertGreaterEqual(side_by_side, len(self.posted_at))
            self.assertGreater(len(self.posted_at), 0)
            self.assertEqual(self.skips_with_room, [])

    def test_one_at_a_time_the_last_of_sixty_comes_after_the_hour(self):
        # Why the launch needs GLASS_EARTH_PARALLEL_QUESTIONS=8: one at a
        # time, the same 60 take more than one run.
        bot = self.bot(cap=LAUNCH_CAP, at_once=1)
        starts = self.launch(bot, minibench_questions())
        self.assertEqual(len(self.posted_at), QUESTIONS)
        self.assertGreater(len(starts), 1)
        self.assertGreater(self.last_minutes(), 60)
        # The watchdog says so: the ones still waiting at the hour get an error alert each.
        self.assertIn("forecast_overdue", bot.alerts.counts())

    @contextlib.contextmanager
    def subTest_folder(self, name):
        """A fresh spend log and alerts file for each launch, as on a new UTC day."""
        folder = Path("forecasts")
        if folder.exists():
            folder.rename(f"forecasts-before-{str(name).replace(' ', '-')}-{len(list(Path('.').iterdir()))}")
        yield
