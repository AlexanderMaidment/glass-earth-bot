"""
Throughput of the shadow (shadow.py) on a SYNTHETIC 60-question round, on a
virtual clock (tests/virtual_time.py), so no test waits on the real clock or
depends on the time of day.

The real ShadowRunner runs each shadow run's cards, 8 at once (rule), with a
fake shadow_one that takes each question's loop time from
fixtures/shadow/loop_durations_s.json (estimate, not measured: the loop has
not run on a real model) and keeps shadow_one's deadline: 20 minutes, or the
close less 2 minutes if sooner. The real due rules (shadow.due_reason) and
the real lookback, margins and start limit are used.

The live path posts as the A1 design models it: runs start at 9, 29 and 49
past the hour (m), one at a time; each posts the open questions not yet
posted, 8 at once (m), each in a measured time
(fixtures/question_durations_s.json, m), and commits 60 s (e) after its last
question. Nothing spends and nothing reaches the network.
"""

import support  # noqa: F401  isort: skip  (the repository on sys.path, every network connection refused)

import asyncio
import json
import random
import statistics
import unittest
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from forecasting_tools import BinaryQuestion
from forecasting_tools.data_models.questions import QuestionState

import shadow
from agent_loop import LoopLimits
from season import season_from_env
from virtual_time import VirtualTimeLoop, run_virtual

FIXTURES = Path(__file__).resolve().parent / "fixtures"
LIVE_SECONDS = json.loads((FIXTURES / "question_durations_s.json").read_text(encoding="utf-8"))["seconds"]
LOOP_FIXTURE = json.loads((FIXTURES / "shadow" / "loop_durations_s.json").read_text(encoding="utf-8"))
LOOP_SECONDS = LOOP_FIXTURE["seconds"]

# A SYNTHETIC round from Monday 14 Dec 2026, 00:00 UTC.
ROUND_START = datetime(2026, 12, 14, tzinfo=timezone.utc)
QUESTIONS = 60
SEED = 20261208
# (rule) the job: each question is open 3 hours.
OPEN_FOR = timedelta(hours=3)
# (m) the live runs' starts, minutes past the hour (the cron is 7, 27, 47; the A1 design).
LIVE_MINUTES = (9, 29, 49)
# (m) questions the live path runs at once on launch day (the A1 design).
LIVE_AT_ONCE = 8
# (e) from a live run's last question to its commit.
LIVE_COMMIT_S = 60.0
# (rule) the shadow workflow's schedule, minutes past the hour.
SHADOW_MINUTES = (17, 37, 57)
# (e) from a live run's end to the shadow run it triggers.
SHADOW_AFTER_LIVE_S = 60.0
# (e) the cards job's set-up and checks.
CARDS_BASE_S = 120.0
# (rule) 3.5 s between post reads, and (e) 0.5 s a read.
CARDS_PER_POST_S = shadow.METACULUS_GAP_S + 0.5
# (e) the loop job's checkout and install.
LOOP_SETUP_S = 180.0
# (e) the record job, which holds the next shadow run back.
RECORD_S = 60.0
# (rule) 8 at once.
AT_ONCE = shadow.MAX_PARALLEL
# (rule) 95% of the round's questions.
MUST_COMPLETE = 57
WALL_S = LoopLimits().wall_s


def round_opens():
    """The round's open times: 40 on its first day, 12 on its second, 8 later, each on the hour (seeded)."""
    rnd = random.Random(SEED)
    days = [0] * 40 + [1] * 12 + [rnd.randrange(2, 7) for _ in range(8)]
    return sorted(ROUND_START + timedelta(days=d, hours=rnd.randrange(24)) for d in days)


def seeded_loop_seconds():
    """How fixtures/shadow/loop_durations_s.json was made."""
    rnd = random.Random(SEED)
    seconds = [round(rnd.triangular(240, 840, 360)) for _ in range(200)]
    for index in range(19, 200, 20):
        seconds[index] = 1200
    return seconds


@dataclass
class Question:
    n: int
    opens: datetime
    closes: datetime
    live_seconds: float
    loop_seconds: float
    posted_at: datetime | None = None
    visible_at: datetime | None = None
    status: str | None = None
    reason: str | None = None
    started: datetime | None = None
    finished: datetime | None = None

    @property
    def question_id(self) -> int:
        return 80000 + self.n

    def metaculus_question(self) -> BinaryQuestion:
        return BinaryQuestion(
            question_text=f"Will SYNTHETIC event number {self.n} happen?",
            id_of_post=8000 + self.n,
            id_of_question=self.question_id,
            page_url=f"https://www.metaculus.com/questions/{8000 + self.n}/",
            background_info="SYNTHETIC background.",
            resolution_criteria="SYNTHETIC criteria.",
            fine_print="SYNTHETIC fine print.",
            tournament_slugs=["minibench"],
            state=QuestionState.OPEN,
            open_time=self.opens,
            close_time=self.closes,
        )


class Round:
    """One round on the virtual clock: the live path, and the shadow when it is on."""

    def __init__(self, opens, loop_seconds, *, shadow_on=True):
        self.questions = [
            Question(
                n=n,
                opens=opened,
                closes=opened + OPEN_FOR,
                # Spread over the measured times, not their first 60 (the fixture is sorted).
                live_seconds=float(LIVE_SECONDS[(n * 53) % len(LIVE_SECONDS)]),
                loop_seconds=float(loop_seconds[n]),
            )
            for n, opened in enumerate(opens)
        ]
        self.by_id = {q.question_id: q for q in self.questions}
        self.cards = {q.question_id: json.loads(json.dumps(shadow.shadow_card(q.metaculus_question())))
                      for q in self.questions}
        self.shadow_on = shadow_on
        self.season = season_from_env({})
        self.horizon = (max(q.closes for q in self.questions) - ROUND_START).total_seconds() + 3600
        self.live_busy = False
        self.live_runs = []
        self.shadow_runs = []
        self.shadow_busy = False
        self.shadow_pending = False
        self.shadowed = set()
        self.running = 0
        self.most_running = 0
        self.errors = []

    # ------------------------------------------------------------ clock

    @staticmethod
    def now() -> datetime:
        return ROUND_START + timedelta(seconds=asyncio.get_running_loop().time())

    @staticmethod
    async def sleep_until(moment: float) -> None:
        await asyncio.sleep(max(0.0, moment - asyncio.get_running_loop().time()))

    def slots(self, minutes):
        hour = 0
        while hour * 3600 <= self.horizon:
            for minute in minutes:
                yield hour * 3600 + minute * 60.0
            hour += 1

    # ------------------------------------------------------------ the live path

    async def live_path(self) -> None:
        loop = asyncio.get_running_loop()
        for slot in self.slots(LIVE_MINUTES):
            if slot > self.horizon:
                break
            # One live run at a time (its concurrency group): a run that comes due while one goes starts as it ends.
            await self.sleep_until(slot)
            await self.live_run(loop)

    async def live_run(self, loop) -> None:
        start, now = loop.time(), self.now()
        self.live_busy = True
        due = sorted((q for q in self.questions if q.posted_at is None and q.opens <= now < q.closes),
                     key=lambda q: (q.closes, q.n))
        gate = asyncio.Semaphore(LIVE_AT_ONCE)

        async def post(q: Question) -> None:
            async with gate:
                await asyncio.sleep(q.live_seconds)
                q.posted_at = self.now()

        await asyncio.gather(*(post(q) for q in due))
        await asyncio.sleep(LIVE_COMMIT_S)
        for q in due:
            q.visible_at = self.now()
        self.live_busy = False
        self.live_runs.append((start, loop.time(), [q.n for q in due]))
        if self.shadow_on:
            loop.call_later(SHADOW_AFTER_LIVE_S, self.request_shadow)

    # ------------------------------------------------------------ the shadow

    async def shadow_schedule(self) -> None:
        for slot in self.slots(SHADOW_MINUTES):
            if slot > self.horizon:
                break
            await self.sleep_until(slot)
            self.request_shadow()

    def request_shadow(self) -> None:
        """Its concurrency group: one run going and one waiting, a newer request replacing the waiting one."""
        if self.shadow_busy:
            self.shadow_pending = True
            return
        self.shadow_busy = True
        task = asyncio.ensure_future(self.shadow_run())
        task.add_done_callback(self.shadow_done)

    def shadow_done(self, task) -> None:
        if task.exception() is not None:
            self.errors.append(task.exception())
        self.shadow_busy = False
        if self.shadow_pending:
            self.shadow_pending = False
            self.request_shadow()

    async def shadow_run(self) -> None:
        loop = asyncio.get_running_loop()
        run = {"start": loop.time(), "yielded": self.live_busy, "read": 0, "planned": [], "skipped": []}
        self.shadow_runs.append(run)
        try:
            await self.shadow_jobs(loop, run)
        finally:
            run["end"] = loop.time()

    async def shadow_jobs(self, loop, run) -> None:
        now = self.now()
        if self.live_busy:
            # The cards job plans nothing while a live run goes.
            await asyncio.sleep(CARDS_BASE_S)
            return
        due = [
            q for q in self.questions
            if q.visible_at is not None and q.visible_at <= now and now - shadow.LOOKBACK <= q.posted_at <= now
            and q.n not in self.shadowed
        ]
        cards = []
        for q in due:
            reason = shadow.due_reason(q.metaculus_question(), now=now, season=self.season)
            if reason is None:
                cards.append(self.cards[q.question_id])
                run["planned"].append(q.n)
            else:
                q.status, q.reason = "not_due", reason
                run["skipped"].append(q.n)
        run["read"] = len(due)
        await asyncio.sleep(CARDS_BASE_S + CARDS_PER_POST_S * len(due))
        if cards:
            await asyncio.sleep(LOOP_SETUP_S)
            run["loop_start"] = loop.time()
            runner = shadow.ShadowRunner(
                forecaster=None,
                toolbox_factory=None,
                meter=None,
                limits=LoopLimits(),
                at_once=AT_ONCE,
                clock=loop.time,
                sleep=asyncio.sleep,
                credit_ok=lambda: None,
                now_utc=self.now,
                write_outcome=self.write,
            )
            await runner.run(cards, stop_starting_at=loop.time() + shadow.STOP_STARTING_S)
        if due:
            await asyncio.sleep(RECORD_S)
            self.shadowed.update(q.n for q in due)

    async def fake_one(self, card, *, limits, clock, now_utc, **_):
        """shadow_one's deadline and outcome, with the loop's work replaced by its fixture time."""
        [question_id] = shadow.card_ids(card)
        q = self.by_id[question_id]
        started, started_utc = clock(), now_utc()
        to_close = (shadow.card_close(card) - started_utc).total_seconds() - shadow.CLOSE_GAP.total_seconds()
        room = min(limits.wall_s, to_close)
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await asyncio.sleep(min(q.loop_seconds, room))
        finally:
            self.running -= 1
        q.started, q.finished = started_utc, now_utc()
        if q.loop_seconds <= room:
            status, reason = "completed", None
        else:
            status, reason = ("late", "close") if to_close < limits.wall_s else ("overrun", "time")
        return shadow.Outcome(
            card=card, question_ids=[question_id], status=status, reason=reason,
            started_at_utc=shadow.utc_text(started_utc), finished_at_utc=shadow.utc_text(q.finished),
            seconds=clock() - started,
        )

    def write(self, outcome) -> None:
        [question_id] = outcome.question_ids
        q = self.by_id[question_id]
        q.status, q.reason = outcome.status, outcome.reason

    # ------------------------------------------------------------ the whole round

    async def go(self) -> None:
        live = asyncio.ensure_future(self.live_path())
        schedule = asyncio.ensure_future(self.shadow_schedule()) if self.shadow_on else None
        await live
        if schedule is not None:
            await schedule
        await asyncio.sleep(SHADOW_AFTER_LIVE_S + 1)
        while self.shadow_busy:
            await asyncio.sleep(60)
        if self.errors:
            raise self.errors[0]

    def run(self) -> "Round":
        with mock.patch.object(shadow, "shadow_one", self.fake_one):
            run_virtual(self.go(), VirtualTimeLoop(start=0.0))
        return self

    # ------------------------------------------------------------ read-outs

    def completed(self) -> int:
        return sum(q.status == "completed" for q in self.questions)

    def started(self) -> list[Question]:
        return [q for q in self.questions if q.started is not None]


def simulate(opens, loop_seconds, *, shadow_on=True) -> Round:
    return Round(opens, loop_seconds, shadow_on=shadow_on).run()


class Fixtures(unittest.TestCase):
    def test_open_times_fixture_matches_its_seed(self):
        opens = round_opens()
        hours = Counter(opens)
        self.assertEqual(len(opens), QUESTIONS)
        # (c) the busiest hour opens 3 questions, and 38 hours open one or more.
        self.assertEqual(max(hours.values()), 3)
        self.assertEqual(len(hours), 38)
        self.assertEqual(opens[0], datetime(2026, 12, 14, 0, tzinfo=timezone.utc))
        self.assertEqual(opens[-1], datetime(2026, 12, 20, 23, tzinfo=timezone.utc))
        # Mostly in the round's first days: 40 on the first and 12 on the second.
        days = Counter(opened.date() for opened in opens)
        self.assertEqual((days[date(2026, 12, 14)], days[date(2026, 12, 15)]), (40, 12))
        self.assertTrue(all(opened.minute == 0 and opened.second == 0 for opened in opens))

    def test_durations_fixture_matches_its_seed(self):
        self.assertEqual(LOOP_SECONDS, seeded_loop_seconds())
        self.assertTrue(LOOP_FIXTURE["what"].startswith("Estimate, not measured"))
        # (c) median 468 s, mean 507.355 s, 10 values at the 1,200 s wall, and the first five.
        self.assertEqual(statistics.median(LOOP_SECONDS), 468)
        self.assertAlmostEqual(statistics.mean(LOOP_SECONDS), 507.355, places=6)
        self.assertEqual(LOOP_SECONDS.count(1200), 10)
        self.assertEqual(LOOP_SECONDS[:5], [465, 533, 474, 534, 396])
        self.assertLessEqual(max(LOOP_SECONDS), WALL_S)
        # The live times are the measured ones: 140 questions, median 62 s (m).
        self.assertEqual((len(LIVE_SECONDS), statistics.median(LIVE_SECONDS)), (140, 62))


class RoundThroughput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimated = simulate(round_opens(), LOOP_SECONDS)
        cls.worst = simulate(round_opens(), [WALL_S] * QUESTIONS)
        cls.rounds = {"estimated": cls.estimated, "worst case": cls.worst}

    def test_round_95_percent_estimated_durations(self):
        self.assertGreaterEqual(self.estimated.completed(), MUST_COMPLETE)

    def test_round_95_percent_worst_case_durations(self):
        # Every loop takes the whole 20-minute wall.
        self.assertGreaterEqual(self.worst.completed(), MUST_COMPLETE)

    def test_never_more_than_eight_at_once(self):
        for name, sim in self.rounds.items():
            with self.subTest(durations=name):
                self.assertLessEqual(sim.most_running, AT_ONCE)
                self.assertGreaterEqual(sim.most_running, 1)
                # One shadow run at a time: each starts after the one before has ended.
                for earlier, later in zip(sim.shadow_runs, sim.shadow_runs[1:]):
                    self.assertLessEqual(earlier["end"], later["start"])

    def test_no_start_under_25_minutes_before_close(self):
        for name, sim in self.rounds.items():
            with self.subTest(durations=name):
                self.assertTrue(sim.started())
                for q in sim.started():
                    self.assertGreaterEqual(q.closes - q.started, shadow.START_MARGIN, q.n)

    def test_nothing_runs_past_close_or_twenty_minutes(self):
        for name, sim in self.rounds.items():
            with self.subTest(durations=name):
                for q in sim.started():
                    self.assertLessEqual(q.finished, q.closes - shadow.CLOSE_GAP, q.n)
                    self.assertLessEqual((q.finished - q.started).total_seconds(), WALL_S, q.n)

    def test_no_start_before_the_live_post(self):
        for name, sim in self.rounds.items():
            with self.subTest(durations=name):
                for q in sim.started():
                    self.assertIsNotNone(q.posted_at)
                    self.assertLessEqual(q.posted_at, q.visible_at)
                    self.assertLessEqual(q.visible_at, q.started, q.n)

    def test_live_post_times_unchanged(self):
        without = simulate(round_opens(), LOOP_SECONDS, shadow_on=False)
        self.assertEqual(without.shadow_runs, [])
        for name, sim in self.rounds.items():
            with self.subTest(durations=name):
                self.assertEqual([(q.posted_at, q.visible_at) for q in sim.questions],
                                 [(q.posted_at, q.visible_at) for q in without.questions])
                self.assertEqual(sim.live_runs, without.live_runs)
        # The live path posts every question, in the run after it opens.
        for q in without.questions:
            self.assertLess(q.posted_at - q.opens, timedelta(minutes=30), q.n)


class Burst(unittest.TestCase):
    def test_burst_never_starts_late_or_finishes_after_close(self):
        """All 60 open at once. This checks safety; the counts are the launch burst's (risk 1 of the A1 design)."""
        opens = [ROUND_START] * QUESTIONS
        # (c) every question at the estimated times; 7 waves of 8 at the 20-minute wall, the 8th too near the close.
        for name, loop_seconds, expected in (("estimated", LOOP_SECONDS, 60), ("worst case", [WALL_S] * QUESTIONS, 56)):
            with self.subTest(durations=name):
                sim = simulate(opens, loop_seconds)
                self.assertLessEqual(sim.most_running, AT_ONCE)
                for q in sim.started():
                    self.assertGreaterEqual(q.closes - q.started, shadow.START_MARGIN, q.n)
                    self.assertLessEqual(q.finished, q.closes - shadow.CLOSE_GAP, q.n)
                    self.assertLessEqual(q.visible_at, q.started, q.n)
                self.assertEqual(sim.completed(), expected)
                not_started = Counter((q.status, q.reason) for q in sim.questions if q.status != "completed")
                self.assertEqual(not_started, Counter({("not_started", "closing_soon"): QUESTIONS - expected}))
                # (c) the first wave starts about 30 minutes after the open: the live run posts all 60, the
                # shadow run at 17 past yields to it, and the one it triggers reads 60 posts and sets up.
                first = min(q.started for q in sim.started()) - ROUND_START
                self.assertGreater(first, timedelta(minutes=25))
                self.assertLess(first, timedelta(minutes=35))


if __name__ == "__main__":
    unittest.main()
