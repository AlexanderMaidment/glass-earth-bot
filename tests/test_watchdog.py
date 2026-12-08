"""
The watchdog on forecasts accepted (watchdog.py), with a fake clock: an open
question with no forecast from us 60 minutes after it opened raises an error
alert, in the bot's own run and in scripts/coverage_alert.py --watch. Nothing
here touches the network or spends; Metaculus and the models are fakes.
"""

import asyncio
import contextlib
import importlib.util
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from support import FAKE_TOKEN, REPO, OfflineTestCase  # noqa: I001  (blocks the network first)

from forecasting_tools import BinaryQuestion

from alerts import AlertBook
from watchdog import WATCHDOG_MINUTES, WatchedQuestion, overdue

SPEC = importlib.util.spec_from_file_location("coverage_alert_watch", REPO / "scripts" / "coverage_alert.py")
coverage_alert = importlib.util.module_from_spec(SPEC)
sys.modules["coverage_alert_watch"] = coverage_alert
SPEC.loader.exec_module(coverage_alert)

NOW = datetime(2026, 12, 14, 3, 0, tzinfo=timezone.utc)
FUTUREEVAL = "fall-futureeval-2026"


def watched(qid, minutes_ago, ours=False):
    opened = None if minutes_ago is None else NOW - timedelta(minutes=minutes_ago)
    return WatchedQuestion(qid, qid // 10, f"https://www.metaculus.com/questions/{qid // 10}/", opened, ours)


class TheRule(OfflineTestCase):
    def test_sixty_minutes_open_with_nothing_from_us_is_overdue(self):
        found = overdue([watched(1, 60), watched(2, 59), watched(3, 61, ours=True), watched(4, None)], NOW)
        self.assertEqual([(o.question.question_id, o.minutes_open) for o in found], [(1, 60)])
        self.assertEqual(WATCHDOG_MINUTES, 60)

    def test_the_fake_clock_moving_on_makes_a_question_overdue(self):
        question = watched(5, 0)
        late = NOW + timedelta(minutes=59, seconds=59)
        self.assertEqual(overdue([question], late), [])
        self.assertEqual(len(overdue([question], NOW + timedelta(minutes=60))), 1)

    def test_a_question_listed_twice_counts_once_and_the_minutes_must_be_positive(self):
        self.assertEqual(len(overdue([watched(6, 90), watched(6, 90)], NOW)), 1)
        with self.assertRaises(ValueError):
            overdue([], NOW, minutes=0)


def question(n, minutes_ago, *, forecast=False):
    q = BinaryQuestion(
        question_text=f"SYNTHETIC: Will made-up event number {n} happen?",
        id_of_post=8000 + n,
        id_of_question=80000 + n,
        page_url=f"https://www.metaculus.com/questions/{8000 + n}/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=[FUTUREEVAL],
        close_time=NOW + timedelta(days=4000),
        open_time=None if minutes_ago is None else NOW - timedelta(minutes=minutes_ago),
    )
    q.already_forecasted = forecast
    return q


class TheBotsOwnRun(OfflineTestCase):
    """The bot checks the questions it listed at the end of each publishing batch."""

    def setUp(self):
        super().setUp()
        self.said = []
        self.clock_now = NOW

    def bot(self, *, cap, publish=True, budget_used_up=False):
        bot = self.make_bot(publish=publish, meter=self.make_meter(cap=cap, reserve="0.00", dry_run=not publish))
        if budget_used_up:
            # The run budget has run out: every question is left for the next
            # run with a warning for the run, and none of its own.
            from run_budget import RunBudget

            ticks = iter([0.0] + [31 * 60.0] * 1000)
            bot.run_budget = RunBudget(30, clock=lambda: next(ticks))
        bot.clock = lambda: self.clock_now
        bot.alerts = AlertBook(
            path=Path("alerts.jsonl"),
            run_mode="offline-test",
            dry_run=not publish,
            github_actions=True,
            enabled=True,
            out=self.said.append,
            clock=lambda: self.clock_now,
        )
        return bot

    def run_batch(self, bot, questions):
        with contextlib.redirect_stdout(io.StringIO()):
            return asyncio.run(bot.forecast_questions(questions, return_exceptions=True))

    def overdue_alerts(self, bot):
        return [a for a in bot.alerts.alerts if a.kind == "forecast_overdue"]

    def write_ledger(self, *question_ids):
        path = Path("forecasts/ledger.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for qid in question_ids:
                f.write(json.dumps({"ledger_version": 3, "sealed": True, "question_id": qid,
                                    "url": f"https://www.metaculus.com/questions/{qid}",
                                    "recorded_at_utc": "2026-12-14T01:00:00Z", "seal_sha256": "0" * 64}) + "\n")

    def test_no_accepted_forecast_for_sixty_minutes_raises_an_error_that_fails_the_run(self):
        self.write_ledger(80005)
        bot = self.bot(cap="5.00", budget_used_up=True)
        self.run_batch(bot, [
            question(1, 61),
            question(2, 59),
            question(3, 120, forecast=True),
            question(5, 90),  # in the ledger
            question(6, None),  # no open time: its age cannot be told
        ])
        found = self.overdue_alerts(bot)
        self.assertEqual([a.question_id for a in found], [80001])
        self.assertEqual(found[0].level, "error")
        self.assertTrue(found[0].new_today)
        self.assertIn("open 61 minutes with no forecast from us", found[0].detail)
        self.assertTrue(any(s.startswith("::error title=Question open an hour") for s in self.said))
        self.assertIsNotNone(bot.alerts.finish())  # a failing exit code, so GitHub emails
        self.assertEqual(self.metaculus.forecasts(), [])

    def test_a_question_with_an_error_alert_of_its_own_gets_no_second_one(self):
        bot = self.bot(cap="0.10")  # fits no question: skipped by the cap, an error alert each
        self.run_batch(bot, [question(1, 61)])
        self.assertEqual([a.kind for a in bot.alerts.alerts], ["skipped_daily_cap"])

    def test_a_question_this_run_forecast_is_not_overdue(self):
        bot = self.bot(cap="5.00")
        reports = self.run_batch(bot, [question(1, 90)])
        self.assertFalse([r for r in reports if isinstance(r, BaseException)])
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertEqual(self.overdue_alerts(bot), [])

    def test_a_run_that_does_not_publish_never_raises_it(self):
        bot = self.bot(cap="5.00", publish=False, budget_used_up=True)
        self.run_batch(bot, [question(1, 120)])
        self.assertEqual(self.overdue_alerts(bot), [])

    def test_once_a_day_per_question_and_new_again_the_next_day(self):
        first = self.bot(cap="5.00", budget_used_up=True)
        self.run_batch(first, [question(1, 61)])
        self.clock_now = NOW + timedelta(minutes=20)
        second = self.bot(cap="5.00", budget_used_up=True)
        self.run_batch(second, [question(1, 81)])
        lines = [x for x in self.read_jsonl("alerts.jsonl") if x["kind"] == "forecast_overdue"]
        self.assertEqual(len(lines), 1)
        self.assertEqual(self.overdue_alerts(second), [])
        self.assertIn("1 forecast_overdue", second.alerts.summary_line())
        self.clock_now = NOW + timedelta(days=1)
        third = self.bot(cap="5.00", budget_used_up=True)
        self.run_batch(third, [question(1, 61 + 24 * 60)])
        self.assertTrue(self.overdue_alerts(third)[0].new_today)

    def test_a_question_given_up_earlier_today_is_not_overdue_in_a_later_run(self):
        # Review finding 14: the later run's question_given_up repeats the
        # day's (raised_earlier_today) and still names the question.
        self.set_env(GLASS_EARTH_MAX_FAILED_RUNS="3")
        with Path("alerts.jsonl").open("a", encoding="utf-8") as f:
            for n in range(3):
                when = NOW - timedelta(hours=2, minutes=20 * n)
                f.write(json.dumps({"kind": "question_failed", "question_id": 80001, "level": "error",
                                    "recorded_at_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "utc_day": when.strftime("%Y-%m-%d"), "detail": "RuntimeError"}) + "\n")
        first = self.bot(cap="5.00")
        self.run_batch(first, [question(1, 61)])
        self.assertIn("question_given_up", [a.kind for a in first.alerts.alerts])
        self.assertEqual(self.overdue_alerts(first), [])
        self.clock_now = NOW + timedelta(minutes=20)
        second = self.bot(cap="5.00")
        self.run_batch(second, [question(1, 81)])
        self.assertIn(
            ("question_given_up", 80001), [(a.kind, a.question_id) for a in second.alerts.raised_earlier_today]
        )
        self.assertEqual(self.overdue_alerts(second), [])
        self.assertEqual(self.metaculus.forecasts(), [])

    def test_a_watchdog_that_fails_never_stops_the_run(self):
        # Review finding 7: the check raising is logged and the run goes on.
        bot = self.bot(cap="5.00")

        def broken(questions, sent):
            raise RuntimeError("SYNTHETIC: the watchdog broke")

        bot._watch_forecasts = broken
        with self.assertLogs("main", "WARNING") as logs:
            reports = self.run_batch(bot, [question(1, 90)])
        self.assertFalse([r for r in reports if isinstance(r, BaseException)])
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertIn("Watchdog: this batch was not checked (RuntimeError)", "\n".join(logs.output))


def post(pid, qid, minutes_ago, *, mine=False):
    return {
        "id": pid,
        "title": "SYNTHETIC title that must never be printed",
        "question": {
            "id": qid,
            "title": "SYNTHETIC title that must never be printed",
            "type": "binary",
            "status": "open",
            "open_time": (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scheduled_close_time": (NOW + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "my_forecasts": {"history": [{"start_time": 1.0}] if mine else [], "latest": None},
        },
    }


class Response:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class WatchMode(OfflineTestCase):
    """scripts/coverage_alert.py --watch: open questions only, from any scheduler."""

    def setUp(self):
        super().setUp()
        self.calls = []
        self.open_posts = []
        self.answer = None

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params or {}))
        if self.answer is not None:
            return Response(*self.answer)
        offset = int(params["offset"])
        return Response(200, {"results": self.open_posts[offset: offset + int(params["limit"])]})

    def watch(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = coverage_alert.run(
                now=NOW,
                environ={"METACULUS_TOKEN": FAKE_TOKEN},
                get=self.get,
                pause=lambda seconds: None,
                ledger_path=Path("forecasts/ledger.jsonl"),
                watch_minutes=WATCHDOG_MINUTES,
            )
        return code, out.getvalue()

    def test_an_open_question_an_hour_without_our_forecast_fails_the_check(self):
        self.open_posts = [post(901, 9010, 61), post(902, 9020, 59), post(903, 9030, 200, mine=True)]
        code, text = self.watch()
        self.assertEqual(code, 1)
        self.assertIn("::error title=Forecast overdue::", text)
        self.assertIn("question 9010 (https://www.metaculus.com/questions/901/)", text)
        self.assertNotIn("question 9020", text)  # 59 minutes: not yet
        self.assertNotIn("question 9030", text)  # ours
        self.assertNotIn("SYNTHETIC title", text)
        # Open listings only: one GET per tournament of the season (Market Pulse off).
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(c["statuses"] == ["open"] for c in self.calls))

    def test_nothing_overdue_passes(self):
        self.open_posts = [post(902, 9020, 59), post(903, 9030, 200, mine=True)]
        code, text = self.watch()
        self.assertEqual(code, 0)
        self.assertIn("Watchdog OK", text)

    def test_a_refusal_stops_it_and_fails_the_check(self):
        self.answer = (429, {})
        code, text = self.watch()
        self.assertEqual(code, 1)
        self.assertIn("Watchdog failed", text)
        self.assertEqual(len(self.calls), 1)

    def test_the_flag_selects_watch_mode(self):
        seen = {}
        real = coverage_alert.run
        coverage_alert.run = lambda **kwargs: seen.update(kwargs) or 0
        try:
            coverage_alert.main(["--watch"])
            self.assertEqual(seen["watch_minutes"], 60)
            coverage_alert.main([])
            self.assertIsNone(seen["watch_minutes"])
        finally:
            coverage_alert.run = real
