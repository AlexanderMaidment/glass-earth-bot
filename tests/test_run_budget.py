"""
Forecast runs queue alone and stop themselves in time (run_budget.py and
run_bot_on_tournament.yaml): no other workflow can cancel a waiting forecast
run, a run that hangs is stopped, and a busy run leaves what it cannot start
for the next run and says so. All questions, answers and costs are SYNTHETIC;
nothing reaches the network.
"""

import contextlib
import io
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import run_budget
from run_budget import RunBudget, RunBudgetSettingError, run_budget_minutes_from_env
from run_log import counts_line
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS, binary_post

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


class RunBudgetTests(OfflineTestCase):
    def test_the_setting_is_whole_minutes_or_the_default(self):
        self.assertEqual(run_budget_minutes_from_env(), 30)
        self.assertEqual(run_budget_minutes_from_env("  "), 30)
        self.assertEqual(run_budget_minutes_from_env(" 12 "), 12)
        self.set_env(GLASS_EARTH_RUN_BUDGET_MINUTES="25")
        self.assertEqual(run_budget_minutes_from_env(), 25)
        for bad in ("0", "-5", "2.5", "thirty", "301", "1e2"):
            with self.assertRaises(RunBudgetSettingError, msg=bad):
                run_budget_minutes_from_env(bad)

    def test_the_budget_counts_from_when_it_is_made(self):
        now = [1000.0]
        budget = RunBudget(30, clock=lambda: now[0])
        self.assertFalse(budget.used_up())
        now[0] += 30 * 60 - 1
        self.assertFalse(budget.used_up())
        now[0] += 1
        self.assertTrue(budget.used_up())
        for bad in (0, -1, 2.5, True, "30"):
            with self.assertRaises(RunBudgetSettingError, msg=repr(bad)):
                RunBudget(bad)

    def test_no_further_try_once_the_run_is_minutes_past_its_budget(self):
        now = [0.0]
        budget = RunBudget(30, clock=lambda: now[0])
        now[0] = 30 * 60
        self.assertTrue(budget.used_up())
        self.assertFalse(budget.no_time_for_another_try())
        now[0] = (30 + run_budget.RETRY_GRACE_MINUTES) * 60 - 1
        self.assertFalse(budget.no_time_for_another_try())
        now[0] += 1
        self.assertTrue(budget.no_time_for_another_try())
        self.assertGreaterEqual(run_budget.RETRY_GRACE_MINUTES, 1)

    def test_the_counts_line_names_run_time_only_when_it_happened(self):
        usual = counts_line(found=3, selected=3, skips={"daily cap": 1}, posted=2, failures=0, publishing=True)
        self.assertEqual(
            usual,
            "Questions: 3 found, 3 selected, 1 skipped (0 not open, 0 already forecast, 0 not due, "
            "1 daily cap), 2 posted, 0 failed.",
        )
        late = counts_line(found=3, selected=3, skips={"run time": 2}, posted=1, failures=0, publishing=True)
        self.assertIn("2 skipped (0 not open, 0 already forecast, 0 not due, 0 daily cap, 2 run time)", late)


class RunBudgetInARunTests(OfflineTestCase):
    """main.py as the tournament workflow runs it, with a clock the test moves."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-budget-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_DAILY_CAP_USD="5.00",
        )
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [binary_post(n) for n in range(1, 6)],
        }
        self.models.cost_by_model = dict(TYPICAL_COSTS)

    def run_main(self, checks_inside_budget=None):
        """One run. With checks_inside_budget=n the budget is used up from its n+1th check on."""
        import main

        def budget(minutes):
            calls = [0]

            def clock():
                calls[0] += 1
                # Call 1 is the budget's start; call k+1 is its kth check.
                return 0.0 if calls[0] <= 1 + checks_inside_budget else 10.0**6

            return RunBudget(minutes, clock=clock)

        patch = (
            mock.patch.object(main, "RunBudget", side_effect=budget)
            if checks_inside_budget is not None
            else contextlib.nullcontext()
        )
        # The bot's clock: 30 minutes after the SYNTHETIC questions opened
        # (2026-10-07 20:00 UTC), so the watchdog (watchdog.py, 60 minutes)
        # has nothing to say about questions left for the next run.
        thirty_minutes_in = mock.patch.object(
            main, "_utc_now", return_value=datetime(2026, 10, 7, 20, 30, tzinfo=timezone.utc)
        )
        with patch, thirty_minutes_in, contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run([])
                stop = None
            except SystemExit as error:
                stop = error
        return console.getvalue(), stop

    def test_a_run_past_its_budget_starts_nothing_more_says_so_and_the_next_run_takes_it(self):
        console, stop = self.run_main(checks_inside_budget=2)
        self.assertIsNone(stop, "questions left for the next run are a warning, not a failure")
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        alerts = self.read_jsonl("forecasts/alerts.jsonl")
        self.assertEqual([a["kind"] for a in alerts], ["left_for_next_run", "left_for_next_run"])
        self.assertEqual(
            alerts[0]["detail"], "3 question(s) not started: this run reached its time budget of 30 minutes"
        )
        self.assertEqual(alerts[0]["level"], "warning")
        self.assertIn("::warning title=Questions left for the next run::", console)
        self.assertIn("Run budget: this run starts no new question after 30 minutes", console)
        # Nothing was spent on them, and they are not recorded as cap skips.
        self.assertEqual({call["question_id"] for call in self.models.calls}, {70001, 70002})
        self.assertNotIn("skipped_daily_cap", {a["kind"] for a in alerts})

        # The next run, inside its budget, forecasts the three that were left.
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 5)
        self.assertNotIn("Questions left for the next run", console)

    def test_a_question_left_behind_that_closes_soon_is_an_error_alert_with_the_question(self):
        # All five close half an hour after the bot's clock (the batch reads
        # it, review finding 10): the three the budget leaves may be closed
        # before the next run reaches them, and each must say so.
        soon = (datetime(2026, 10, 7, 21, 0, tzinfo=timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for post in self.metaculus.posts_page["results"]:
            post["question"]["scheduled_close_time"] = soon
        console, stop = self.run_main(checks_inside_budget=2)
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        forecast = {f["question"] for f in self.metaculus.forecasts()}
        alerts = self.read_jsonl("forecasts/alerts.jsonl")
        closing = [a for a in alerts if a["kind"] == "left_closing_soon"]
        self.assertEqual({a["question_id"] for a in closing}, {70001, 70002, 70003, 70004, 70005} - forecast)
        self.assertEqual({a["level"] for a in closing}, {"error"})
        self.assertIn("scheduled to close within 45 minutes", closing[0]["detail"])
        self.assertIn("left_for_next_run", {a["kind"] for a in alerts})
        # An error alert fails the run on purpose, after the forecasts are in.
        self.assertIsNotNone(stop)
        self.assertIn("::error title=Question left for the next run closes soon::", console)

    def test_a_budget_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        self.set_env(GLASS_EARTH_RUN_BUDGET_MINUTES="soon")
        console, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_RUN_BUDGET_MINUTES"))
        self.assertEqual(self.models.calls, [])


class WorkflowTests(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.text = (WORKFLOWS / "run_bot_on_tournament.yaml").read_text(encoding="utf-8")

    def test_forecast_runs_queue_alone(self):
        self.assertEqual(re.findall(r"^\s*group:\s*(\S+)\s*$", self.text, re.M), ["glass-earth-forecast"])
        self.assertIn("cancel-in-progress: false", self.text)
        for path in WORKFLOWS.glob("*.yaml"):
            if path.name != "run_bot_on_tournament.yaml":
                self.assertNotIn("glass-earth-forecast", path.read_text(encoding="utf-8"), path.name)

    def test_the_time_limits_nest_and_the_commit_step_still_runs(self):
        job = int(re.search(r"^    timeout-minutes: (\d+)$", self.text, re.M).group(1))
        run_step = self.text[self.text.index("- name: Run bot"):]
        run_step = run_step[: run_step.index("- name:", 1)]
        step = int(re.search(r"^        timeout-minutes: (\d+)$", run_step, re.M).group(1))
        last_step = self.text[self.text.rindex("- name:"):]
        commit = int(re.search(r"^        timeout-minutes: (\d+)$", last_step, re.M).group(1))
        self.assertIn("if: always()", last_step)
        # The bot stops starting questions, then the step stops, then the job.
        self.assertLess(run_budget.DEFAULT_RUN_BUDGET_MINUTES + 10, step + 1)
        self.assertLessEqual(step + commit, job)
        self.assertLessEqual(job, 60)
        self.assertIn(
            "GLASS_EARTH_RUN_BUDGET_MINUTES: ${{ vars.GLASS_EARTH_RUN_BUDGET_MINUTES }}", run_step
        )
