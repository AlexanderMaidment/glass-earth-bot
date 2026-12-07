"""
Alerts (alerts.py): every skip, every failed question and every listing that
fails is said inside the run, recorded in forecasts/alerts.jsonl, and ends a
live run on GitHub Actions with a failing exit code once per UTC day. All
questions, answers and costs are SYNTHETIC; nothing reaches the network.
"""

import contextlib
import io
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import alerts
from alerts import AlertBook, AlertSettingError, alerts_enabled_from_env, safe_detail
from ledger import LedgerClient
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS, binary_post

RESEARCH_MODEL = "openrouter/openai/gpt-6.1-terra:online"
DAY_ONE = datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc)
DAY_TWO = datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc)


class AlertBookTests(OfflineTestCase):
    def book(self, **kwargs):
        said = []
        kwargs.setdefault("path", Path("forecasts/alerts.jsonl"))
        kwargs.setdefault("github_actions", True)
        kwargs.setdefault("enabled", True)
        kwargs.setdefault("clock", lambda: DAY_ONE)
        return AlertBook(out=said.append, **kwargs), said

    def test_an_alert_is_said_at_once_and_written_with_no_question_text(self):
        book, said = self.book(run_mode="tournament")
        book.add(
            "skipped_daily_cap",
            question_id=70001,
            post_id=7001,
            url="https://www.metaculus.com/questions/7001/synthetic-title-words/",
            detail="daily cap: US$0.1000 left; a question needs US$0.2700 to start",
        )
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("::error title=Question skipped by the daily cap::Question 70001 "))
        # The address is cut to the question number: the title words never show.
        self.assertNotIn("synthetic-title-words", said[0])
        (line,) = self.read_jsonl("forecasts/alerts.jsonl")
        self.assertEqual(line["kind"], "skipped_daily_cap")
        self.assertEqual(line["level"], "error")
        self.assertEqual(line["question_id"], 70001)
        self.assertEqual(line["url"], "https://www.metaculus.com/questions/7001/")
        self.assertEqual(line["utc_day"], "2026-12-06")
        self.assertTrue(line["new_today"])
        self.assertNotIn("synthetic-title-words", str(line))

    def test_the_same_question_and_kind_are_new_once_per_utc_day_across_runs(self):
        first, _ = self.book()
        self.assertTrue(first.add("question_failed", question_id=1, detail="RuntimeError").new_today)
        self.assertFalse(first.add("question_failed", question_id=1, detail="ValueError").new_today)
        self.assertTrue(first.add("question_failed", question_id=2, detail="RuntimeError").new_today)
        self.assertTrue(first.add("skipped_daily_cap", question_id=1).new_today)
        later_run, _ = self.book()
        self.assertFalse(later_run.add("question_failed", question_id=1).new_today)
        next_day, _ = self.book(clock=lambda: DAY_TWO)
        self.assertTrue(next_day.add("question_failed", question_id=1).new_today)

    def test_run_level_alerts_are_told_apart_by_their_detail(self):
        book, _ = self.book()
        self.assertTrue(book.add("listing_failed", detail="33121: ConnectionError").new_today)
        self.assertTrue(book.add("listing_failed", detail="minibench: ConnectionError").new_today)
        self.assertFalse(book.add("listing_failed", detail="33121: ConnectionError").new_today)

    def test_a_new_error_ends_a_live_github_run_and_nothing_else_does(self):
        book, _ = self.book()
        self.assertIsNone(book.finish())
        book.add("fallback_forecaster", question_id=5, detail="openai/gpt-6.1-terra")
        self.assertIsNone(book.finish(), "a warning never fails a run")
        book.add("question_failed", question_id=5, detail="RuntimeError")
        message = book.finish()
        self.assertTrue(message.startswith(alerts.EXIT_START))
        self.assertIn("question_failed", message)
        # The same alert again later that day: said and recorded, no failure.
        again, said = self.book()
        again.add("question_failed", question_id=5, detail="RuntimeError")
        self.assertEqual(len(said), 1)
        self.assertIsNone(again.finish())

    def test_no_failing_exit_off_github_in_a_dry_run_or_when_switched_off(self):
        for kwargs in ({"github_actions": False}, {"dry_run": True}, {"enabled": False}):
            with self.subTest(kwargs):
                with tempfile.TemporaryDirectory() as folder:
                    book, said = self.book(path=Path(folder) / "alerts.jsonl", **kwargs)
                    book.add("question_failed", question_id=9, detail="RuntimeError")
                    self.assertIsNone(book.finish())
                    self.assertEqual(len(book.alerts), 1)
                    # Workflow commands are for GitHub's console only.
                    self.assertEqual(len(said), 1 if kwargs != {"github_actions": False} else 0)

    def test_finish_lists_every_alert_on_the_summary_page(self):
        book, _ = self.book()
        book.add("skipped_daily_cap", question_id=1)
        book.add("fallback_forecaster", question_id=2, detail="openai/gpt-6.1-terra")
        book.finish("summary.md")
        text = Path("summary.md").read_text(encoding="utf-8")
        self.assertIn("Alerts: 2 (1 fallback_forecaster, 1 skipped_daily_cap).", text)
        self.assertIn("- error: Question 1: question skipped by the daily cap", text)
        self.assertIn("- warning: Question 2: fallback forecaster used: openai/gpt-6.1-terra", text)

    def test_details_are_one_short_plain_line(self):
        self.assertEqual(safe_detail("a\nb\tc"), "a b c")
        self.assertEqual(safe_detail("<script>`x`"), "?script??x?")
        self.assertEqual(len(safe_detail("x" * 1000)), alerts.MAX_DETAIL_CHARS)
        self.assertIsNone(safe_detail(None))
        self.assertIsNone(safe_detail("   "))

    def test_an_unknown_kind_is_refused(self):
        book, _ = self.book()
        with self.assertRaises(ValueError):
            book.add("made_up_kind")

    def test_an_unreadable_alerts_file_never_stops_an_alert(self):
        Path("forecasts").mkdir()
        Path("forecasts/alerts.jsonl").write_text("not json\n{\"utc_day\": 5}\n", encoding="utf-8")
        book, said = self.book()
        self.assertTrue(book.add("question_failed", question_id=1).new_today)
        self.assertEqual(len(said), 1)

    def test_the_setting_is_true_false_or_unset(self):
        self.assertTrue(alerts_enabled_from_env(""))
        self.assertTrue(alerts_enabled_from_env(" TRUE "))
        self.assertFalse(alerts_enabled_from_env("false"))
        with self.assertRaises(AlertSettingError):
            alerts_enabled_from_env("yes")


class AlertsInARunTests(OfflineTestCase):
    """main.py as the tournament workflow runs it, with SYNTHETIC questions."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-alerts-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GITHUB_STEP_SUMMARY="summary.md",
        )
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [binary_post(n) for n in range(1, 11)],
        }
        self.models.cost_by_model = dict(TYPICAL_COSTS)

    def run_main(self, argv=()):
        import main

        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run(list(argv))
                stop = None
            except SystemExit as error:
                stop = error
        return console.getvalue(), stop

    def alert_lines(self, path="forecasts/alerts.jsonl"):
        return self.read_jsonl(path)

    def test_every_cap_skip_alerts_in_the_run_and_fails_it_once_a_day(self):
        # US$0.80 leaves forecast runs US$0.50: US$0.30 of the cap is kept
        # for side runs (spend.py, tests/test_cap_split.py).
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="0.80")
        console, stop = self.run_main()
        posted = len(self.metaculus.forecasts())
        self.assertEqual(posted, 2)
        skipped = [a for a in self.alert_lines() if a["kind"] == "skipped_daily_cap"]
        # 8 questions did not fit, in the FutureEval pass and again in the
        # MiniBench pass (the fake serves the same page for both).
        self.assertEqual(len(skipped), 16)
        self.assertEqual(sum(a["new_today"] for a in skipped), 8)
        self.assertEqual({a["question_id"] for a in skipped}, {70000 + n for n in range(3, 11)})
        self.assertEqual(console.count("::error title=Question skipped by the daily cap::"), 16)
        self.assertIsNotNone(stop, "a new skip ends the run with a failing exit code")
        self.assertTrue(str(stop.code).startswith("Alert: 8 new error-level alert(s)"))
        self.assertIn("Alerts: 16 (16 skipped_daily_cap).", console)
        self.assertIn("question skipped by the daily cap", Path("summary.md").read_text(encoding="utf-8"))
        # The forecasts made before the skips are in the ledger all the same.
        self.assertEqual(len(self.sealed_records()), 2)

        # A later run the same day skips the same questions: alerts, no failure.
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(console.count("::error title=Question skipped by the daily cap::"), 16)
        self.assertEqual(len(self.metaculus.forecasts()), posted)

    def test_a_failed_question_alerts_with_its_error_type_only(self):
        # A cap with room for every failed call here at its worst case, so the
        # model is not rested as well (tests/test_failed_calls.py tests that).
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="20.00")
        self.models.fail_models = {RESEARCH_MODEL}
        self.metaculus.posts_page["results"] = [binary_post(1)]
        console, stop = self.run_main()
        failed = [a for a in self.alert_lines() if a["kind"] == "question_failed"]
        self.assertEqual([a["question_id"] for a in failed], [70001, 70001])
        self.assertIn("RuntimeError", failed[0]["detail"])
        self.assertNotIn("SYNTHETIC", str(failed), "an alert never holds an error's message")
        self.assertIn("::error title=Question failed::Question 70001", console)
        self.assertTrue(str(stop.code).startswith("Alert: 1 new error-level alert(s) in this run (question_failed)"))
        # The spend line and the alert count still print after a failure.
        self.assertIn("Spend (UTC day", console.split("Question failed")[-1])
        self.assertIn("Alerts: 2 (2 question_failed).", console)

        # The same question failing again that day: an alert, no failing exit.
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("::error title=Question failed::Question 70001", console)

    def test_with_alerts_off_a_failed_question_ends_the_run_as_before(self):
        self.set_env(GLASS_EARTH_ALERTS="false", GLASS_EARTH_DAILY_CAP_USD="20.00")
        self.models.fail_models = {RESEARCH_MODEL}
        self.metaculus.posts_page["results"] = [binary_post(1)]
        import main

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                main.run([])
        self.assertEqual(len(self.alert_lines()), 2)

    def test_a_tournament_that_cannot_be_listed_alerts_and_the_next_one_still_runs(self):
        import main

        real = LedgerClient.get_all_open_questions_from_tournament
        first_target = main.MetaculusClient.CURRENT_AI_COMPETITION_ID

        def listing(client, tournament_id, *args, **kwargs):
            if tournament_id == first_target:
                raise ConnectionError("SYNTHETIC: the listing failed")
            return real(client, tournament_id, *args, **kwargs)

        with mock.patch.object(LedgerClient, "get_all_open_questions_from_tournament", listing):
            console, stop = self.run_main()
        (alert,) = [a for a in self.alert_lines() if a["kind"] == "listing_failed"]
        self.assertEqual(alert["detail"], f"{first_target}: ConnectionError")
        self.assertIsNone(alert["question_id"])
        self.assertIn(
            f"::error title=Tournament could not be listed::Run: tournament could not be listed: {first_target}: ConnectionError",
            console,
        )
        # MiniBench was still listed and forecast.
        self.assertEqual(len(self.metaculus.forecasts()), 10)
        self.assertTrue(str(stop.code).startswith("Alert:"))

    def test_alerts_off_keeps_the_lines_and_drops_the_failing_exit(self):
        # As above: US$0.50 of this cap for the forecast run.
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="0.80", GLASS_EARTH_ALERTS="false")
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.alert_lines()), 16)
        self.assertIn("::error title=Question skipped by the daily cap::", console)

    def test_a_dry_run_records_alerts_in_its_own_ignored_file_and_never_fails(self):
        console, stop = self.run_main(["--dry-run", "--daily-cap-usd", "0.50"])
        self.assertIsNone(stop)
        self.assertFalse(Path("forecasts/alerts.jsonl").exists())
        local = self.alert_lines("forecasts/dry_run/alerts.jsonl")
        self.assertTrue(local)
        self.assertTrue(all(a["dry_run"] for a in local))

    def test_a_setting_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        self.set_env(GLASS_EARTH_ALERTS="loud")
        console, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_ALERTS"))
        self.assertEqual(self.models.calls, [])

    def test_a_clean_run_has_no_alerts_and_no_file(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Alerts: none.", console)
        self.assertFalse(Path("forecasts/alerts.jsonl").exists())
