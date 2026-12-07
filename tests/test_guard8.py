"""
Plan guard 8 in a whole run: one unreadable line in the spend log no longer
stops a forecast run. The line is skipped, counted against today's cap, and
raised as an alert (spend.py, main.py). The workflow half of the guard, the
offline suite on pushes and not before a forecast run, is in test_safety.py.
All questions, answers and costs are SYNTHETIC; nothing reaches the network.
"""

from decimal import Decimal
from pathlib import Path

from test_comments import RunCase

SPEND_LOG = Path("forecasts/spend.jsonl")


class UnreadableSpendLineInARunTests(RunCase):
    def spoil_the_spend_log(self):
        SPEND_LOG.parent.mkdir(parents=True, exist_ok=True)
        SPEND_LOG.write_text('{"utc_day": "2026-12-06", "cap_basis_usd": \n', encoding="utf-8")

    def test_the_run_still_forecasts_and_says_which_line(self):
        self.spoil_the_spend_log()
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        alerts = self.alerts("spend_line_unreadable")
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["level"], "error")
        self.assertIn("line 1 of forecasts/spend.jsonl cannot be read", alerts[0]["detail"])
        self.assertIn("counted as US$0.2700 of today's cap", alerts[0]["detail"])
        # The line is still there (records are only ever appended) and the run's own spend follows it.
        lines = SPEND_LOG.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], '{"utc_day": "2026-12-06", "cap_basis_usd": ')
        self.assertGreater(len(lines), 1)

    def test_the_line_is_counted_so_the_cap_stops_the_run_sooner(self):
        # A cap of US$0.80 leaves forecast runs US$0.50 (US$0.30 is kept for
        # side runs, spend.py), which has room for a question's reservation
        # (US$0.27) on a clean day (SYNTHETIC calls cost next to nothing, so
        # all three run). With the line counted as US$0.27, US$0.23 is left:
        # no room.
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="0.80", GLASS_EARTH_HIGH_VALUE_RESERVE_USD="0")
        console, stop = self.run_main()
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        for name in ("spend.jsonl", "ledger.jsonl", "sealed_boxes.jsonl", "alerts.jsonl"):
            Path("forecasts", name).unlink(missing_ok=True)
        self.metaculus.posts.clear()
        self.spoil_the_spend_log()
        console, stop = self.run_main()
        self.assertEqual(len(self.metaculus.forecasts()), 0)
        self.assertEqual(len({a["question_id"] for a in self.alerts("skipped_daily_cap")}), 3)
        self.assertLess(Decimal("0.50") - Decimal("0.27"), Decimal("0.27"))

    def test_with_alerts_on_it_ends_the_run_with_a_failing_exit_after_forecasting(self):
        self.set_env(GLASS_EARTH_ALERTS="true")
        self.spoil_the_spend_log()
        console, stop = self.run_main()
        self.assertIsNotNone(stop)
        self.assertTrue(str(stop.code).startswith("Alert:"), stop.code)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
