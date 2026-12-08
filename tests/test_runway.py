"""
L6: the credit runway alert, on fake clocks only: no test here reads the real
clock or waits on it. Every amount, key and question is SYNTHETIC; nothing
reaches the network.
"""

import contextlib
import io
import json
import unittest
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support
from support import OfflineTestCase, load_fixture
from test_credit import FAKE_KEY, key_report

import alerts
import credit

# The bot's fake clock: 30 minutes after the SYNTHETIC questions opened
# (2026-10-07 20:00 UTC), so the watchdog has nothing to say.
NOW = datetime(2026, 10, 7, 20, 30, tzinfo=timezone.utc)
TODAY = "2026-10-07"


def spend_line(day: str, cap_basis: str) -> str:
    """A SYNTHETIC model call as the spend log records it."""
    return json.dumps(
        {
            "event": "model_call",
            "utc_day": day,
            "model": "openrouter/openai/gpt-6.1-terra",
            "outcome": "ok",
            "cost_usd": cap_basis,
            "cap_basis_usd": cap_basis,
            "run_mode": "tournament",
            "recorded_at_utc": f"{day}T12:00:00Z",
        }
    )


def week_of_spending(per_day: str, today: str = TODAY) -> list[str]:
    """One line a day for the seven whole UTC days before today."""
    last = date.fromisoformat(today)
    return [spend_line((last - timedelta(days=n)).isoformat(), per_day) for n in range(1, 8)]


class RunwayTests(unittest.TestCase):
    def test_ten_days_of_credit_alert_and_twenty_do_not(self):
        burn = Decimal("1.50")
        self.assertEqual(
            credit.runway_warning(credit.Credit(Decimal("15.00"), Decimal("40")), burn),
            "OpenRouter credit runs short: US$15.0000 left on the bot's key covers 10.0 days at the last "
            "7 days' spending of US$1.5000 a day, under 14 days. Top up the key before it runs out.",
        )
        self.assertIsNone(credit.runway_warning(credit.Credit(Decimal("30.00"), Decimal("40")), burn))
        # Fourteen days is enough; a cent less is not, and it never shows as 14.0.
        self.assertIsNone(credit.runway_warning(credit.Credit(Decimal("21.00"), None), burn))
        short = credit.runway_warning(credit.Credit(Decimal("20.99"), None), burn)
        self.assertIn("covers 13.9 days", short)
        # Credit past its limit covers no day at all.
        self.assertIn("covers 0.0 days", credit.runway_warning(credit.Credit(Decimal("-0.50"), None), burn))

    def test_unknown_credit_or_no_spending_raises_nothing(self):
        unknown = credit.Credit(None, None, "the key check failed: ConnectionRefusedError")
        self.assertIsNone(credit.runway_warning(unknown, Decimal("1.00")))
        known = credit.Credit(Decimal("3.00"), Decimal("20"))
        self.assertIsNone(credit.runway_warning(known, None))
        self.assertIsNone(credit.runway_warning(known, Decimal("0")))

    def test_the_alert_is_an_error_raised_once_a_utc_day(self):
        self.assertEqual(alerts.KINDS["credit_runway"], ("error", "OpenRouter credit runs short"))
        self.assertIn("credit_runway", alerts.ONCE_A_DAY)
        self.assertEqual(alerts.safe_detail(credit.RUNWAY_DETAIL), credit.RUNWAY_DETAIL)


class DailyBurnTests(OfflineTestCase):
    def test_the_mean_of_the_seven_whole_days_before_today(self):
        log = Path("spend.jsonl")
        lines = week_of_spending("1.00") + [
            spend_line(TODAY, "50.00"),  # today is not a whole day yet
            spend_line("2026-09-29", "50.00"),  # eight days before: outside
            "{not json",
            json.dumps({"event": "model_call", "utc_day": "2026-10-01", "cap_basis_usd": "Unknown"}),
            json.dumps({"event": "model_call", "utc_day": "not a day", "cap_basis_usd": "9.00"}),
            json.dumps({"event": "model_call", "cap_basis_usd": "9.00"}),
            "",
        ]
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # A second log (a run on your own computer reads both) and a missing one.
        local = Path("spend.local.jsonl")
        local.write_text(spend_line("2026-10-06", "0.70") + "\n", encoding="utf-8")
        burn = credit.daily_burn([log, local, Path("missing.jsonl")], TODAY)
        self.assertEqual(burn, Decimal("7.70") / 7)
        self.assertEqual(burn, Decimal("1.1"))

    def test_no_spending_in_those_days_is_unknown_not_zero(self):
        log = Path("spend.jsonl")
        log.write_text(spend_line(TODAY, "3.00") + "\n" + spend_line("2026-09-20", "3.00") + "\n", encoding="utf-8")
        self.assertIsNone(credit.daily_burn([log], TODAY))
        self.assertIsNone(credit.daily_burn([Path("missing.jsonl")], TODAY))


class RunwayInARunTests(OfflineTestCase):
    """main.run as the workflows run it, on the bot's fake clock."""

    LINE = (
        "OpenRouter credit runs short: US$10.0000 left on the bot's key covers 10.0 days at the last "
        "7 days' spending of US$1.0000 a day, under 14 days. Top up the key before it runs out."
    )
    ERROR = (
        "::error title=OpenRouter credit runs short::Run: openrouter credit runs short: "
        "credit covers under 14 days at the last 7 days' spending"
    )

    def setUp(self):
        super().setUp()
        self.summary = Path(self._tmp.name) / "step_summary.md"
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY=FAKE_KEY,
            GITHUB_STEP_SUMMARY=str(self.summary),
            GLASS_EARTH_LEDGER_KEY=support.FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_ALERTS="true",
        )
        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page
        # US$1.00 a day for the seven days before the bot's day.
        Path("forecasts").mkdir()
        Path("forecasts/spend.jsonl").write_text("\n".join(week_of_spending("1.00")) + "\n", encoding="utf-8")

    def run_bot(self):
        import main

        with mock.patch.object(main, "_utc_now", return_value=NOW), contextlib.redirect_stdout(
            io.StringIO()
        ) as console:
            try:
                main.run(["--mode", "test_questions", "--max-questions", "1"])
                stop = None
            except SystemExit as error:
                stop = error
        self.assertNotIn(FAKE_KEY, console.getvalue())
        return console.getvalue(), stop

    def runway_alerts(self):
        return [a for a in self.read_jsonl("forecasts/alerts.jsonl") if a["kind"] == "credit_runway"]

    def test_ten_days_of_credit_alert_once_a_day_and_the_forecast_still_goes(self):
        self.openrouter_key.report = key_report("10.00", limit="40")
        console, stop = self.run_bot()
        self.assertIn(self.LINE, console)
        self.assertIn(self.ERROR, console)
        [alert] = self.runway_alerts()
        self.assertEqual((alert["level"], alert["utc_day"]), ("error", TODAY))
        # The forecast went first; then the new error alert ends the run with
        # a failing exit, so that GitHub emails the owner.
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertIn("(credit_runway)", str(stop.code))
        self.assertIn("**OpenRouter credit runs short.**", self.summary.read_text(encoding="utf-8"))
        # A later run the same UTC day says it again, records nothing new and ends normally.
        console, stop = self.run_bot()
        self.assertIn(self.LINE, console)
        self.assertNotIn(self.ERROR, console)
        self.assertIn("Raised earlier today and not recorded again: 1 credit_runway.", console)
        self.assertEqual(len(self.runway_alerts()), 1)
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 2)

    def test_twenty_days_of_credit_or_an_unknown_credit_raise_nothing(self):
        for report in (key_report("20.00", limit="40"), None):
            with self.subTest(report=report):
                self.openrouter_key.report = report
                console, stop = self.run_bot()
                self.assertIsNone(stop)
                self.assertNotIn("OpenRouter credit runs short", console)
                self.assertEqual(self.runway_alerts(), [])

    def test_a_check_that_fails_never_stops_the_run(self):
        self.openrouter_key.report = key_report("10.00", limit="40")
        with mock.patch.object(credit, "daily_burn", side_effect=RuntimeError("SYNTHETIC")):
            with self.assertLogs("main", level="WARNING") as logs:
                console, stop = self.run_bot()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertEqual(self.runway_alerts(), [])
        self.assertIn("The credit runway check was skipped: RuntimeError", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
