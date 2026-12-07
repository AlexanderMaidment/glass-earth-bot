"""
Degrade before skip (routing.py, main.py): a question the daily cap has no
room for at its usual cost is researched and forecast on a cheaper path when
that fits, with an alert, and skipped only when even that does not. All
questions, answers and costs are SYNTHETIC; nothing reaches the network.
"""

import contextlib
import io
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import main
import routing
from routing import SettingError, degrade_from_env
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS, binary_post, binary_question

OPUS = "openrouter/anthropic/claude-opus-5.5"
TERRA = "openrouter/openai/gpt-6.1-terra"
RESEARCH = "openrouter/openai/gpt-6.1-terra:online"
CHEAP_RESEARCH = "openrouter/openai/gpt-6-luna:online"
NO_ANSWER = "Reference class and base rate: SYNTHETIC.\nThe SYNTHETIC forecaster forgot its final line."
# SYNTHETIC costs: the usual path as in test_bot_batch, the cheaper path about a third of it.
COSTS = dict(TYPICAL_COSTS) | {CHEAP_RESEARCH: "0.02", TERRA: "0.019"}


def closing(post: dict, after: timedelta) -> dict:
    """The SYNTHETIC post, scheduled to close this long from now."""
    moment = datetime.now(timezone.utc) + after
    post["question"]["scheduled_close_time"] = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    return post


class SettingTests(OfflineTestCase):
    def test_on_unless_switched_off(self):
        self.assertTrue(degrade_from_env(""))
        self.assertTrue(degrade_from_env(" TRUE "))
        self.assertFalse(degrade_from_env("false"))
        self.assertTrue(routing.DEFAULT_DEGRADE)
        for bad in ("yes", "0", "off"):
            with self.assertRaises(SettingError, msg=bad):
                degrade_from_env(bad)

    def test_the_cheaper_reservation_is_a_share_of_the_usual_one(self):
        self.assertLess(routing.DEGRADED_RESERVATION_SHARE, Decimal("0.5"))
        self.assertGreater(routing.DEGRADED_RESERVATION_SHARE, Decimal("0"))

    def test_the_cheaper_path_does_not_fit_in_the_high_value_reserve_for_a_low_value_question(self):
        self.set_env(GLASS_EARTH_DEGRADE_BEFORE_SKIP="true")
        low_value = binary_question(1).model_copy(update={"tournament_slugs": ["minibench-2026-11-30"]})
        high_value = binary_question(2)
        # US$0.30 left of the cap, all of it inside the reserve.
        bot = self.make_bot(publish=False, skip=False, meter=self.make_meter(cap="0.30", reserve="0.30", dry_run=True))
        self.assertEqual(bot._route_for(low_value).action, "skip")
        self.assertIsNone(bot._degraded_route(low_value))
        route = bot._degraded_route(high_value)
        self.assertEqual((route.action, route.model), ("forecast", TERRA))
        self.assertEqual(route.reserved_usd, bot._question_reservation(high_value) * routing.DEGRADED_RESERVATION_SHARE)
        # Its worst case is the cheaper models', well under the usual one.
        usual = bot._worst_case_question_cost(high_value, OPUS)
        cheaper = bot._worst_case_question_cost(high_value, TERRA, main.DEGRADED_RESEARCH_MODEL)
        self.assertLess(cheaper, usual / 2)

    def test_no_fallback_forecaster_means_no_cheaper_path(self):
        self.set_env(GLASS_EARTH_DEGRADE_BEFORE_SKIP="true", GLASS_EARTH_FALLBACK_FORECASTER="off")
        bot = self.make_bot(publish=False, skip=False, meter=self.make_meter(cap="0.20", reserve="0.00", dry_run=True))
        self.assertIsNone(bot._degraded_route(binary_question(1)))
        self.assertIn("Degrade before skip: off", main.degrade_text(True, None, Decimal("0.27")))


class DegradeInARunTests(OfflineTestCase):
    """main.py as the tournament workflow runs it, with a cap only two usual questions fit."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-degrade-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            # US$0.80 leaves forecast runs US$0.50: US$0.30 of the cap is
            # kept for side runs (spend.py, tests/test_cap_split.py).
            GLASS_EARTH_DAILY_CAP_USD="0.80",
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_DEGRADE_BEFORE_SKIP="true",
        )
        # The questions close in an hour: before the daily cap resets and the
        # runs after it can reach them, so a skip would lose them.
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [closing(binary_post(n), timedelta(hours=1)) for n in range(1, 11)],
        }
        self.models.cost_by_model = dict(COSTS)

    def run_main(self):
        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run([])
                stop = None
            except SystemExit as error:
                stop = error
        return console.getvalue(), stop

    def alerts(self, kind):
        return [a for a in self.read_jsonl("forecasts/alerts.jsonl") if a["kind"] == kind]

    def test_the_cheaper_path_comes_before_a_skip_and_says_so(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Degrade before skip: on (GLASS_EARTH_DEGRADE_BEFORE_SKIP).", console)
        posted = len(self.metaculus.forecasts())
        degraded = self.alerts("degraded")
        skipped = {a["question_id"] for a in self.alerts("skipped_daily_cap")}
        # Two questions fit at the usual cost, as before; more are forecast
        # on the cheaper path; the rest, which fit neither way, are skipped.
        self.assertGreater(posted, 2)
        self.assertEqual(len(degraded), posted - 2)
        self.assertEqual(posted + len(skipped), 10)
        self.assertGreater(len(skipped), 0, "the cap still stops the run somewhere")
        for alert in degraded:
            self.assertEqual(alert["level"], "warning")
            self.assertIn("forecast on the cheaper path: research by openai/gpt-6-luna:online", alert["detail"])
            self.assertIn("forecast by openai/gpt-6.1-terra", alert["detail"])
        # Every degraded question was researched, by the cheaper model, and never met Opus.
        for question_id in {a["question_id"] for a in degraded}:
            models = [c["model"] for c in self.models.calls if c["question_id"] == question_id]
            self.assertEqual(models.count(CHEAP_RESEARCH), 1, models)
            self.assertIn(TERRA, models)
            self.assertNotIn(OPUS, models)
            self.assertNotIn(RESEARCH, models)
        # The published comment and the sealed record name the cheaper path.
        comments = [str(body) for url, body in self.metaculus.posts if "comment" in url]
        self.assertEqual(sum("on the cheaper path" in text for text in comments), len(degraded))
        records = self.sealed_records()
        self.assertEqual(sum("cheaper path" in str(r.get("combined_by")) for r in records), len(degraded))
        # The record's one model field names the model that forecast on that path.
        for record in records:
            if "cheaper path" in str(record.get("combined_by")):
                self.assertEqual(record["forecaster_model"], "openai/gpt-6.1-terra")
        # The day's spend stays inside the cap.
        spent = sum(Decimal(str(c)) for c in self.costs_reported())
        self.assertLessEqual(spent, Decimal("0.50"))

    def costs_reported(self):
        return [COSTS.get(call["model"], "0") for call in self.models.calls]

    def test_a_question_that_stays_open_past_the_cap_reset_waits_for_the_usual_path(self):
        # Five days of room: a skip today loses nothing, and the question
        # should get the usual path after the reset, not the cheaper one now.
        self.metaculus.posts_page["results"] = [closing(binary_post(n), timedelta(days=5)) for n in range(1, 11)]
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        self.assertEqual(self.alerts("degraded"), [])
        self.assertEqual(len({a["question_id"] for a in self.alerts("skipped_daily_cap")}), 8)
        self.assertNotIn(CHEAP_RESEARCH, [c["model"] for c in self.models.calls])

    def test_only_the_questions_closing_soon_take_the_cheaper_path(self):
        # Four close in an hour, six in five days. The soonest go first: two
        # at the usual cost, two on the cheaper path; the six that can wait
        # are skipped today.
        self.metaculus.posts_page["results"] = [
            closing(binary_post(n), timedelta(hours=1) if n <= 4 else timedelta(days=5)) for n in range(1, 11)
        ]
        console, stop = self.run_main()
        self.assertIsNone(stop)
        soon = {70000 + n for n in range(1, 5)}
        degraded = {a["question_id"] for a in self.alerts("degraded")}
        skipped = {a["question_id"] for a in self.alerts("skipped_daily_cap")}
        self.assertTrue(degraded)
        self.assertLessEqual(degraded, soon)
        self.assertGreaterEqual(skipped, {70000 + n for n in range(5, 11)})

    def test_closing_before_the_cap_resets_is_by_the_scheduled_close(self):
        now = datetime(2026, 12, 14, 23, 50, tzinfo=timezone.utc)
        question = binary_question(1)
        for close, expected in (
            (now + timedelta(minutes=5), True),
            (datetime(2026, 12, 15, 2, 0, tzinfo=timezone.utc), True),  # reset plus the margin
            (datetime(2026, 12, 15, 2, 1, tzinfo=timezone.utc), False),
            (now + timedelta(days=5), False),
            (None, False),
            (datetime(2026, 12, 14, 23, 55), True),  # no zone: Metaculus means UTC
        ):
            with self.subTest(close=close):
                asked = question.model_copy(update={"close_time": close})
                self.assertEqual(main._closes_before_the_cap_resets(asked, now), expected)

    def test_switched_off_it_skips_as_before(self):
        self.set_env(GLASS_EARTH_DEGRADE_BEFORE_SKIP="false")
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        self.assertEqual(self.alerts("degraded"), [])
        self.assertEqual(len({a["question_id"] for a in self.alerts("skipped_daily_cap")}), 8)
        self.assertIn("Degrade before skip: off (GLASS_EARTH_DEGRADE_BEFORE_SKIP).", console)

    def test_a_cheaper_forecast_that_fails_fails_the_question_and_goes_no_further(self):
        def answer(model, prompt, n):
            if model == TERRA:
                return NO_ANSWER
            return type(self.models).default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        # With alerts off, failed questions end the run as they always did.
        with self.assertRaises(RuntimeError):
            self.run_main()
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        failed = self.alerts("question_failed")
        self.assertGreater(len(failed), 0)
        # The cheaper model had its tries; no third model was called.
        self.assertEqual({c["model"] for c in self.models.forecast_calls}, {OPUS, TERRA})

    def test_a_setting_the_bot_cannot_use_stops_the_run(self):
        self.set_env(GLASS_EARTH_DEGRADE_BEFORE_SKIP="maybe")
        console, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_DEGRADE_BEFORE_SKIP"))
        self.assertEqual(self.models.calls, [])

    def test_the_workflow_passes_the_setting(self):
        text = (
            Path(main.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn("GLASS_EARTH_DEGRADE_BEFORE_SKIP: ${{ vars.GLASS_EARTH_DEGRADE_BEFORE_SKIP }}", text)
