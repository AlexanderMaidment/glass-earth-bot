"""
The season as settings (season.py): the tournaments and the prize values come
from repository variables, so a new season needs no code change, and the
day-1 listing test says whether the settings find it. The Spring tournament
here is SYNTHETIC, as are all questions, answers and costs; nothing reaches
the network.
"""

import contextlib
import io
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

from forecasting_tools import MetaculusClient

import season as season_module
from ledger import LedgerClient
from reforecast import MARKET_PULSE_POLICY, policy_for
from routing import is_high_value, prize_value_usd
from season import (
    Season,
    SeasonSettingError,
    listing_test,
    prize_values_setting,
    season_from_env,
    tournament_setting,
)
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS, binary_post

REPO = Path(__file__).resolve().parent.parent
SPRING = "spring-futureeval-2027"
SPRING_PRIZES = f"{SPRING}=50000/350, market-pulse-27q1=7500/65"
# When the SYNTHETIC questions opened (tests/test_bot_batch.py), and the bot's
# fake clock for a day-1 listing test: the next morning.
OPENED = datetime(2026, 10, 7, 20, 0, tzinfo=timezone.utc)
LISTED_AT = OPENED + timedelta(hours=13)


def spring_post(n: int) -> dict:
    post = binary_post(n)
    post["projects"]["tournament"] = [{"id": 88001, "slug": SPRING, "name": "SYNTHETIC Spring tournament"}]
    return post


class SettingsTests(OfflineTestCase):
    def test_unset_means_todays_tournaments_and_prize_table(self):
        for environ in ({}, {name: "  " for name in (
            season_module.SEASON_ENV, season_module.MINIBENCH_ENV,
            season_module.MARKET_PULSE_TOURNAMENT_ENV, season_module.PRIZES_ENV)}):
            season = season_from_env(environ)
            self.assertEqual(season.tournament, MetaculusClient.CURRENT_AI_COMPETITION_ID)
            self.assertEqual(season.minibench, "minibench")
            self.assertEqual(season.market_pulse, MetaculusClient.CURRENT_MARKET_PULSE_ID)
            self.assertEqual(season.prize_for(["fall-futureeval-2026"]), Decimal(50000) / Decimal(350))
            self.assertEqual(season.prize_for(["market-pulse-26q4"]), Decimal(7500) / Decimal(65))
            self.assertEqual(season.prize_for(["minibench-2026-11-02"]), Decimal(0))
            self.assertEqual(season.prize_for([]), Decimal(0))

    def test_a_tournament_is_a_number_or_a_slug(self):
        self.assertEqual(tournament_setting(" 33999 ", "X", 1), 33999)
        self.assertEqual(tournament_setting(SPRING, "X", 1), SPRING)
        self.assertEqual(tournament_setting(None, "X", "minibench"), "minibench")
        for bad in ("0", "Spring 2027", "https://www.metaculus.com/tournament/x/", "-x", "UPPER", "a,b"):
            with self.assertRaises(SeasonSettingError, msg=bad):
                tournament_setting(bad, "GLASS_EARTH_SEASON_TOURNAMENT", 1)

    def test_prize_values_read_amounts_pools_and_prefixes(self):
        found = prize_values_setting(f" {SPRING} = 50000 / 350 ;\n market-pulse-27q1=115.38,minibench*=1000/60, ")
        self.assertEqual(found[SPRING], Decimal(50000) / Decimal(350))
        self.assertEqual(found["market-pulse-27q1"], Decimal("115.38"))
        self.assertEqual(found["minibench*"], Decimal(1000) / Decimal(60))
        self.assertEqual(prize_values_setting(None), {})
        for bad in (
            "spring", "spring=", "=5", "spring=abc", "spring=-5", "spring=5/0", "spring=1e3",
            "Spring=5", "spring=5/", "a=1,a=2", "spring=5=6", "*=5",
        ):
            with self.assertRaises(SeasonSettingError, msg=bad):
                prize_values_setting(bad)

    def test_the_setting_adds_to_the_table_and_a_prefix_matches_every_round(self):
        season = season_from_env({season_module.PRIZES_ENV: f"{SPRING}=50000/350, minibench*=1000/60"})
        self.assertEqual(season.prize_for([SPRING]), Decimal(50000) / Decimal(350))
        self.assertEqual(season.prize_for(["fall-futureeval-2026"]), Decimal(50000) / Decimal(350))
        self.assertEqual(season.prize_for(["minibench-2027-01-11"]), Decimal(1000) / Decimal(60))
        # The largest of a question's tournaments counts.
        self.assertEqual(season.prize_for(["minibench-2027-01-11", SPRING]), Decimal(50000) / Decimal(350))

    def test_routing_reads_the_prize_values_from_the_setting(self):
        self.assertFalse(is_high_value(prize_value_usd([SPRING], 1.0)))
        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        self.assertTrue(is_high_value(prize_value_usd([SPRING], 1.0)))
        self.assertFalse(is_high_value(prize_value_usd([SPRING], 0.5)))
        self.assertTrue(is_high_value(prize_value_usd(["market-pulse-27q1"], None)))

    def test_one_forecast_and_market_pulse_follow_the_season_without_code(self):
        # Next season's slugs, with nothing set: by family.
        self.assertIsNone(policy_for([SPRING]))
        self.assertIsNone(policy_for(["minibench-2027-01-11"]))
        self.assertIs(policy_for(["market-pulse-27q1"]), MARKET_PULSE_POLICY)
        self.assertIsNone(policy_for(["market-pulse-27q1", SPRING]))
        self.assertIsNone(policy_for(["bot-testing-area"]))
        self.assertIsNone(policy_for(["metaculus-cup-spring-2027"]))
        # A season tournament whose slug belongs to no known family is named by the setting.
        odd = Season("bot-open-2027", "minibench", "pulse-2027", {})
        self.assertIsNone(policy_for(["bot-open-2027", "market-pulse-27q1"], odd))
        self.assertIs(policy_for(["pulse-2027"], odd), MARKET_PULSE_POLICY)

    def test_targets_keep_their_order_and_market_pulse_its_switch(self):
        season = season_from_env({season_module.SEASON_ENV: SPRING})
        self.assertEqual([t for _, t in season.targets(False)], [SPRING, "minibench"])
        self.assertEqual(
            season.targets(True)[-1], ("Market Pulse", MetaculusClient.CURRENT_MARKET_PULSE_ID)
        )
        self.assertEqual(season.url_for(SPRING), f"https://www.metaculus.com/tournament/{SPRING}/")


class ListingTestTests(OfflineTestCase):
    """listing_test with made-up listings: what passes and what fails."""

    class Q:
        def __init__(self, slugs, forecast=False, open_time=None):
            self.tournament_slugs = slugs
            self.already_forecasted = forecast
            self.open_time = open_time

    def setUp(self):
        super().setUp()
        self.season = Season(SPRING, "minibench", "market-pulse-27q1", {SPRING: Decimal(143)})

    def test_it_passes_when_the_season_lists_priced_questions(self):
        listings = {SPRING: [self.Q([SPRING]), self.Q([SPRING], True)], "minibench": [], "market-pulse-27q1": []}
        lines, problems = listing_test(self.season, listings.__getitem__, pulse_on=True)
        self.assertEqual(problems, [])
        self.assertEqual(
            lines[0].text(),
            f"Listing FutureEval ({SPRING}): 2 open question(s), 2 with a prize value, 1 already forecast; "
            f"tournament slugs seen: {SPRING}.",
        )
        self.assertEqual(len(lines), 3)
        self.assertEqual(len(listing_test(self.season, listings.__getitem__, pulse_on=False)[0]), 2)

    def test_it_fails_on_an_empty_season_an_unpriced_question_or_a_failed_listing(self):
        _, problems = listing_test(self.season, lambda target: [], pulse_on=False)
        self.assertEqual(len(problems), 1)
        self.assertIn("no open question", problems[0])

        unpriced = {SPRING: [self.Q([SPRING]), self.Q(["spring-other-2027"])], "minibench": []}
        _, problems = listing_test(self.season, unpriced.__getitem__, pulse_on=False)
        self.assertEqual(len(problems), 1)
        self.assertIn("1 of 2 season questions have no prize value", problems[0])

        def refuse(target):
            raise ConnectionError("SYNTHETIC: the reply's text must never show")

        lines, problems = listing_test(self.season, refuse, pulse_on=False)
        self.assertEqual(len(problems), 2)
        self.assertEqual(lines[0].text(), f"Listing FutureEval ({SPRING}): FAILED (ConnectionError).")
        self.assertNotIn("SYNTHETIC", " ".join(problems) + lines[0].text())

    def test_it_fails_when_the_newest_question_opened_over_a_week_ago(self):
        # L6, on a fake clock: last season's tournament may still list a few
        # long questions, all opened weeks before.
        now = datetime(2027, 1, 12, 9, 0, tzinfo=timezone.utc)

        def listed(*opened):
            questions = [self.Q([SPRING], open_time=moment) for moment in opened]
            return {SPRING: questions, "minibench": []}.__getitem__

        _, problems = listing_test(
            self.season, listed(now - timedelta(days=40), now - timedelta(days=8)), pulse_on=False, now=now
        )
        self.assertEqual(
            problems,
            [
                "the season tournament's newest open question opened 8 days ago, "
                "so GLASS_EARTH_SEASON_TOURNAMENT may name a past season"
            ],
        )
        # One question opened in the last week is enough; seven days is not yet stale.
        for newest in (now - timedelta(days=2), now - timedelta(days=7)):
            _, problems = listing_test(
                self.season, listed(now - timedelta(days=40), newest), pulse_on=False, now=now
            )
            self.assertEqual(problems, [])
        # A time without a zone is read as UTC; a question without an open time is not judged.
        naive = (now - timedelta(days=9)).replace(tzinfo=None)
        _, problems = listing_test(self.season, listed(naive), pulse_on=False, now=now)
        self.assertEqual(len(problems), 1)
        _, problems = listing_test(self.season, listed(None), pulse_on=False, now=now)
        self.assertEqual(problems, [])


class SeasonInARunTests(OfflineTestCase):
    """main.py as the tournament workflow runs it, pointed at a SYNTHETIC Spring tournament."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-season-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_DAILY_CAP_USD="0.50",
            # No part of this small cap is kept for side runs, so the forecast
            # run has all of it (the cap's two parts: tests/test_cap_split.py).
            GLASS_EARTH_SIDE_ALLOWANCE_USD="0",
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_SEASON_TOURNAMENT=SPRING,
        )
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [spring_post(n) for n in range(1, 11)],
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

    def list_only(self, now=LISTED_AT):
        """The day-1 listing test (--list-only) on the bot's fake clock."""
        import main

        with mock.patch.object(main, "_utc_now", return_value=now):
            return self.run_main(["--list-only"])

    def alert_kinds(self):
        path = Path("forecasts/alerts.jsonl")
        return [a["kind"] for a in self.read_jsonl(path)] if path.exists() else []

    def test_a_new_season_is_found_and_priced_by_settings_alone(self):
        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn(f"Season: FutureEval {SPRING} (GLASS_EARTH_SEASON_TOURNAMENT), MiniBench minibench", console)
        self.assertIn(SPRING, repr(self.metaculus.gets))
        self.assertNotIn(str(MetaculusClient.CURRENT_AI_COMPETITION_ID), repr(self.metaculus.gets))
        # High value, so each question may start in the reserve: two fit the cap.
        self.assertEqual(len(self.metaculus.forecasts()), 2)
        self.assertNotIn("no_prize_value", self.alert_kinds())
        self.assertNotIn("season_empty", self.alert_kinds())

    def test_a_season_without_a_prize_value_is_an_error_alert_not_a_silent_low_value(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        # Low value: the reserve is kept back, so only one question fits.
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertEqual(self.alert_kinds().count("no_prize_value"), 1)
        self.assertIn("::error title=Season questions have no prize value::", console)
        self.assertIn("GLASS_EARTH_PRIZE_VALUES", console)

    def test_an_empty_season_listing_is_said(self):
        self.metaculus.posts_page["results"] = []
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.alert_kinds(), ["season_empty"])
        self.assertIn("::warning title=Season tournament has no open question::", console)
        self.assertEqual(self.models.calls, [])

    def test_a_setting_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        for name, value in (
            ("GLASS_EARTH_SEASON_TOURNAMENT", "Spring 2027"),
            ("GLASS_EARTH_PRIZE_VALUES", "spring-futureeval-2027"),
            ("GLASS_EARTH_MARKET_PULSE_TOURNAMENT", "https://www.metaculus.com/tournament/x/"),
        ):
            with self.subTest(name=name):
                self.set_env(**{name: value})
                console, stop = self.run_main()
                self.assertTrue(str(stop.code).startswith(f"Stopped before forecasting: {name}"), stop.code)
                self.assertEqual(self.models.calls, [])
                self.assertEqual(self.metaculus.gets, [])
                self.set_env(**{name: SPRING if name.endswith("SEASON_TOURNAMENT") else ""})

    def test_the_day_one_listing_test_passes_and_touches_nothing(self):
        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        console, stop = self.list_only()
        self.assertIsNone(stop)
        self.assertIn(
            f"Listing FutureEval ({SPRING}): 10 open question(s), 10 with a prize value, 0 already forecast; "
            f"tournament slugs seen: {SPRING}.",
            console,
        )
        self.assertIn("Listing MiniBench (minibench): ", console)
        self.assertNotIn("Listing Market Pulse", console)
        self.assertIn("Listing test passed", console)
        self.assertEqual(self.models.calls, [])
        self.assertEqual(self.metaculus.posts, [])
        self.assertFalse(Path("forecasts").exists(), "the listing test writes no file")
        self.assertNotIn("SYNTHETIC", console)

    def test_the_day_one_listing_test_fails_on_a_stale_setting(self):
        # The prize table has no entry for the new season.
        console, stop = self.list_only()
        self.assertTrue(str(stop.code).startswith("Listing test failed: 10 of 10 season questions have no prize value"))
        # The tournament setting still names a season with nothing open.
        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        self.metaculus.posts_page["results"] = []
        console, stop = self.list_only()
        self.assertIn("has no open question: check GLASS_EARTH_SEASON_TOURNAMENT", str(stop.code))
        # Metaculus cannot be listed.
        with mock.patch.object(
            LedgerClient,
            "get_all_open_questions_from_tournament",
            side_effect=ConnectionError("SYNTHETIC: must not show"),
            create=True,
        ), mock.patch.object(
            MetaculusClient,
            "get_all_open_questions_from_tournament",
            side_effect=ConnectionError("SYNTHETIC: must not show"),
        ):
            console, stop = self.list_only()
        self.assertIn("could not be listed (ConnectionError)", str(stop.code))
        self.assertNotIn("SYNTHETIC", str(stop.code) + console)
        self.assertEqual(self.models.calls, [])

    def test_the_day_one_listing_test_fails_on_a_past_seasons_tournament(self):
        # L6, on the bot's fake clock: eight days after the SYNTHETIC
        # questions opened, the tournament looks like last season's; one day
        # after, it does not.
        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        console, stop = self.list_only(OPENED + timedelta(days=8))
        self.assertEqual(
            stop.code,
            "Listing test failed: the season tournament's newest open question opened 8 days ago, "
            "so GLASS_EARTH_SEASON_TOURNAMENT may name a past season.",
        )
        console, stop = self.list_only(OPENED + timedelta(days=1))
        self.assertIsNone(stop)
        self.assertIn("The rest of the day-1 checklist is in SEASON_DAY1.md.", console)
        self.assertEqual(self.models.calls, [])
        self.assertTrue(Path(__file__).resolve().parents[1].joinpath("SEASON_DAY1.md").exists())

    def test_the_listing_test_needs_no_model_key_and_no_ledger_key(self):
        import os

        self.set_env(GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES)
        for name in ("OPENROUTER_API_KEY", "GLASS_EARTH_LEDGER_KEY"):
            os.environ.pop(name, None)
        console, stop = self.list_only()
        self.assertIsNone(stop)
        self.assertIn("Listing test passed", console)


class WorkflowTests(OfflineTestCase):
    def test_the_workflows_pass_the_season_settings(self):
        names = (
            "GLASS_EARTH_SEASON_TOURNAMENT",
            "GLASS_EARTH_MINIBENCH_TOURNAMENT",
            "GLASS_EARTH_MARKET_PULSE_TOURNAMENT",
            "GLASS_EARTH_PRIZE_VALUES",
        )
        workflows = REPO / ".github" / "workflows"
        for file, wanted in (
            ("run_bot_on_tournament.yaml", names),
            ("listing_test.yaml", names),
            ("coverage_alert.yaml", names[:3]),
        ):
            text = (workflows / file).read_text(encoding="utf-8")
            for name in wanted:
                self.assertIn(f"{name}: ${{{{ vars.{name} }}}}", text, f"{file} must pass {name}")

    def test_the_listing_workflow_is_by_hand_read_only_and_holds_one_secret(self):
        text = (REPO / ".github" / "workflows" / "listing_test.yaml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", text)
        self.assertNotIn("schedule:", text)
        self.assertIn("contents: read", text)
        self.assertNotIn("contents: write", text)
        self.assertEqual(set(re.findall(r"secrets\.([A-Z_]+)", text)), {"METACULUS_TOKEN"})
        self.assertIn("python main.py --list-only", text)
        self.assertEqual(re.findall(r"^\s*group:\s*(\S+)\s*$", text, re.M), ["glass-earth-listing-test"])
        self.assertIn("timeout-minutes:", text)
