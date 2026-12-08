"""
H1: routing picks a path, never a skip, while the cap has room for the
question. The table below runs each kind of question a tournament run meets
against what is left of the cap. "Room" is what the question needs on its
usual path: its reservation, and for a low-value question the reserve kept
for high-value ones as well.

MiniBench counts as high value while GLASS_EARTH_MINIBENCH_FULL_VALUE is true
(season.py). As a low-value question it needed the reserve too, so it was
shut out while the cap still had room for it: 26 MiniBench questions were
lost that way in one round (measured, loss audit). All questions and amounts
are SYNTHETIC; nothing reaches the network.
"""

import asyncio
import unittest
from decimal import Decimal
from pathlib import Path

import main
import routing
from routing import HIGH_VALUE_THRESHOLD_USD, choose_route, is_high_value, prize_value_usd
from season import Season, SeasonSettingError, describe, season_from_env, switch_setting
from support import OfflineTestCase
from test_bot_batch import binary_question

FUTUREEVAL = "fall-futureeval-2026"
MINIBENCH_ROUND = "minibench-2026-12-14"
PULSE = "market-pulse-26q4"
CUP = "metaculus-cup-fall-2026"
OPUS = routing.DEFAULT_FORECASTER
FABLE = routing.HIGH_VALUE_FORECASTER
RESERVATION = Decimal("0.27")
RESERVE = Decimal("1.00")
CAP = Decimal("4.30")
FABLE_WORST_CASE = Decimal("0.90")  # SYNTHETIC

# kind: (tournament slugs, weight)
KINDS = {
    "FutureEval, weight 1": ([FUTUREEVAL], 1.0),
    "FutureEval, weight 0.5": ([FUTUREEVAL], 0.5),
    "MiniBench round": ([MINIBENCH_ROUND], 1.0),
    "MiniBench, season slug": (["minibench"], 1.0),
    "Market Pulse": ([PULSE], 1.0),
    "no prize (Cup, test area)": ([CUP], 1.0),
}
# Left of the cap: plenty; the reservation and the reserve; half the reserve
# short of that; the reservation alone; a cent less; nothing.
LEFTS = (
    CAP,
    RESERVATION + RESERVE,
    RESERVATION + RESERVE / 2,
    RESERVATION,
    RESERVATION - Decimal("0.01"),
    Decimal("0"),
)
# The path at each of LEFTS, as the 14 Dec round would run: Fable off.
EXPECTED_WITH_THE_SWITCH = {
    "FutureEval, weight 1": ["Opus", "Opus", "Opus", "Opus", "skip", "skip"],
    "FutureEval, weight 0.5": ["Opus", "Opus", "skip", "skip", "skip", "skip"],
    "MiniBench round": ["Opus", "Opus", "Opus", "Opus", "skip", "skip"],
    "MiniBench, season slug": ["Opus", "Opus", "Opus", "Opus", "skip", "skip"],
    "Market Pulse": ["Opus", "Opus", "Opus", "Opus", "skip", "skip"],
    "no prize (Cup, test area)": ["Opus", "Opus", "skip", "skip", "skip", "skip"],
}


def season(full_value: bool) -> Season:
    return Season(
        FUTUREEVAL,
        "minibench",
        PULSE,
        {FUTUREEVAL: Decimal(50000) / Decimal(350), PULSE: Decimal(7500) / Decimal(65)},
        minibench_full_value=full_value,
    )


def value(kind: str, full_value: bool) -> Decimal:
    slugs, weight = KINDS[kind]
    return prize_value_usd(slugs, weight, season(full_value))


def route(kind: str, left: Decimal, full_value: bool, fable: bool = False) -> routing.Route:
    return choose_route(
        value_usd=value(kind, full_value),
        default_question_usd=RESERVATION,
        high_value_question_usd=FABLE_WORST_CASE,
        spent_today_usd=CAP - left,
        cap_usd=CAP,
        reserve_usd=RESERVE,
        use_high_value_model=fable,
    )


def path(chosen: routing.Route) -> str:
    if chosen.action == "skip":
        return "skip"
    return {OPUS: "Opus", FABLE: "Fable"}[chosen.model]


class PathTable(unittest.TestCase):
    def test_no_kind_maps_to_a_skip_while_the_cap_has_room(self):
        for full_value in (False, True):
            for fable in (False, True):
                for kind in KINDS:
                    needs = RESERVATION if is_high_value(value(kind, full_value)) else RESERVATION + RESERVE
                    for left in LEFTS:
                        chosen = route(kind, left, full_value, fable)
                        with self.subTest(kind=kind, left=left, full_value=full_value, fable=fable):
                            self.assertEqual(chosen.action == "forecast", left >= needs)
                            if chosen.action == "forecast":
                                self.assertIn(chosen.model, (OPUS, FABLE))

    def test_the_table_for_the_14_december_round(self):
        got = {kind: [path(route(kind, left, True)) for left in LEFTS] for kind in KINDS}
        self.assertEqual(got, EXPECTED_WITH_THE_SWITCH)

    def test_with_the_switch_off_minibench_is_skipped_with_room_for_its_reservation(self):
        # The loss H1 removes: room for the question, but not beside the reserve.
        left = RESERVATION + RESERVE / 2
        for kind in ("MiniBench round", "MiniBench, season slug"):
            with self.subTest(kind=kind):
                self.assertEqual(path(route(kind, left, False)), "skip")
                self.assertEqual(path(route(kind, left, True)), "Opus")

    def test_the_switch_changes_minibench_only(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                if kind.startswith("MiniBench"):
                    self.assertFalse(is_high_value(value(kind, False)))
                    self.assertEqual(value(kind, True), HIGH_VALUE_THRESHOLD_USD)
                else:
                    self.assertEqual(value(kind, False), value(kind, True))

    def test_minibench_keeps_a_larger_value_and_any_weight_counts_in_full(self):
        rich = Season(FUTUREEVAL, "minibench", PULSE, {"minibench*": Decimal(250)}, minibench_full_value=True)
        self.assertEqual(prize_value_usd([MINIBENCH_ROUND], 1.0, rich), Decimal(250))
        low_weight = prize_value_usd([MINIBENCH_ROUND], 0.25, season(True))
        self.assertTrue(is_high_value(low_weight))

    def test_a_question_in_minibench_and_a_season_tournament_keeps_the_season_value(self):
        both = prize_value_usd([FUTUREEVAL, MINIBENCH_ROUND], 1.0, season(True))
        self.assertEqual(both, Decimal(50000) / Decimal(350))


class FableBesideTheLift(unittest.TestCase):
    """Review finding 3: the lift keeps a MiniBench question from a skip; it never sends one to Fable."""

    def test_only_a_minibench_question_is_lifted(self):
        self.assertTrue(routing.lifted_to_full_value(*KINDS["MiniBench round"], season(True)))
        self.assertFalse(routing.lifted_to_full_value(*KINDS["MiniBench round"], season(False)))
        self.assertFalse(routing.lifted_to_full_value(*KINDS["FutureEval, weight 1"], season(True)))

    def test_with_fable_on_a_lifted_question_keeps_opus_and_no_prize_is_made_up(self):
        chosen = choose_route(
            value_usd=value("MiniBench round", True),
            default_question_usd=RESERVATION,
            high_value_question_usd=FABLE_WORST_CASE,
            spent_today_usd=Decimal("0"),
            cap_usd=CAP,
            reserve_usd=RESERVE,
            use_high_value_model=True,
            full_value_minibench=True,
        )
        self.assertEqual(path(chosen), "Opus")
        self.assertIn("MiniBench at full value (GLASS_EARTH_MINIBENCH_FULL_VALUE)", chosen.reason)
        self.assertNotIn("US$100", chosen.reason)
        self.assertEqual(path(route("FutureEval, weight 1", CAP, True, fable=True)), "Fable")


class TheSwitch(OfflineTestCase):
    def test_off_unless_set_true(self):
        self.assertFalse(switch_setting(None, "X"))
        self.assertFalse(switch_setting("", "X"))
        self.assertFalse(switch_setting("false", "X"))
        self.assertTrue(switch_setting(" TRUE ", "X"))
        for bad in ("yes", "1", "on"):
            with self.assertRaises(SeasonSettingError, msg=bad):
                switch_setting(bad, "GLASS_EARTH_MINIBENCH_FULL_VALUE")
        self.assertFalse(season_from_env({}).minibench_full_value)
        self.assertTrue(season_from_env({"GLASS_EARTH_MINIBENCH_FULL_VALUE": "true"}).minibench_full_value)

    def test_a_value_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="yes")
        with self.assertRaises(SystemExit) as stop:
            main.run(["--dry-run"])
        self.assertTrue(
            str(stop.exception.code).startswith("Stopped before forecasting: GLASS_EARTH_MINIBENCH_FULL_VALUE"),
            stop.exception.code,
        )
        self.assertEqual(self.models.calls, [])

    def test_the_run_log_says_when_it_is_on(self):
        self.assertIn("MiniBench minibench at full value (GLASS_EARTH_MINIBENCH_FULL_VALUE)", describe(season(True), False))
        self.assertNotIn("full value", describe(season(False), False))

    def test_the_tournament_workflow_passes_it(self):
        workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        self.assertIn(
            "GLASS_EARTH_MINIBENCH_FULL_VALUE: ${{ vars.GLASS_EARTH_MINIBENCH_FULL_VALUE }}",
            workflow.read_text(encoding="utf-8"),
        )


class InTheBot(OfflineTestCase):
    """The bot's own route, with the reserve the live run keeps."""

    def minibench_question(self):
        return binary_question(1).model_copy(update={"tournament_slugs": [MINIBENCH_ROUND]})

    def bot(self):
        # US$0.50 left, as much as the reserve: room for a question's
        # reservation, none beside the reserve.
        return self.make_bot(publish=False, skip=False, meter=self.make_meter(cap="0.50", reserve="0.50", dry_run=True))

    def test_switch_off_today_a_minibench_question_is_skipped(self):
        bot = self.bot()
        self.assertEqual(bot._route_for(self.minibench_question()).action, "skip")
        reports = asyncio.run(bot.forecast_questions([self.minibench_question()], return_exceptions=True))
        self.assertEqual(reports, [])
        self.assertEqual(bot.alerts.counts().get("skipped_daily_cap"), 1)
        self.assertEqual(self.models.forecast_calls, [])

    def test_switch_on_it_is_forecast_by_opus(self):
        self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
        bot = self.bot()
        chosen = bot._route_for(self.minibench_question())
        self.assertEqual((chosen.action, chosen.model), ("forecast", OPUS))
        [report] = asyncio.run(bot.forecast_questions([self.minibench_question()], return_exceptions=True))
        self.assertNotIsInstance(report, BaseException)
        self.assertNotIn("skipped_daily_cap", bot.alerts.counts())

    def test_with_fable_on_too_it_is_still_opus_and_futureeval_goes_to_fable(self):
        self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
        bot = self.make_bot(
            publish=False, skip=False, high_value_model=True,
            meter=self.make_meter(cap="20.00", reserve="1.00", dry_run=True),
        )
        chosen = bot._route_for(self.minibench_question())
        self.assertEqual((chosen.action, chosen.model), ("forecast", OPUS))
        self.assertNotIn("US$100", chosen.reason)
        self.assertEqual(bot._route_for(binary_question(2)).model, FABLE)
