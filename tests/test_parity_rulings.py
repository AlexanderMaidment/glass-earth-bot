"""
Alex's rulings of 20 Dec 2026 on parity (parity.py), each pinned by tests
named for its number in the lead's report:

- 11: the allowance (the busiest day minus those done today) counts every
  run and every tournament in the spend log.
- 14: a low-value question holds back both reserves, their sum.

Fakes only: no network, no real clock, no money.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import spend
from parity_fakes import TODAY, ParityTestCase, binary, history_lines, write_history, yes
from spend import ModelRested

DAY_BEFORE = "2026-12-20"


def history() -> parity.History:
    return parity.read_history([Path("forecasts/spend.jsonl")], TODAY)


def binary_post(n: int) -> dict:
    """A SYNTHETIC open binary post of the test area, shaped like one from /api/posts/ (IDs 7000 + n, 70000 + n)."""
    title = f"SYNTHETIC: Will made-up event number {n} happen?"
    return {
        "id": 7000 + n,
        "title": title,
        "nr_forecasters": 3,
        "forecasts_count": 5,
        "published_at": "2026-10-07T20:00:00Z",
        "projects": {
            "tournament": [{"id": 77003, "slug": "bot-testing-area", "name": "SYNTHETIC tournament"}],
            "default_project": {"id": 77003, "visibility": "normal"},
        },
        "question": {
            "id": 70000 + n,
            "title": title,
            "type": "binary",
            "status": "open",
            "description": "SYNTHETIC background.",
            "resolution_criteria": "SYNTHETIC: resolves Yes if the made-up event happens.",
            "fine_print": "SYNTHETIC fine print.",
            "open_time": "2026-10-07T20:00:00Z",
            "scheduled_close_time": "2099-01-01T10:00:00Z",
            "scheduled_resolve_time": "2099-01-01T20:00:00Z",
            "question_weight": 1.0,
            "my_forecasts": {"history": [], "latest": None},
        },
    }


class Ruling11AllowanceTests(ParityTestCase):
    def test_ruling_11_the_allowance_counts_every_run_and_every_tournament_in_the_spend_log(self):
        write_history(
            # Two tournament runs on one day, with questions of several tournaments (IDs only). 1003 and 1004
            # were forecast in both runs and count once.
            history_lines(DAY_BEFORE, 5, first_id=1000, run_url="SYNTHETIC run 1")
            + history_lines(DAY_BEFORE, 5, first_id=1003, run_url="SYNTHETIC run 2")
            # The Metaculus Cup run and the test-area run book in the same log.
            + history_lines(DAY_BEFORE, 3, first_id=2000, run_mode="metaculus_cup")
            + history_lines(DAY_BEFORE, 2, first_id=3000, run_mode="test_questions")
            # Today: a tournament run, the Cup and the test area.
            + history_lines(TODAY, 2, first_id=7000)
            + history_lines(TODAY, 1, first_id=7002, run_mode="metaculus_cup")
            + history_lines(TODAY, 1, first_id=7003, run_mode="test_questions")
        )
        # (c) 8 tournament questions (1000 to 1007), 3 of the Cup and 2 of the test area.
        self.assertEqual(history().busiest_day, 13)
        self.assertEqual(history().done_today, frozenset({7000, 7001, 7002, 7003}))

    def test_ruling_11_dry_runs_the_shadow_and_calls_that_forecast_nothing_stay_out(self):
        write_history(
            history_lines(DAY_BEFORE, 2, first_id=1000)
            + history_lines(DAY_BEFORE, 5, first_id=5000, dry_run=True)
            + history_lines(DAY_BEFORE, 5, first_id=6000, run_mode="shadow")
            + history_lines(DAY_BEFORE, 4, first_id=8000, run_mode="learning_loop", purpose="learning_review")
            + history_lines(TODAY, 3, first_id=9100, dry_run=True)
            + history_lines(TODAY, 3, first_id=9200, run_mode="shadow")
        )
        self.assertEqual((history().busiest_day, history().done_today), (2, frozenset()))

    def test_ruling_11_the_single_call_price_still_comes_from_the_tournament_runs(self):
        # Ruling 10 keeps the reserve formula: only the counts take in every run.
        write_history(
            history_lines(DAY_BEFORE, 2, "0.20")
            + history_lines(DAY_BEFORE, 3, "0.90", first_id=2000, run_mode="metaculus_cup")
        )
        self.assertEqual((history().single_call_price_usd, history().priced_questions), (Decimal("0.20"), 2))
        self.assertEqual(history().busiest_day, 5)

    def test_ruling_11_a_plan_counts_the_cup_and_test_area_runs_in_every_kind_of_run(self):
        for run_mode in ("tournament", "metaculus_cup"):
            with self.subTest(run_mode=run_mode):
                self.tearDown()
                self.setUp()
                write_history(
                    history_lines(DAY_BEFORE, 6)
                    + history_lines(DAY_BEFORE, 6, first_id=2000, run_mode="metaculus_cup")
                    + history_lines(TODAY, 3, first_id=4000, run_mode="metaculus_cup")
                    + history_lines(TODAY, 1, first_id=4100, run_mode="test_questions")
                )
                self.forecast(self.parity_bot(cap="50.00", run_mode=run_mode), [binary(1)])
                # (c) 0 waiting, plus 12 on the busiest day less 4 done today.
                self.assertEqual(self.notes()[90001]["plan"]["questions_to_come"], 8)


class Ruling35WaitingForRoomTests(ParityTestCase):
    def test_ruling_35_a_question_waiting_for_room_counts_in_the_reserve(self):
        # Two at once. Question 2 does not fit beside a running question, so it waits for room
        # (wait_for_a_question_to_end) while 1 runs, and again while 3 runs. Question 3's plan is made
        # while 2 waits: 2 holds no money yet, so the reserve must still count its single call.
        import main

        real_fits = main.GlassEarthBot._fits_whole
        real_plan = main.GlassEarthBot._parity_plan_for
        planned = []

        def fits(bot, question, route, worst_case=None):
            if question.id_of_question == 90002 and bot.meter.questions_running():
                return False
            return real_fits(bot, question, route, worst_case)

        def plan_for(bot, question, route, worst_case, degraded, waiting):
            planned.append(question.id_of_question)
            return real_plan(bot, question, route, worst_case, degraded, waiting)

        self.fakes.seconds = {"research": 10.0}
        bot = self.parity_bot(cap="50.00", at_once=2)
        with mock.patch.object(main.GlassEarthBot, "_fits_whole", fits), \
                mock.patch.object(main.GlassEarthBot, "_parity_plan_for", plan_for):
            reports = self.forecast(bot, [binary(1), binary(2), binary(3)])
        self.assertTrue(all(not isinstance(report, BaseException) for report in reports), reports)
        self.assertEqual(planned, [90001, 90003, 90002])
        notes = self.notes()
        # (c) 1: 2 and 3 still to come. 3: 2 waiting for room. 2: none.
        self.assertEqual([notes[q]["plan"]["questions_to_come"] for q in (90001, 90003, 90002)], [2, 1, 0])
        self.assertEqual(bot.meter.skips, [])

    def test_ruling_35_one_at_a_time_counts_as_before(self):
        self.forecast(self.parity_bot(cap="50.00"), [binary(n) for n in range(1, 4)])
        notes = self.notes()
        self.assertEqual([notes[90000 + n]["plan"]["questions_to_come"] for n in range(1, 4)], [2, 1, 0])


class Ruling36FallBackTests(ParityTestCase):
    def failing(self, error):
        def fail(*args, **kwargs):
            raise error("SYNTHETIC: parity did not plan for this")

        return fail

    def test_ruling_36_any_unexpected_error_in_the_draws_leaves_the_question_to_todays_single_call(self):
        # Before any draw, after the draws (the note), and in the aggregate of the draws read.
        for name, error in (("run_draws", RuntimeError), ("note", KeyError), ("aggregate", ValueError)):
            with self.subTest(where=name):
                self.tearDown()
                self.setUp()
                self.fakes.single_answer = yes(64)
                bot = self.parity_bot()
                with mock.patch.object(parity, name, self.failing(error)):
                    reports = self.forecast(bot, [binary(1), binary(2)])
                self.assertTrue(all(not isinstance(report, BaseException) for report in reports), reports)
                self.assertEqual([report.prediction for report in reports], [0.64, 0.64])
                # Today's single call made each forecast, and no paired record claims otherwise.
                self.assertEqual(self.calls_by_purpose()["forecaster"], 2)
                self.assertEqual(self.notes(), {})
                self.assertEqual([alert.kind for alert in bot.alerts.alerts if alert.kind == "question_failed"], [])
                self.assertEqual(bot.meter.skips, [])

    def test_ruling_36_the_fall_back_does_not_catch_a_cancelled_question(self):
        import asyncio

        bot = self.parity_bot()
        with mock.patch.object(parity, "run_draws", self.failing(asyncio.CancelledError)):
            reports = self.forecast(bot, [binary(1)])
        self.assertEqual(self.notes(), {})
        self.assertEqual(self.calls_by_purpose()["forecaster"], 0)
        self.assertTrue(all(isinstance(report, BaseException) for report in reports), reports)


OPUS = "openrouter/anthropic/claude-opus-5.5"
LUNA = "openrouter/openai/gpt-6-luna"


class Ruling33OwnRestTests(ParityTestCase):
    def meter(self, cap="4.00"):
        return self.make_meter(cap=cap, reserve="0", clock=self.now)

    @staticmethod
    def fail(meter, model, purpose, worst_case="0.25"):
        meter.settle_failed(meter.reserve_call(Decimal(worst_case), model, purpose), "SyntheticOutage")

    @staticmethod
    def refused(meter, model, purpose, worst_case="0.25"):
        try:
            meter.ensure_affordable(Decimal(worst_case), model, purpose)
        except ModelRested:
            return True
        return False

    def test_ruling_33_the_draws_purpose_is_the_one_the_meter_rests_apart(self):
        self.assertEqual(spend.RESTED_APART, frozenset({parity.FORECASTER_PURPOSE}))
        self.assertEqual(spend.rest_key(OPUS, parity.FORECASTER_PURPOSE), "anthropic/claude-opus-5.5 (parity_forecaster)")
        self.assertEqual(spend.rest_key(OPUS, "forecaster"), spend.rest_key(OPUS))

    def test_ruling_33_a_failed_draw_rests_the_draws_and_leaves_the_single_call_free(self):
        meter = self.meter("4.00")
        # Failed draws book a quarter of the cap (FAILED_CALL_SHARE): the model's last call failed.
        for _ in range(4):
            self.fail(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.assertEqual(meter.failed_today, Decimal("1.00"))
        self.assertFalse(self.refused(meter, OPUS, "forecaster"))
        self.assertTrue(self.refused(meter, OPUS, parity.FORECASTER_PURPOSE))
        # A draw's parsing calls are booked as the draw (reading 4) and rested with it.
        self.fail(meter, LUNA, parity.FORECASTER_PURPOSE, "0.01")
        self.assertFalse(self.refused(meter, LUNA, "parser", "0.01"))
        self.assertTrue(self.refused(meter, LUNA, parity.FORECASTER_PURPOSE, "0.01"))
        self.assertEqual(
            meter.rested,
            {
                "anthropic/claude-opus-5.5 (parity_forecaster)": spend.RESTED_FOR_NOW,
                "openai/gpt-6-luna (parity_forecaster)": spend.RESTED_FOR_NOW,
            },
        )
        self.assertEqual((meter.rest_state(OPUS), meter.rest_state(OPUS, "forecaster")), (None, None))

    def test_ruling_33_failed_single_calls_leave_the_draws_free(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.fail(meter, OPUS, "forecaster")
        self.assertTrue(self.refused(meter, OPUS, "forecaster"))
        self.assertFalse(self.refused(meter, OPUS, parity.FORECASTER_PURPOSE))

    def test_ruling_33_the_next_run_reads_the_draws_rest_apart_from_the_spend_log(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.fail(meter, OPUS, parity.FORECASTER_PURPOSE)
        fresh = self.meter("4.00")
        self.assertEqual(fresh.failed_today, Decimal("1.00"))
        self.assertFalse(self.refused(fresh, OPUS, "forecaster"))
        self.assertTrue(self.refused(fresh, OPUS, parity.FORECASTER_PURPOSE))

    def test_ruling_33_draws_that_fail_leave_the_live_single_call_to_the_same_model_free(self):
        # Failed calls of another model have booked US$15.00 of the US$50.00 cap today, past a quarter.
        # Every draw fails. The draws are then rested (the retry round is refused), and today's single
        # call to the same model, opus-5.5, still goes through: no rest, no fallback forecaster.
        write_history(
            [
                {
                    "event": "model_call", "utc_day": TODAY, "run_mode": "tournament", "dry_run": False,
                    "question_id": 5000, "purpose": "researcher", "model": "anthropic/claude-fable-5.2",
                    "web_search": False, "outcome": "failed (SyntheticOutage)", "cost_usd": "Unknown",
                    "worst_case_usd": "15.00", "cap_basis_usd": "15.00", "recorded_at_utc": "2026-12-21T08:00:00Z",
                    "synthetic_history": True,
                }
            ]
        )
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 20)}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(cap="50.00", max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        note = self.notes()[90001]
        self.assertEqual((note["draws_read"], note["stopped_by"], note["posted"]["source"]), (0, "model rest", "single call"))
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertEqual(self.calls_by_purpose()["forecaster_fallback"], 0)
        rested = [line for line in self.spend() if line["event"] == "call_rested"]
        self.assertTrue(rested)
        self.assertEqual({line["purpose"] for line in rested}, {parity.FORECASTER_PURPOSE})
        kinds = [alert.kind for alert in bot.alerts.alerts]
        self.assertNotIn("fallback_forecaster", kinds)
        self.assertNotIn("retry_used", kinds)


CLASH = (
    "GLASS_EARTH_PARITY is on, but GLASS_EARTH_ENSEMBLE_SIZE is 3, not 1: parity is off in this run, "
    "and every question takes today's path"
)


class Ruling17EnsembleTests(ParityTestCase):
    def test_ruling_17_parity_with_an_ensemble_above_one_falls_back_to_todays_path_and_alerts(self):
        self.set_env(GLASS_EARTH_ENSEMBLE_SIZE="3")
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot()
        self.assertFalse(bot.parity.on)
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        # Today's path: three forecasts of the ensemble, no draw, no paired record.
        self.assertEqual(self.calls_by_purpose()["forecaster"], 3)
        self.assertEqual(self.calls_by_purpose()[parity.FORECASTER_PURPOSE], 0)
        self.assertEqual(self.notes(), {})
        self.assertEqual([(alert.kind, alert.level, alert.detail) for alert in bot.alerts.alerts], [("setting_ignored", "warning", CLASH)])
        self.assertEqual(
            [(line["kind"], line["detail"]) for line in self.read_jsonl("forecasts/dry_run/alerts.jsonl")],
            [("setting_ignored", CLASH)],
        )

    def test_ruling_17_an_ensemble_of_one_or_parity_off_raises_nothing(self):
        for size, on in (("1", True), ("3", False)):
            with self.subTest(size=size, on=on):
                self.set_env(GLASS_EARTH_ENSEMBLE_SIZE=size)
                bot = self.parity_bot(on=on)
                self.assertEqual((bot.parity.on, bot.alerts.alerts), (on, []))

    def test_ruling_17_a_run_goes_on_with_todays_path_says_why_and_alerts_once(self):
        import contextlib
        import io

        import main

        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(1)]}
        self.set_env(
            GLASS_EARTH_PARITY="true",
            GLASS_EARTH_ENSEMBLE_SIZE="3",
            OPENROUTER_API_KEY="sk-or-synthetic-key",
            GLASS_EARTH_SIDE_ALLOWANCE_USD="4.00",
        )
        self.fakes.single_answer = yes(64)
        with contextlib.redirect_stdout(io.StringIO()) as console:
            [report] = main.run(["--mode", "test_questions", "--dry-run", "--daily-cap-usd", "9.00"])
        self.assertEqual(report.prediction, 0.64)
        self.assertIn(f"Parity: {CLASH}.", console.getvalue())
        self.assertNotIn("Parity: on (GLASS_EARTH_PARITY)", console.getvalue())
        # Once: the run raises it, and the bot it builds has parity off already.
        self.assertEqual(
            [(line["kind"], line["level"], line["detail"]) for line in self.read_jsonl("forecasts/dry_run/alerts.jsonl")],
            [("setting_ignored", "warning", CLASH)],
        )
        # A run off GitHub Actions books in the ignored log (spend.spend_log_paths).
        made = Counter(line["purpose"] for line in self.read_jsonl("forecasts/dry_run/spend.jsonl") if line["event"] == "model_call")
        self.assertEqual((made["forecaster"], made[parity.FORECASTER_PURPOSE], made[parity.OLD_FORECAST_PURPOSE]), (3, 0, 0))
        self.assertTrue(all("parity" not in line for line in self.read_jsonl("forecasts/dry_run/ledger.jsonl")))

    def test_ruling_17_on_github_actions_the_alert_is_a_warning_line(self):
        from alerts import AlertBook

        said = []
        book = AlertBook(run_mode="tournament", github_actions=True, out=said.append, clock=self.now)
        book.add("setting_ignored", detail=parity.fit_to_ensemble(parity.ParitySettings(on=True), 3, "GLASS_EARTH_ENSEMBLE_SIZE")[1])
        self.assertEqual(said, [f"::warning title=A setting could not be used::Run: a setting could not be used: {CLASH}"])


class Ruling14BothReservesTests(ParityTestCase):
    def test_ruling_14_the_room_is_what_is_left_after_both_reserves_added(self):
        # (c) The checker's example: cap 10.00, committed 6.50, worst case 0.20, parity's reserve 2.00 and
        # the high-value reserve 1.50. The larger alone leaves 1.30, room for five draws and the old
        # forecast. Both leave -0.20: today's single call.
        room = parity.room_after_reserves(
            cap=Decimal("10.00"),
            committed=Decimal("6.50"),
            worst_case=Decimal("0.20"),
            reserve=Decimal("2.00"),
            kept=Decimal("1.50"),
        )
        self.assertEqual(room, Decimal("-0.20"))
        self.assertEqual(self.plan(room=room).level, parity.LEVEL_SINGLE)

    def test_ruling_14_a_low_value_question_holds_back_the_high_value_reserve_on_top_of_paritys(self):
        # The busiest day had 10 questions at 0.20: parity's reserve is 10 x 0.20 = 2.00 (c), more than the
        # 1.50 kept for high-value questions, so with the larger alone the 1.50 would change nothing.
        plans = {}
        for kept in ("0", "1.50"):
            self.tearDown()
            self.setUp()
            write_history(history_lines("2026-12-20", 10, "0.20"))
            self.forecast(self.parity_bot(cap="50.00", reserve=kept), [binary(1)])
            plans[kept] = self.notes()[90001]["plan"]
        self.assertEqual(Decimal(plans["0"]["room_usd"]) - Decimal(plans["1.50"]["room_usd"]), Decimal("1.50"))
        for kept, plan in plans.items():
            self.assertEqual(Decimal(plan["reserve_usd"]), Decimal("2.00"))
            # The note says what was kept back, so its room adds up.
            self.assertEqual(Decimal(plan["high_value_reserve_usd"]), Decimal(kept))

    def test_ruling_14_a_high_value_question_keeps_back_parity_reserve_only(self):
        write_history(history_lines("2026-12-20", 10, "0.20"))
        self.forecast(self.parity_bot(cap="50.00", reserve="1.50"), [binary(1, slug="fall-futureeval-2026")])
        plan = self.notes()[90001]["plan"]
        self.assertEqual((Decimal(plan["reserve_usd"]), Decimal(plan["high_value_reserve_usd"])), (Decimal("2.00"), Decimal("0")))
