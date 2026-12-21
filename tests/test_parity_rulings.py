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
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import spend
from parity_fakes import NOW, TODAY, ParityTestCase, binary, history_lines, write_history, yes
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
    def book_failed(meter, model, purpose, worst_case="0.25"):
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

    def test_ruling_33_failed_draws_leave_the_single_call_free_and_since_ruling_8_rest_no_draw(self):
        meter = self.meter("4.00")
        # Failed draw calls book a quarter of the cap (FAILED_CALL_SHARE): the model's last call failed.
        for _ in range(4):
            self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.assertEqual(meter.failed_today, Decimal("1.00"))
        self.assertFalse(self.refused(meter, OPUS, "forecaster"))
        # Ruling 8 of 21 Dec 2026: a draw's model is never rested. What failed draws may book is held to
        # its own quarter before each draw starts (tests/test_parity_rulings_dec21.py).
        self.assertFalse(self.refused(meter, OPUS, parity.FORECASTER_PURPOSE))
        # A draw's parsing calls are booked as the draw (reading 4) and go with it.
        self.book_failed(meter, LUNA, parity.FORECASTER_PURPOSE, "0.01")
        self.assertFalse(self.refused(meter, LUNA, "parser", "0.01"))
        self.assertFalse(self.refused(meter, LUNA, parity.FORECASTER_PURPOSE, "0.01"))
        self.assertEqual(meter.rested, {})
        self.assertEqual(
            (meter.rest_state(OPUS), meter.rest_state(OPUS, "forecaster"), meter.rest_state(OPUS, parity.FORECASTER_PURPOSE)),
            (None, None, None),
        )
        # The two shares still answer for the draws when asked by themselves: the parity measurement's
        # stop for a model that is down (scripts/parity_measure.py).
        self.assertEqual(meter.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_NOW)
        self.assertIsNone(meter.rest_state_by_share(OPUS, "forecaster"))

    def test_ruling_33_failed_single_calls_leave_the_draws_free(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.book_failed(meter, OPUS, "forecaster")
        self.assertTrue(self.refused(meter, OPUS, "forecaster"))
        self.assertFalse(self.refused(meter, OPUS, parity.FORECASTER_PURPOSE))

    def test_ruling_33_a_draw_in_flight_never_holds_back_the_single_calls_retry(self):
        # Kills mutant M18: reserve_call counting a draw in flight under the single call's rest key.
        moment = [NOW]
        meter = self.make_meter(cap="4.00", reserve="0", clock=lambda: moment[0])
        for _ in range(4):
            self.book_failed(meter, OPUS, "forecaster")
        self.assertEqual(meter.rest_state(OPUS, "forecaster"), spend.RESTED_FOR_NOW)
        # An hour after its last failed call the single call gets one call again.
        moment[0] = NOW + timedelta(minutes=spend.REST_MINUTES + 1)
        self.assertIsNone(meter.rest_state(OPUS, "forecaster"))
        draw = meter.reserve_call(Decimal("0.25"), OPUS, parity.FORECASTER_PURPOSE)
        # A draw in flight is the draws' own: the single call still gets its one call.
        self.assertIsNone(meter.rest_state(OPUS, "forecaster"))
        meter.settle_failed(draw, "SyntheticOutage")
        self.assertIsNone(meter.rest_state(OPUS, "forecaster"))

    def test_ruling_33_is_failing_goes_by_the_draws_own_last_call(self):
        # Kills mutant M40: is_failing reading rest_key(model) whatever the purpose.
        meter = self.meter("4.00")
        self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.assertTrue(meter.is_failing(OPUS, parity.FORECASTER_PURPOSE))
        self.assertFalse(meter.is_failing(OPUS))
        self.assertFalse(meter.is_failing(OPUS, "forecaster"))
        # And the other way: a failed single call leaves the draws' last call as it was.
        self.book_failed(meter, LUNA, "forecaster", "0.01")
        self.assertTrue(meter.is_failing(LUNA))
        self.assertFalse(meter.is_failing(LUNA, parity.FORECASTER_PURPOSE))

    def test_ruling_33_failed_draws_then_one_failed_single_call_leave_the_single_call_free(self):
        # (rule) "a failed draw never pauses the live single call". Failed draws book US$1.00, a quarter of
        # the US$4.00 cap, then one single call fails: the single call is as free as after that one failure
        # alone. Failed calls are counted by rest group (spend.rest_group), in the run and from the log.
        meter = self.meter("4.00")
        for _ in range(4):
            self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.book_failed(meter, OPUS, "forecaster", "0.01")
        self.assertFalse(self.refused(meter, OPUS, "forecaster"))
        self.assertEqual(meter.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_NOW)
        self.assertEqual(meter.failed_today, Decimal("1.01"))
        self.assertEqual(
            (meter.failed_today_in(parity.FORECASTER_PURPOSE), meter.failed_today_in("forecaster"), meter.failed_today_in()),
            (Decimal("1.00"), Decimal("0.01"), Decimal("0.01")),
        )
        fresh = self.meter("4.00")
        self.assertFalse(self.refused(fresh, OPUS, "forecaster"))
        self.assertEqual(fresh.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_NOW)
        self.assertEqual(
            (fresh.failed_today, fresh.failed_today_in(parity.FORECASTER_PURPOSE), fresh.failed_today_in("forecaster")),
            (Decimal("1.01"), Decimal("1.00"), Decimal("0.01")),
        )

    def test_ruling_33_failed_single_calls_then_one_failed_draw_leave_the_draws_free(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.book_failed(meter, OPUS, "forecaster")
        self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE, "0.01")
        self.assertFalse(self.refused(meter, OPUS, parity.FORECASTER_PURPOSE))
        self.assertTrue(self.refused(meter, OPUS, "forecaster"))
        fresh = self.meter("4.00")
        self.assertFalse(self.refused(fresh, OPUS, parity.FORECASTER_PURPOSE))
        self.assertTrue(self.refused(fresh, OPUS, "forecaster"))

    def test_ruling_33_the_single_call_is_rested_by_its_own_failed_calls_only(self):
        # Single calls book a quarter of the cap, a draw call half: the single call is rested for now, as
        # by its own quarter alone. The draw is not rested at all (ruling 8 of 21 Dec 2026); by the two
        # shares alone its half would rest it until the next UTC day (FAILED_CALL_LIMIT_SHARE).
        meter = self.meter("4.00")
        for _ in range(4):
            self.book_failed(meter, OPUS, "forecaster")
        self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE, "2.00")
        self.assertEqual(meter.rest_state(OPUS, "forecaster"), spend.RESTED_FOR_NOW)
        self.assertIsNone(meter.rest_state(OPUS, parity.FORECASTER_PURPOSE))
        self.assertEqual(meter.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_THE_DAY)
        self.assertEqual(meter.ensure_affordable(Decimal("0.25"), OPUS, parity.FORECASTER_PURPOSE), Decimal("0"))
        with self.assertRaisesRegex(ModelRested, r"failed calls other than parity_forecaster have booked US\$1\.0000 "):
            meter.ensure_affordable(Decimal("0.25"), OPUS, "forecaster")

    def test_ruling_33_the_next_utc_day_starts_each_rest_group_afresh(self):
        moment = [NOW.replace(hour=23, minute=30)]
        meter = self.make_meter(cap="4.00", reserve="0", clock=lambda: moment[0])
        for _ in range(4):
            self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.assertEqual(meter.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_NOW)
        # 00:30 UTC the next day, in the same run: one failed draw is all the day has.
        moment[0] += timedelta(hours=1)
        self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        self.assertIsNone(meter.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE))
        self.assertEqual((meter.failed_today, meter.failed_today_in(parity.FORECASTER_PURPOSE)), (Decimal("0.25"), Decimal("0.25")))

    def test_ruling_33_the_next_run_reads_the_draws_failed_calls_apart_from_the_spend_log(self):
        meter = self.meter("4.00")
        for _ in range(4):
            self.book_failed(meter, OPUS, parity.FORECASTER_PURPOSE)
        fresh = self.meter("4.00")
        self.assertEqual(fresh.failed_today, Decimal("1.00"))
        self.assertEqual((fresh.failed_today_in("forecaster"), fresh.failed_today_in(parity.FORECASTER_PURPOSE)), (Decimal("0"), Decimal("1.00")))
        self.assertFalse(self.refused(fresh, OPUS, "forecaster"))
        self.assertFalse(self.refused(fresh, OPUS, parity.FORECASTER_PURPOSE))
        self.assertEqual(fresh.rest_state_by_share(OPUS, parity.FORECASTER_PURPOSE), spend.RESTED_FOR_NOW)

    def test_ruling_33_draws_that_fail_leave_the_live_single_call_to_the_same_model_free(self):
        # Failed draws to opus-5.5 have booked US$12.00 of the US$50.00 cap today, just under a quarter,
        # and today's single call to opus-5.5 failed half an hour ago (US$0.25). Every draw fails: the
        # first books its worst case, the failed draws' quarter has no room for a second, and parity
        # stops for the day (ruling 8 of 21 Dec 2026). Today's single call still goes through: no rest,
        # no fallback forecaster. With one count for every failed call it was rested here too, and the
        # question went to the fallback forecaster.
        failed = {
            "event": "model_call", "utc_day": TODAY, "run_mode": "tournament", "dry_run": False,
            "question_id": 5000, "model": "anthropic/claude-opus-5.5", "web_search": False,
            "outcome": "failed (SyntheticOutage)", "cost_usd": "Unknown", "synthetic_history": True,
        }
        write_history(
            [
                {**failed, "purpose": parity.FORECASTER_PURPOSE, "worst_case_usd": "12.00", "cap_basis_usd": "12.00",
                 "recorded_at_utc": "2026-12-21T07:00:00Z"},
                {**failed, "purpose": "forecaster", "worst_case_usd": "0.25", "cap_basis_usd": "0.25",
                 "recorded_at_utc": "2026-12-21T08:30:00Z"},
                # The failed draw's own line, which the quarter counts (spend.DRAW_FAILED_EVENT).
                {"event": spend.DRAW_FAILED_EVENT, "utc_day": TODAY, "run_mode": "tournament", "dry_run": False,
                 "question_id": 5000, "failed_draw_usd": "12.00", "cap_basis_usd": "0", "synthetic_history": True,
                 "recorded_at_utc": "2026-12-21T07:00:00Z"},
            ]
        )
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 20)}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(cap="50.00", max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        note = self.notes()[90001]
        self.assertEqual(
            (note["draws_read"], note["stopped_by"], note["posted"]["source"]),
            (0, parity.LIMIT_FAILED_DRAWS, "single call"),
        )
        self.assertEqual(len(self.fakes.of("draw")), 1)
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertEqual(self.calls_by_purpose()["forecaster_fallback"], 0)
        # No call is rested, a draw's or the single call's, and the log says that parity stopped.
        self.assertEqual([line for line in self.spend() if line["event"] == "call_rested"], [])
        self.assertEqual(len([line for line in self.spend() if line["event"] == spend.PARITY_STOPPED_EVENT]), 1)
        self.assertEqual(bot.meter.rested, {})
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


class Ruling15CostOnlyTests(ParityTestCase):
    """Text length and prize value reach the plan only as money: worst cases and the high-value reserve."""

    def plan_for(self, question, *, cap="3.00", reserve="0"):
        bot = self.parity_bot(cap=cap, reserve=reserve, max_usd="5.00")
        return bot._parity_plan_for(question, bot._route_for(question), Decimal("0.30"), False, 0)

    def test_ruling_15_text_length_reaches_the_plan_only_through_its_worst_cases(self):
        import main

        write_history(history_lines(DAY_BEFORE, 10, "0.20"))
        short, long = binary(1), binary(1)
        long.background_info = "SYNTHETIC background. " * 4000
        bot = self.parity_bot()
        # A longer text costs more at worst...
        self.assertGreater(
            bot._forecast_worst(long, bot.parity.model, main.PARITY_DRAW_MAX_TOKENS),
            bot._forecast_worst(short, bot.parity.model, main.PARITY_DRAW_MAX_TOKENS),
        )
        # ...and with the worst cases held, it changes nothing: (c) room 3.00 - 0.30 - 2.00 = 0.70, three draws.
        with mock.patch.object(main.GlassEarthBot, "_forecast_worst", return_value=Decimal("0.20")):
            plans = [self.plan_for(question) for question in (short, long)]
        self.assertEqual(plans[0], plans[1])
        self.assertEqual((plans[0].level, plans[0].room_usd), (parity.LEVEL_THREE, Decimal("0.70")))

    def test_ruling_15_prize_value_reaches_the_plan_only_through_the_high_value_reserve(self):
        # And, since Alex's answer 6 of 21 Dec 2026, evening, through the per-question cap: a high-value
        # question's is GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD (tests/test_parity_evening_dec21.py). Money
        # either way: with both caps set alike the plans are the same.
        import main

        write_history(history_lines(DAY_BEFORE, 10, "0.20"))
        self.set_env(GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD="5.00")
        low, high = binary(1), binary(1, slug="fall-futureeval-2026")
        with mock.patch.object(main.GlassEarthBot, "_forecast_worst", return_value=Decimal("0.20")):
            same = [self.plan_for(question) for question in (low, high)]
            kept = [self.plan_for(question, cap="4.50", reserve="1.50") for question in (low, high)]
            self.set_env(GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD="")
            capped = [self.plan_for(question) for question in (low, high)]
        self.assertEqual(same[0], same[1])
        self.assertEqual([plan.max_usd for plan in capped], [Decimal("5.00"), Decimal("1.60")])
        self.assertEqual(replace(capped[1], max_usd=Decimal("5.00")), capped[0])
        # The money kept for high-value questions, and nothing else: (c) 4.50 - 0.30 - 2.00 - 1.50 = 0.70.
        self.assertEqual((kept[0].room_usd, kept[1].room_usd), (Decimal("0.70"), Decimal("2.20")))
        self.assertEqual((kept[0].level, kept[1].level), (parity.LEVEL_THREE, parity.LEVEL_FULL))


class Ruling15WhyFewerDrawsTests(ParityTestCase):
    """For each question with fewer than five draws the run logs its IDs and why: never its text or an answer."""

    def forecast_and_read(self, bot, questions):
        with self.assertLogs("run_log", level="INFO") as logs:
            reports = self.forecast(bot, questions)
        lines = [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]
        for line in lines:
            self.assertNotIn("SYNTHETIC", line)
            self.assertNotIn("http", line)
        return reports, lines

    def test_ruling_15_five_draws_read_log_nothing(self):
        _, lines = self.forecast_and_read(self.parity_bot(), [binary(1)])
        self.assertEqual(lines, [])

    def test_ruling_15_a_three_draw_plan_says_the_money_that_set_it(self):
        import main

        question = binary(1)
        worst = self.parity_bot(max_usd="5.00")._worst_case_question_cost(question, main.DEFAULT_FORECASTER)
        bot = self.parity_bot(max_usd="5.00", cap=str(worst + Decimal("1.50")))
        _, lines = self.forecast_and_read(bot, [question])
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 3 of 5 draws read: the plan gave 3: the reserve left room for "
                "this much (room US$1.5000 after a reserve of US$0.0000 for 0 question(s) still to come and "
                "US$0.0000 kept for high-value questions; a draw's worst case US$0.3851); posted: the draws' aggregate"
            ],
        )

    def test_ruling_15_no_room_says_so_with_the_money(self):
        write_history(history_lines(DAY_BEFORE, 20, "0.20"))
        _, lines = self.forecast_and_read(self.parity_bot(cap="3.00"), [binary(1)])
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("Parity: question 90001 (post 9001): 0 of 5 draws read: the plan gave none: "
                                            "the reserve left no room for extra draws (room US$-"), lines)
        self.assertIn("after a reserve of US$4.0000 for 20 question(s) still to come", lines[0])
        self.assertTrue(lines[0].endswith("; posted: today's single call"), lines)

    def test_ruling_15_failed_draws_say_how_many_and_their_types(self):
        # Draws 2 to 5 fail, so the retry round makes 6 and 7: one fails, one is read. 2 of 5 read.
        self.fakes.draw_answers = {1: yes(10), **{n: RuntimeError("SYNTHETIC answer") for n in range(2, 7)}, 7: yes(20)}
        self.fakes.draw_answers[4] = TimeoutError("SYNTHETIC")
        _, lines = self.forecast_and_read(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 2 of 5 draws read: 5 failed (4 RuntimeError, 1 TimeoutError); "
                "its one retry round was made; posted: today's single call"
            ],
        )

    def test_ruling_15_a_limit_that_stops_the_draws_is_named(self):
        # Failed draws book their worst case (0.39 each (c)): after two, the question cap (0.80) stops the draws.
        self.fakes.draw_answers = {1: yes(10), 2: RuntimeError("SYNTHETIC"), 3: TimeoutError("SYNTHETIC"), 4: yes(20)}
        _, lines = self.forecast_and_read(self.parity_bot(), [binary(1)])
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 1 of 5 draws read: 2 failed (1 RuntimeError, 1 TimeoutError); "
                "the question cap stopped the draws; posted: the draws' aggregate"
            ],
        )

    def test_ruling_15_a_type_that_keeps_todays_path_says_so(self):
        from forecasting_tools import NumericQuestion

        numeric = NumericQuestion(
            question_text="SYNTHETIC: How many?", id_of_post=9101, id_of_question=91001,
            page_url="https://www.metaculus.com/questions/9101/", upper_bound=10, lower_bound=0,
            open_upper_bound=False, open_lower_bound=False, background_info="SYNTHETIC background.",
        )
        numeric.already_forecasted = False
        _, lines = self.forecast_and_read(self.parity_bot(), [numeric])
        self.assertEqual(lines, ["Parity: question 91001 (post 9101): 0 of 5 draws read: its type keeps today's path; posted: today's path"])

    def test_ruling_15_no_plan_and_errors_parity_did_not_plan_for_say_the_error_type(self):
        for name, expected in (
            ("choose_plan", "Parity: question 90001 (post 9001): 0 of 5 draws read: no plan (KeyError); posted: today's path"),
            ("run_draws", "Parity: question 90001 (post 9001): its draws are not used: an error parity did not plan for (KeyError); posted: today's single call"),
        ):
            with self.subTest(where=name):
                self.tearDown()
                self.setUp()
                with mock.patch.object(parity, name, side_effect=KeyError("SYNTHETIC")):
                    _, lines = self.forecast_and_read(self.parity_bot(), [binary(1)])
                self.assertEqual(lines, [expected])

    def test_ruling_15_draws_that_cannot_be_aggregated_get_one_line_not_two(self):
        # The question cap leaves one draw read, which would stand; its aggregate then fails, so
        # today's single call is posted, and the one line says that, not that the draws were posted.
        self.fakes.draw_answers = {1: yes(10), 2: RuntimeError("SYNTHETIC"), 3: RuntimeError("SYNTHETIC"),
                                   4: RuntimeError("SYNTHETIC"), 5: yes(20)}
        self.fakes.single_answer = yes(64)
        with mock.patch.object(parity, "aggregate", side_effect=ValueError("SYNTHETIC")):
            [report], lines = self.forecast_and_read(self.parity_bot(), [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        self.assertEqual(
            lines,
            ["Parity: question 90001 (post 9001): its draws are not used: an error parity did not plan for "
             "(ValueError); posted: today's single call"],
        )

    def test_ruling_15_parity_off_logs_nothing(self):
        _, lines = self.forecast_and_read(self.parity_bot(on=False), [binary(1)])
        self.assertEqual(lines, [])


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
