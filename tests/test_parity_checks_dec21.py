"""
The check of 21 Dec 2026 on parity's build of that day's rulings: each test
here pins a line that a changed copy of the code (a mutant) got past every
other test. The mutant each one stops is named beside it, by the checker's
ID. Everything runs on fakes: no network, no real clock, no money. All
questions, answers and costs are SYNTHETIC.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import main as bot_main
import parity
import spend
from metered_llm import booked_as, ended_at_limit
from parity_fakes import NOW, TODAY, ParityTestCase, binary, write_history, yes
from test_parity_measure import DRAW_KEY, DRAW_MODEL, PAID_SPEND_LOG, MeasureTestCase, booked_line, measure, write_log
from test_parity_measure_report import report
from virtual_time import run_virtual

REAL = {"research": "0.08", "summary": "0.0003", "draw": "0.10", "parser": "0.0002", "forecast": "0.04"}


class StubMeter:
    """A meter for DrawRoom alone: no draw may start, and parity is stopped or not as told."""

    def __init__(self, stopped: bool) -> None:
        self._stopped = stopped
        self.closed: list[object] = []

    def open_draw(self, worst):
        return None

    def parity_stopped(self, worst=None, tag=None):
        return self._stopped

    def close_draw(self, slot, **how):
        self.closed.append(slot)


class Refused(Exception):
    def __init__(self, limit: str) -> None:
        super().__init__(limit)
        self.limit = limit


class ParityLinesTests(ParityTestCase):
    # R10-10 and D-30: the unposted single forecast's failure line names the error's type only.
    def test_the_single_forecasts_failure_line_holds_no_error_message(self):
        self.fakes.costs = dict(REAL, draw="0.02")
        self.fakes.draw_answers = {n: yes(10 * n) for n in range(1, 6)}
        bot = self.parity_bot()
        real = bot._make_prediction

        async def make(question, research):
            if booked_as.get() == parity.OLD_FORECAST_PURPOSE:
                raise RuntimeError("SYNTHETIC reply text. Probability: 86.42%")
            return await real(question, research)

        bot._make_prediction = make
        with self.assertLogs(level="INFO") as logs:
            self.forecast(bot, [binary(1)])
        lines = [record.getMessage() for record in logs.records]
        failed = [line for line in lines if "the unposted single forecast failed" in line]
        self.assertTrue(failed)
        for line in failed:
            self.assertTrue(line.endswith(": RuntimeError"), line)
        self.assertEqual([line for line in lines if "86.42" in line], [])

    # R10-08: a parity-path line of main that cannot be put together becomes a fixed sentence, with no arguments.
    def test_a_line_that_cannot_be_put_together_is_replaced(self):
        record = logging.LogRecord("main", logging.INFO, __file__, 1, "Forecasted URL %s with prediction: %s", ("SYNTHETIC 86.42%",), None)
        token = booked_as.set(parity.FORECASTER_PURPOSE)
        try:
            self.assertTrue(bot_main._ParityLogFilter().filter(record))
        finally:
            booked_as.reset(token)
        self.assertEqual(record.getMessage(), "A log line of a parity call could not be read.")
        self.assertIsNone(record.args)


class DrawRoundTests(ParityTestCase):
    # R6-20: room kept for a single forecast that cannot fit is not spent on a try between the draws.
    def test_the_single_forecast_is_not_tried_between_the_draws_without_room(self):
        plan = self.plan(old_worst=Decimal("0.45"), max_usd=Decimal("0.80"))
        booked = [Decimal("0.08")]
        gate = parity.Gate(plan, lambda: booked[0])
        made, olds = [], []

        async def draw(number):
            made.append(number)
            booked[0] += Decimal("0.10")
            return number

        async def old():
            olds.append(1)
            return {"made": False}

        async def go():
            return await parity.run_draws(plan=plan, gate=gate, make_draw=draw, refusal_of=lambda e: None,
                                          timer=asyncio.get_running_loop().time, make_old=old)

        run = run_virtual(go(), self.loop)
        self.assertEqual((made, olds, run.limited, run.held_usd, run.old), ([1, 2, 3], [], "question cap", Decimal("0.45"), None))

    # R8-44 and R8-54: once parity is stopped for the day a question's draws end at once, with no wait.
    def test_a_stopped_day_ends_the_draws_with_no_wait(self):
        room = parity.DrawRoom(StubMeter(stopped=True))
        waited = []

        async def never_wait():
            waited.append(1)
            return False

        room.a_draw_ended = never_wait
        plan = self.plan()
        gate = parity.Gate(plan, lambda: Decimal("0"))

        async def draw(number):
            raise AssertionError("no draw may start")

        async def go():
            return await parity.run_draws(plan=plan, gate=gate, make_draw=draw, refusal_of=lambda e: None,
                                          timer=asyncio.get_running_loop().time, room=room)

        run = run_virtual(go(), self.loop)
        self.assertEqual((run.limited, waited, self.loop.time()), (parity.LIMIT_FAILED_DRAWS, [], 0.0))

    # R8-50: the wait for another question's draw gives up after 1800 s, no sooner and no later.
    def test_the_wait_gives_up_at_1800_seconds(self):
        room = parity.DrawRoom(StubMeter(stopped=False))
        ended = run_virtual(room.a_draw_ended(), self.loop)
        self.assertEqual((ended, self.loop.time()), (False, 1800.0))

    # D-20: one draw that ends lets every waiting draw check again.
    def test_a_draw_that_ends_wakes_every_waiting_draw(self):
        room = parity.DrawRoom(StubMeter(stopped=False))

        async def go():
            first = asyncio.ensure_future(room.a_draw_ended())
            second = asyncio.ensure_future(room.a_draw_ended())
            await asyncio.sleep(1)
            room.close(object(), failed=False, number=1)
            return await asyncio.gather(first, second)

        self.assertEqual((run_virtual(go(), self.loop), self.loop.time()), ([True, True], 1.0))

    # D-03: the first limit that stops the draws keeps its name when a later draw is refused by another.
    def test_the_first_limit_keeps_its_name(self):
        plan = self.plan()
        gate = parity.Gate(plan, lambda: Decimal("0"))
        started = []

        async def draw(number):
            started.append(number)
            await asyncio.sleep(number)
            raise Refused("daily cap" if number == 1 else "model rest")

        async def go():
            return await parity.run_draws(plan=plan, gate=gate, make_draw=draw, refusal_of=lambda e: getattr(e, "limit", None),
                                          timer=asyncio.get_running_loop().time)

        run = run_virtual(go(), self.loop)
        self.assertGreaterEqual(len(started), 2, started)
        self.assertEqual(run.limited, "daily cap")

    # D-23: a reply with no choices whose output tokens reached the limit ended at its limit.
    def test_a_reply_with_no_choices_at_its_token_limit_ended_at_the_limit(self):
        response = SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=16000))
        self.assertTrue(ended_at_limit(response, 16000))


class FailedDrawQuarterTests(ParityTestCase):
    # R8-26 and R8-27: a failed draw's line whose money is no amount (below 0, or not finite) is not counted.
    def test_a_failed_draws_line_with_bad_money_is_unreadable(self):
        for bad in ("-1.00", "Infinity", "NaN"):
            with self.subTest(bad=bad):
                self.tearDown()
                self.setUp()
                good = {"event": spend.DRAW_FAILED_EVENT, "utc_day": TODAY, "run_mode": "tournament", "dry_run": False,
                        "failed_draw_usd": "0.70", "cap_basis_usd": "0", "synthetic_history": True}
                write_history([good, dict(good, failed_draw_usd=bad)])
                meter = self.make_meter(cap="4.00", reserve="0", clock=self.now)
                self.assertEqual(meter.failed_draws_today, Decimal("0.70"))
                self.assertEqual(len(meter.unreadable_lines), 1)

    # D-14: a stop of yesterday is over at the first check of the new UTC day.
    def test_the_stop_ends_with_the_day_at_the_first_check(self):
        moment = [NOW.replace(hour=23, minute=59)]
        meter = self.make_meter(cap="1.00", reserve="0", clock=lambda: moment[0])
        self.assertTrue(meter.parity_stopped(Decimal("0.3851")))
        moment[0] = moment[0] + timedelta(minutes=2)
        self.assertFalse(meter.parity_stopped())

    # D-19: a draw still running at midnight UTC still holds its place in the quarter.
    def test_a_draw_running_over_midnight_is_still_counted(self):
        moment = [NOW.replace(hour=23, minute=59)]
        meter = self.make_meter(cap="4.00", reserve="0", clock=lambda: moment[0])
        self.assertIsNotNone(meter.open_draw(Decimal("0.40")))
        moment[0] = moment[0] + timedelta(minutes=2)
        self.assertEqual(meter.failed_draws_today, Decimal("0"))
        self.assertEqual(meter.draws_running, Decimal("0.40"))

    # D-12: a draw that fails after midnight UTC counts toward the new day's quarter, on the new day's line.
    def test_a_draw_that_fails_after_midnight_counts_on_the_new_day(self):
        moment = [NOW.replace(hour=23, minute=59)]
        meter = self.make_meter(cap="4.00", reserve="0", clock=lambda: moment[0])
        slot = meter.open_draw(Decimal("0.40"))
        slot.booked = Decimal("0.30")
        moment[0] = moment[0] + timedelta(minutes=2)
        meter.close_draw(slot, failed=True, number=1, error_type="SYNTHETIC")
        self.assertEqual(meter.failed_draws_today, Decimal("0.30"))
        [line] = [line for line in self.read_jsonl("forecasts/spend.jsonl") if line["event"] == spend.DRAW_FAILED_EVENT]
        self.assertEqual(line["utc_day"], (NOW + timedelta(days=1)).strftime("%Y-%m-%d"))


class MeasureChecksTests(MeasureTestCase):
    # H-16: a line under the label that is no model call (a rest, a refusal) is neither a draw nor money.
    def test_only_model_calls_count_under_the_label(self):
        rest = dict(booked_line(cost="0.10"), event="call_rested")
        write_log([booked_line(cost="0.10"), rest])
        totals = measure.label_totals(Path("run/spend.jsonl"), DRAW_KEY)
        self.assertEqual((totals.draws, totals.booked, totals.unreadable), (1, Decimal("0.10"), 0))

    # H-18 and H-19: money under the label that is no amount (below 0, or not finite) is never added.
    def test_bad_money_under_the_label_is_unreadable(self):
        for bad in ("-1.00", "Infinity"):
            with self.subTest(bad=bad):
                write_log([booked_line(cost="0.10"), dict(booked_line(cost="0.10"), cap_basis_usd=bad)])
                totals = measure.label_totals(Path("run/spend.jsonl"), DRAW_KEY)
                self.assertEqual((totals.booked, totals.unreadable), (Decimal("0.10"), 1))

    # H-41: a clone whose common folder is not named .git has no main checkout to book in.
    def test_a_common_folder_not_named_git_is_refused(self):
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="C:/SYNTHETIC/bare.repo\n", stderr="")
        with mock.patch.object(measure.subprocess, "run", return_value=done):
            with self.assertRaises(measure.StartRefused):
                PAID_SPEND_LOG(Path("C:/SYNTHETIC/worktree"))

    # D-33: a draw's row counts the measurement's own lines only, not another run's written meanwhile.
    def test_another_runs_line_written_meanwhile_is_not_in_the_draws_row(self):
        seen = []

        async def acompletion(*args, **kwargs):
            if kwargs.get("model") == DRAW_MODEL and not seen:
                seen.append(1)
                with Path("run/spend.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(booked_line(run_mode="dry_run", cost="0.50", at="2026-12-20T06:00:01Z")) + "\n")
            return await self.fake.acompletion(*args, **kwargs)

        code = self.run_measure("--draws", "1", acompletion=acompletion)
        rows = self.result()["draws"]
        self.assertEqual((code, len(seen), len(rows)), (0, 1, 1), self.stderr[-400:])
        self.assertLess(Decimal(rows[0]["booked_usd"]), Decimal("0.50"))

    # RP-06: a draw whose own call got an API error and no reply is left out of the cost per draw.
    def test_an_api_error_with_no_reply_is_left_out_of_the_cost(self):
        row = {"draw": 1, "fixture_id": 6001, "draw_call_made": True, "outcome": "failed", "stage": "draw",
               "failure": "api_error", "at_limit": False, "dropped": False, "booked_usd": "0.3851"}
        [draw] = report.measured_draws({"draws": [row], "inputs": []})
        self.assertFalse(draw.replied)

    # RP-08: a draw whose own call was answered counts in the cost per draw even when a parsing call got no reply.
    def test_a_parsing_timeout_leaves_the_draw_in_the_cost(self):
        row = {"draw": 1, "fixture_id": 6001, "draw_call_made": True, "outcome": "failed", "stage": "parse",
               "failure": "timeout", "at_limit": False, "dropped": False, "booked_usd": "0.15"}
        [draw] = report.measured_draws({"draws": [row], "inputs": []})
        self.assertTrue(draw.replied)

    # RP-15: a draw a limit refused made no call and is not a measured draw.
    def test_a_refused_draw_is_left_out(self):
        made = {"draw": 1, "fixture_id": 6001, "draw_call_made": True, "outcome": "ok", "stage": None,
                "failure": None, "at_limit": False, "dropped": False, "booked_usd": "0.15"}
        refused = dict(made, draw=2, draw_call_made=False, outcome="refused", booked_usd="0")
        self.assertEqual([draw.number for draw in report.measured_draws({"draws": [made, refused], "inputs": []})], [1])
