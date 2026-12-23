"""
Alex's rulings of 21 Dec 2026 on parity (parity.py, GLASS_EARTH_PARITY), by
their numbers in his answers of that day
(research/bot/MONDAY_RULINGS_2026-12-21.md in the desk). The tests of each
ruling carry its number in their names. Everything runs on fakes: no
network, no real clock, no money. All questions, answers and costs are
SYNTHETIC.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

from litellm import ModelResponse
from litellm.types.utils import Choices, Message, Usage

import parity
import spend
from parity_fakes import NOW, TODAY, UNREADABLE, ParityTestCase, binary, choice, history_lines, shares, write_history, yes
from test_parity_rulings import binary_post  # a SYNTHETIC open post of the test area
from virtual_time import run_virtual

OPUS = "openrouter/anthropic/claude-opus-5.5"


def main_module():
    import main

    return main
LUNA = "openrouter/openai/gpt-6-luna"


class Ruling4DrawSettingsTests(ParityTestCase):
    """(rule) "Lower the draws' effort to high (what the template's evidence used) and set max_tokens to 16,000." """

    def test_ruling_4_every_draw_asks_for_effort_high_and_at_most_16000_tokens(self):
        import main

        self.assertEqual(main.PARITY_DRAW_MAX_TOKENS, 16000)
        self.assertEqual(set(parity.DRAW_EFFORT.values()), {"high"})
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1), choice(1)])
        draws = self.fakes.of("draw")
        self.assertEqual(len(draws), 10)
        for draw in draws:
            self.assertEqual(
                (draw["model"], draw["kwargs"]["max_tokens"], draw["kwargs"]["extra_body"]),
                (OPUS, 16000, {"reasoning": {"effort": "high"}}),
            )
            # The effort goes in the request body only, where litellm does not rewrite it.
            self.assertNotIn("reasoning_effort", draw["kwargs"])

    def test_ruling_4_todays_single_call_keeps_its_10000_tokens_and_asks_for_no_effort(self):
        import main

        self.assertEqual(main.FORECASTER_MAX_TOKENS, 10000)
        # With parity on: the unposted single forecast beside the draws.
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        [old] = self.fakes.of("forecast")
        self.assertEqual(old["kwargs"]["max_tokens"], 10000)
        self.assertNotIn("extra_body", old["kwargs"])
        self.assertNotIn("reasoning_effort", old["kwargs"])
        # With parity off: the posted single forecast.
        self.tearDown()
        self.setUp()
        self.forecast(self.parity_bot(on=False), [binary(1)])
        [posted] = self.fakes.of("forecast")
        self.assertEqual(posted["kwargs"]["max_tokens"], 10000)
        self.assertNotIn("extra_body", posted["kwargs"])
        self.assertEqual(self.fakes.of("draw"), [])

    def test_ruling_4_every_worst_case_of_a_draw_follows_from_the_16000_tokens(self):
        import main
        from spend import price_for

        bot = self.parity_bot()
        question = binary(1)
        draw_worst = bot._forecast_worst(question, bot.parity.model, main.PARITY_DRAW_MAX_TOKENS)
        old_worst = bot._forecast_worst(question, main.DEFAULT_FORECASTER, main.FORECASTER_MAX_TOKENS)
        # (c) The draw's own call is dearer by 6,000 more tokens out at the model's listed price; its
        # parsing reads a longer answer, so it is dearer too.
        output_price = price_for(OPUS).completion
        self.assertGreater(draw_worst - old_worst, 6000 * output_price)
        self.assertEqual((draw_worst, old_worst), (Decimal("0.3851404"), Decimal("0.2603404")))
        # The plan and the gate count that worst case, and the model's own limit is the same number.
        self.forecast(bot, [question])
        plan = self.notes()[90001]["plan"]
        self.assertEqual(plan["draw_worst_case_usd"], "0.3851404")
        self.assertEqual(bot._parity_llm.max_output_tokens, 16000)
        self.assertEqual(bot._parity_llm.litellm_kwargs["max_tokens"], 16000)

    def test_ruling_4_the_run_and_the_record_name_effort_high(self):
        settings = parity.settings_from_env({parity.PARITY_ENV: "true"})
        self.assertIn("at reasoning effort high", settings.describe())
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(self.notes()[90001]["effort"], "high")


class Ruling5CutOffDrawsTests(ParityTestCase):
    """(rule) "Drop draws that end at the limit. Never read cut-off reasoning as an answer." """

    # A value no other draw gives, so a dropped draw that was read anyway would show.
    CUT = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\nProbability: 37.37%"

    def run_binary(self, endings, answers=None, **bot):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50), **(answers or {})}
        self.fakes.draw_endings = endings
        self.fakes.single_answer = yes(64)
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "draw": "0.05", "parser": "0.0002", "forecast": "0.04"}
        made = self.parity_bot(max_usd="5.00", **bot)
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [binary(1)])
        lines = [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]
        return made, report, lines

    def test_ruling_5_a_draw_that_ends_at_the_limit_is_dropped_even_with_a_final_answer(self):
        bot, report, lines = self.run_binary({2: {"finish_reason": "length"}}, {2: self.CUT})
        note = self.notes()[90001]
        draws = {draw["n"]: draw for draw in note["draws"]}
        self.assertEqual((draws[2]["outcome"], draws[2]["error"]), ("failed", "CutOffAtLimit"))
        self.assertNotIn("forecast", draws[2])
        # The median of 10, 30, 40 and 50: the dropped draw's 37.37 is used nowhere.
        self.assertEqual((note["draws_read"], report.prediction), (4, 0.35))
        self.assertNotIn("37.37", json.dumps(note))
        self.assertNotIn("0.3737", json.dumps(note))
        # It was never sent to the parsing: two parsing calls for each draw read and for the single forecast.
        self.assertEqual(len(self.fakes.of("parser")), 2 * 4 + 2)
        # Its money stays booked, as the call it was: answered, at what it cost.
        calls = [line for line in self.spend() if line.get("purpose") == parity.FORECASTER_PURPOSE and line["model"] == "anthropic/claude-opus-5.5"]
        self.assertEqual([(line["outcome"], line["cost_usd"]) for line in calls], [("ok", "0.05")] * 5)
        self.assertEqual(self.total(self.spend(), purpose=parity.FORECASTER_PURPOSE), 5 * Decimal("0.05") + 8 * Decimal("0.0002"))
        self.assertEqual(
            lines,
            ["Parity: question 90001 (post 9001): 4 of 5 draws read: 1 failed (1 CutOffAtLimit); posted: the draws' aggregate"],
        )

    def test_ruling_5_output_tokens_at_the_limit_drop_the_draw_whatever_its_finish_reason(self):
        _, report, _ = self.run_binary({2: {"output_tokens": 16000}, 4: {"output_tokens": 15999}}, {2: self.CUT})
        draws = {draw["n"]: draw for draw in self.notes()[90001]["draws"]}
        self.assertEqual((draws[2]["outcome"], draws[2]["error"]), ("failed", "CutOffAtLimit"))
        # One token under the limit, ended by the model itself: read.
        self.assertEqual((draws[4]["outcome"], draws[4]["forecast"]), ("ok", {"probability_yes": 0.4}))
        self.assertEqual(report.prediction, 0.35)

    def test_ruling_5_cut_off_reasoning_is_never_read_as_an_answer(self):
        # 20 Dec 2026 (m): four paid draws ended at their limit with no answer text, and their reasoning
        # text was read as the answer. Draw 2 is such a reply. Draw 4 has no answer text either, and was
        # not cut off: its reasoning is not an answer either.
        endings = {
            2: {"finish_reason": "length", "output_tokens": 16000, "reasoning": self.CUT},
            4: {"reasoning": self.CUT},
        }
        _, report, lines = self.run_binary(endings)
        note = self.notes()[90001]
        draws = {draw["n"]: draw for draw in note["draws"]}
        self.assertEqual((draws[2]["outcome"], draws[2]["error"]), ("failed", "CutOffAtLimit"))
        self.assertEqual((draws[4]["outcome"], draws[4]["error"]), ("failed", "NoAnswerText"))
        # The median of 10, 30 and 50, and no parsing call for either reply.
        self.assertEqual((note["draws_read"], note["retried"], report.prediction), (3, False, 0.3))
        self.assertEqual(len(self.fakes.of("parser")), 2 * 3 + 2)
        for request in self.fakes.of("parser"):
            self.assertNotIn("37.37", request["prompt"])
        self.assertNotIn("37.37", json.dumps(note))
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 3 of 5 draws read: 2 failed (1 CutOffAtLimit, 1 NoAnswerText); "
                "posted: the draws' aggregate"
            ],
        )

    def test_ruling_5_dropped_draws_count_as_failed_for_the_three_of_five_rule(self):
        # Three of the five end at the limit: two are read, so one more round makes the one draw missing.
        endings = {n: {"finish_reason": "length"} for n in (1, 3, 5)}
        _, report, lines = self.run_binary(endings, {6: yes(60)})
        note = self.notes()[90001]
        self.assertEqual([(d["n"], d["outcome"]) for d in note["draws"]],
                         [(1, "failed"), (2, "ok"), (3, "failed"), (4, "ok"), (5, "failed"), (6, "ok")])
        self.assertEqual((note["draws_read"], note["retried"], report.prediction), (3, True, 0.4))
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 3 of 5 draws read: 3 failed (3 CutOffAtLimit); "
                "its one retry round was made; posted: the draws' aggregate"
            ],
        )

    def test_ruling_5_holds_for_a_multiple_choice_draw_too(self):
        self.fakes.draw_answers = {n: shares(50, 30, 20) for n in range(1, 6)}
        self.fakes.draw_answers[3] = shares(1, 1, 98)
        self.fakes.draw_endings = {3: {"finish_reason": "length"}}
        self.forecast(self.parity_bot(max_usd="5.00"), [choice(1)])
        note = self.notes()[95001]
        self.assertEqual([d["outcome"] for d in note["draws"]], ["ok", "ok", "failed", "ok", "ok"])
        self.assertEqual(note["posted"]["forecast"], {"probabilities": [0.5, 0.3, 0.2]})

    def test_ruling_5_only_the_models_that_forecast_drop_such_replies(self):
        # The draws' model, and since 24 Dec 2026 today's own forecasters too (tests/test_refused_replies.py).
        bot = self.parity_bot()
        self.assertTrue(bot._parity_llm.whole_answers_only)
        others = [bot.get_llm(name, "llm") for name in ("researcher", "parser", "summarizer")]
        others += [bot._degraded_researcher]
        for llm in others:
            if llm is not None:
                self.assertFalse(llm.whole_answers_only, llm.model)

    def test_ruling_5_todays_single_call_is_held_to_it_too(self):
        # A single forecast that ended at its limit with a final answer was read as before until 24 Dec
        # 2026 when it is posted, here with parity off, and until Alex's answer 4 of 21 Dec 2026, evening,
        # when it is not (tests/test_parity_evening_dec21.py). Now each such reply is a failed try.
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        self.fakes.single_answer = yes(64)
        [report] = self.forecast(self.parity_bot(on=False), [binary(1)])
        self.assertIsInstance(report, BaseException)
        self.tearDown()
        self.setUp()
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        self.fakes.single_answer = yes(64)
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(self.notes()[90001]["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})


class Ruling5ReplyChecksTests(ParityTestCase):
    """What counts as a reply that ended at its limit, and as answer text (metered_llm.py)."""

    @staticmethod
    def reply(content, *, finish_reason="stop", output_tokens=50, reasoning=None):
        message = Message(content=content, role="assistant", reasoning_content=reasoning)
        return ModelResponse(
            id="synthetic",
            model="synthetic",
            choices=[Choices(finish_reason=finish_reason, index=0, message=message)],
            usage=Usage(prompt_tokens=10, completion_tokens=output_tokens, total_tokens=10 + output_tokens),
        )

    def test_ruling_5_a_reply_ended_at_its_limit_by_its_finish_reason_or_its_tokens(self):
        from metered_llm import ended_at_limit

        self.assertFalse(ended_at_limit(self.reply("SYNTHETIC"), 16000))
        self.assertTrue(ended_at_limit(self.reply("SYNTHETIC", finish_reason="length"), 16000))
        self.assertTrue(ended_at_limit(self.reply("SYNTHETIC", output_tokens=16000), 16000))
        self.assertTrue(ended_at_limit(self.reply("SYNTHETIC", output_tokens=16001), 16000))
        self.assertFalse(ended_at_limit(self.reply("SYNTHETIC", output_tokens=15999), 16000))
        # A reply with nothing to read is not called cut off.
        self.assertFalse(ended_at_limit(object(), 16000))

    def test_ruling_5_reasoning_text_is_not_answer_text(self):
        from metered_llm import has_answer_text

        self.assertTrue(has_answer_text(self.reply("SYNTHETIC")))
        for content in (None, "", "  \n"):
            self.assertFalse(has_answer_text(self.reply(content, reasoning="SYNTHETIC reasoning")), repr(content))
        self.assertFalse(has_answer_text(object()))


class Ruling6RoomForTheSingleForecastTests(ParityTestCase):
    """
    (rule) "Keep the 0.80 cap, but always make room in it for the sealed single forecast before draws 4 and
    5. It is the other half of every round 2 pair."

    (c) For the tests' binary question a draw's worst case is US$0.3851 and the single forecast's US$0.2603.
    """

    # 20 Dec 2026 (m): US$0.1486 a draw on average, US$0.1482 of it the draw call and US$0.0004 its two
    # parsing calls (research/bot/PARITY_MEASURE_2026-12-20.md in the desk).
    MEAN_20_DEC = {"draw": "0.1482", "parser": "0.0002"}

    def run_question(self, costs, answers=None, **bot):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50), **(answers or {})}
        self.fakes.single_answer = yes(64)
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "parser": "0.0002", "forecast": "0.04", **costs}
        made = self.parity_bot(**bot)
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [binary(1)])
        lines = [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]
        order = [request["kind"] for request in self.fakes.requests if request["kind"] in ("draw", "forecast")]
        return made, report, self.notes()[90001], lines, order

    def gate(self, booked, **plan):
        values = dict(room=Decimal("9"), draw_worst=Decimal("0.3851404"), old_worst=Decimal("0.2603404"), max_usd=Decimal("0.80"))
        values.update(plan)
        spent = {"usd": Decimal(booked)}
        gate = parity.Gate(parity.choose_plan(**values), lambda: spent["usd"])
        return gate, spent

    def test_ruling_6_the_gate_holds_the_single_forecasts_worst_case_before_draws_4_and_5_only(self):
        gate, _ = self.gate("0")
        self.assertEqual(gate.plan.level, parity.LEVEL_FULL)
        self.assertEqual([gate.held_for_old(number) for number in (1, 2, 3, 4, 5)],
                         [0, 0, 0, Decimal("0.2603404"), Decimal("0.2603404")])
        # The retry round's draws are made to reach three: nothing is held before them.
        self.assertEqual([gate.held_for_old(number, retry=True) for number in (6, 7, 8)], [0, 0, 0])
        # Once that forecast has been made, or left out, nothing more is held for it.
        gate.old_settled = True
        self.assertEqual(gate.held_for_old(4), 0)
        # A plan without it holds nothing.
        short, _ = self.gate("0", room=Decimal("0.60"), max_usd=Decimal("5"), draw_worst=Decimal("0.10"), old_worst=Decimal("0.25"))
        self.assertEqual((short.plan.level, short.held_for_old(4)), (parity.LEVEL_FIVE, 0))

    def test_ruling_6_what_is_held_counts_against_the_cap_and_the_plan_like_a_call(self):
        gate, spent = self.gate("0.15")
        draw, held = gate.plan.draw_worst_usd, gate.held_for_old(4)
        # 0.15 + 0.3851 + 0.2603 is under 0.80 by a hair; one cent more is not.
        self.assertIsNone(gate.refusal(draw, held=held))
        spent["usd"] = Decimal("0.16")
        self.assertEqual(gate.refusal(draw, held=held), "question cap")
        self.assertIsNone(gate.refusal(draw))
        # The plan's extra is checked with it too.
        roomy, spent = self.gate("0", max_usd=Decimal("5.00"), room=Decimal("2.20"))
        self.assertEqual(roomy.plan.extra_usd, 5 * Decimal("0.3851404") + Decimal("0.2603404"))
        spent["usd"] = Decimal("1.60")
        self.assertIsNone(roomy.refusal(draw))
        self.assertEqual(roomy.refusal(draw, held=held), "plan")

    def test_ruling_6_finding_6_why_the_single_forecast_was_never_made_at_20_decs_costs(self):
        # The gate as it was asked on 20 Dec: after the draws, and only when no limit had stopped them. Five
        # draws at that day's mean book US$0.743 with nothing else booked (m). The single forecast's check
        # then needs US$0.5397 or less booked (c), so it was refused, and when the cap stopped the draws
        # earlier it was dropped without being asked. Either way it was never made.
        gate, spent = self.gate("0")
        spent["usd"] = 5 * Decimal("0.1486")
        self.assertEqual(gate.refusal(gate.plan.old_worst_usd), "question cap")
        self.assertEqual(Decimal("0.80") - gate.plan.old_worst_usd, Decimal("0.5396596"))
        # Asked after three draws at that mean, it fits.
        spent["usd"] = 3 * Decimal("0.1486")
        self.assertIsNone(gate.refusal(gate.plan.old_worst_usd))

    def test_ruling_6_at_20_decs_mean_cost_a_question_gets_three_draws_and_the_single_forecast(self):
        _, report, note, lines, order = self.run_question(self.MEAN_20_DEC)
        # 0.0803 of research and summary, then 0.1486 a draw: 0.5261 after three. A fourth draw's worst
        # case would pass the cap by itself; the single forecast's fits (0.7864), and is made.
        self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
        self.assertEqual((note["draws_read"], note["stopped_by"], note["kept_for_old_usd"]), (3, "question cap", None))
        self.assertEqual((note["old"]["made"], note["old"]["forecast"], note["old"]["tries"]), (True, {"probability_yes": 0.64}, 1))
        self.assertNotIn("before_draw", note["old"])
        self.assertEqual(note["cost_usd"], {"before_the_draws": "0.0803", "parity_forecaster": "0.4458", "parity_old_shadow": "0.0404"})
        self.assertEqual((report.prediction, note["posted"]["source"]), (0.2, "draws"))
        self.assertEqual(
            lines,
            ["Parity: question 90001 (post 9001): 3 of 5 draws read: the question cap stopped the draws; posted: the draws' aggregate"],
        )

    def test_ruling_6_at_20_decs_own_costs_in_run_order_each_question_gets_its_single_forecast(self):
        # The draw calls of 20 Dec by question, in run order, less their parsing (m). 990001's five ended at
        # the 10,000 limit of that day at US$0.2033 each, and are counted here as draws that were read.
        costs = {
            6001: ["0.1185", "0.1158", "0.1849", "0.1134", "0.1618"],
            6002: ["0.1106", "0.1033", "0.0953", "0.0900", "0.1830"],
            990001: ["0.2033", "0.2034", "0.2035", "0.2032", "0.2033"],
        }
        seen = {}
        for name, draws in costs.items():
            self.tearDown()
            self.setUp()
            self.fakes.draw_costs = {number: cost for number, cost in enumerate(draws, start=1)}
            _, _, note, _, order = self.run_question({})
            seen[name] = (order.count("draw"), note["draws_read"], note["old"]["made"], note["old"].get("before_draw"))
            self.assertLessEqual(sum(Decimal(amount) for amount in note["cost_usd"].values()), Decimal("0.80"))
        self.assertEqual(
            seen,
            {
                # Three draws book 0.5007 with the research: a fourth has no room, the single forecast has.
                6001: (3, 3, True, None),
                # Three book 0.3907: only the single forecast's room is in the way of draw 4. It is made
                # first, at 0.0404, and draw 4 then has no room (0.8162 at its worst).
                6002: (3, 3, True, 4),
                # Two book 0.4878: a third has no room, and the single forecast has.
                990001: (2, 2, True, None),
            },
        )

    def test_ruling_6_cheap_draws_get_the_single_forecast_before_draw_4_and_then_all_five(self):
        _, report, note, lines, order = self.run_question({"draw": "0.05"})
        # 0.2315 after three draws: draw 4 fits (0.6166) but not with the single forecast's room (0.8770).
        # Made then, it books 0.0404, nothing more is held for it, and draws 4 and 5 fit.
        self.assertEqual(order, ["draw", "draw", "draw", "forecast", "draw", "draw"])
        self.assertEqual((note["draws_read"], note["stopped_by"], note["kept_for_old_usd"]), (5, None, None))
        self.assertEqual((note["old"]["made"], note["old"]["before_draw"], note["old"]["forecast"]), (True, 4, {"probability_yes": 0.64}))
        self.assertEqual(note["cost_usd"], {"before_the_draws": "0.0803", "parity_forecaster": "0.2520", "parity_old_shadow": "0.0404"})
        self.assertEqual((report.prediction, lines), (0.3, []))
        # It is today's single call: its own model, its 10,000 tokens, no reasoning effort, and its own purpose.
        [single] = self.fakes.of("forecast")
        self.assertEqual(single["kwargs"]["max_tokens"], 10000)
        self.assertNotIn("extra_body", single["kwargs"])
        self.assertEqual(self.calls_by_purpose()[parity.OLD_FORECAST_PURPOSE], 3)
        self.assertEqual(self.calls_by_purpose()["forecaster"], 0)

    def test_ruling_6_very_cheap_draws_need_no_change_of_order(self):
        # 0.0803 + 3 x 0.0104 = 0.1115 after three draws: draw 4 fits with the single forecast's room
        # (0.7570), and so does draw 5 (0.7674). The single forecast is made after the draws, as before.
        _, _, note, lines, order = self.run_question({"draw": "0.01"})
        self.assertEqual(order, ["draw"] * 5 + ["forecast"])
        self.assertEqual((note["draws_read"], note["old"]["made"], lines), (5, True, []))
        self.assertNotIn("before_draw", note["old"])

    def test_ruling_6_draws_1_to_3_are_checked_as_before(self):
        # 0.0803 + 2 x 0.16 = 0.4003 before draw 3: it fits by itself (0.7854) and would not with the
        # single forecast's room. Nothing is held before it, so it starts.
        _, _, note, _, order = self.run_question({"draw": "0.1596"})
        self.assertEqual(order[:3], ["draw", "draw", "draw"])
        self.assertEqual((note["draws_read"], note["stopped_by"]), (3, "question cap"))
        # 0.5603 booked: the single forecast has no room left (0.8206), and the record says so.
        self.assertEqual(note["old"], {"made": False, "why": "question cap", "tries": 0})

    def test_ruling_6_with_fewer_than_three_read_the_draws_stop_at_the_room_kept_and_the_forecast_is_made(self):
        # Draw 2 cannot be read. 0.2315 is booked after three: only the single forecast's room is in
        # the way of draw 4, and with two read the draws stop there. The forecast is made from that room.
        _, report, note, lines, order = self.run_question({"draw": "0.05"}, {2: UNREADABLE})
        self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
        self.assertEqual((note["draws_read"], note["stopped_by"], note["kept_for_old_usd"]), (2, "question cap", "0.2603404"))
        self.assertEqual((note["old"]["made"], note["posted"]["source"], report.prediction), (True, "draws", 0.2))
        self.assertNotIn("before_draw", note["old"])
        [line] = lines
        self.assertIn("2 of 5 draws read: 1 failed (1 ", line)
        self.assertIn(
            "the question cap stopped the draws, with US$0.2603 of it kept for today's single forecast; "
            "posted: the draws' aggregate",
            line,
        )

    def test_ruling_6_with_no_draw_read_the_question_gets_todays_single_call_once(self):
        # Three unreadable draws at 0.05: the draws stop at the room kept, none stands, and today's single
        # call is the posted forecast. No second, unposted one is paid for.
        answers = {1: UNREADABLE, 2: UNREADABLE, 3: UNREADABLE}
        _, report, note, lines, order = self.run_question({"draw": "0.05"}, answers)
        self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
        self.assertEqual((note["draws_read"], note["posted"]["source"], report.prediction), (0, "single call", 0.64))
        self.assertEqual(note["old"], {"made": False, "why": "the posted forecast is today's single call"})
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertEqual(self.calls_by_purpose()[parity.OLD_FORECAST_PURPOSE], 0)
        [line] = lines
        self.assertIn("posted: today's single call", line)

    def test_ruling_6_the_retry_round_holds_nothing_back(self):
        # Two of five very cheap draws are read, so one more is made to reach three, with nothing held.
        gate, spent = self.gate("0")
        made = []

        async def draw(number):
            made.append(number)
            spent["usd"] += Decimal("0.01")
            if number in (1, 2, 3):
                raise ValueError("SYNTHETIC")
            return number

        async def go():
            return await parity.run_draws(
                plan=gate.plan, gate=gate, make_draw=draw, refusal_of=lambda error: None,
                timer=asyncio.get_running_loop().time,
            )

        run = run_virtual(go(), self.loop)
        self.assertEqual((made, run.retried, len(run.read), run.limited), ([1, 2, 3, 4, 5, 6], True, 3, None))

    def test_ruling_6_the_days_cap_still_leaves_the_single_forecast_out(self):
        from spend import SpendCapReached

        self.assertEqual(parity.LIMITS_THAT_DROP_OLD, {"daily cap", "model rest"})
        answers = {2: SpendCapReached("SYNTHETIC refusal")}
        _, _, note, _, order = self.run_question({"draw": "0.05"}, answers)
        self.assertEqual(order, ["draw", "draw"])
        self.assertEqual((note["stopped_by"], note["old"]), ("daily cap", {"made": False, "why": "daily cap", "tries": 0}))

    def test_ruling_6_the_single_forecast_is_never_posted_and_never_changes_the_posted_value(self):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.single_answer = yes(64)
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "parser": "0.0002", "forecast": "0.04", "draw": "0.05"}
        self.forecast(self.parity_bot(publish=True), [binary(1)])
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90001, "probability_yes": 0.3, "source": "api"}])
        [comment] = self.metaculus.comments()
        for old in ("64%", "64.0%", "0.64"):
            self.assertNotIn(old, comment["text"])


class Ruling8FailedDrawQuarterTests(ParityTestCase):
    """
    (rule) "The daily cap stays one hard total for everything. Inside it, failed draws may book at most a
    quarter of the cap; past that, parity stops for the day and questions get today's single call."
    """

    def meter(self, cap="4.00", **kwargs):
        return self.make_meter(cap=cap, reserve="0", clock=kwargs.pop("clock", self.now), **kwargs)

    @staticmethod
    def call(meter, slot, cost=None, *, worst="0.30", model=OPUS, purpose=parity.FORECASTER_PURPOSE):
        """One call made inside a draw (slot) or outside any (None): answered at `cost`, or failed at its worst case."""
        token = spend.current_draw.set(slot)
        try:
            reservation = meter.reserve_call(Decimal(worst), model, purpose)
        finally:
            spend.current_draw.reset(token)
        if cost is None:
            meter.settle_failed(reservation, "SyntheticOutage")
        else:
            meter.settle(reservation, spend.CallUsage(10, 10, None, Decimal(cost)))

    def lines(self, event):
        return [line for line in self.read_jsonl("forecasts/spend.jsonl") if line.get("event") == event]

    def failed_draw(self, meter, amount, worst="0.30"):
        """A draw that failed after booking `amount`."""
        slot = meter.open_draw(Decimal(worst))
        self.call(meter, slot, amount, worst=worst)
        meter.close_draw(slot, failed=True, number=1, error_type="SyntheticUnreadable")

    # ---------------------------------------------------------------- the meter

    def test_ruling_8_the_quarter_is_a_quarter_of_the_days_cap(self):
        self.assertEqual(spend.FAILED_DRAW_SHARE, Decimal("0.25"))
        self.assertEqual(self.meter("19.40").failed_draw_allowance, Decimal("4.85"))
        self.assertEqual(self.meter("4.00").failed_draw_allowance, Decimal("1.00"))

    def test_ruling_8_a_draw_starts_only_if_failed_draws_running_draws_and_its_own_worst_case_fit(self):
        meter = self.meter("4.00")
        first, second, third = (meter.open_draw(Decimal("0.30")) for _ in range(3))
        self.assertEqual(meter.draws_running, Decimal("0.90"))
        # 0.90 running and 0.30 more would pass the quarter of 1.00: not now. Parity has not stopped.
        self.assertIsNone(meter.open_draw(Decimal("0.30")))
        self.assertFalse(meter.parity_stopped())
        # A draw that is read frees its place.
        self.call(meter, first, "0.12")
        meter.close_draw(first, failed=False, number=1)
        self.assertEqual((meter.draws_running, meter.failed_draws_today), (Decimal("0.60"), Decimal("0")))
        fourth = meter.open_draw(Decimal("0.30"))
        self.assertIsNotNone(fourth)
        # A draw that fails frees its place and leaves what it booked: 0.30 failed, 0.60 running.
        self.call(meter, second)
        meter.close_draw(second, failed=True, number=2, error_type="SyntheticOutage")
        self.assertEqual((meter.draws_running, meter.failed_draws_today), (Decimal("0.60"), Decimal("0.30")))
        # 0.30 failed + 0.60 running + 0.30 > 1.00, and 0.10 fits exactly.
        self.assertIsNone(meter.open_draw(Decimal("0.30")))
        self.assertIsNotNone(meter.open_draw(Decimal("0.10")))
        self.assertFalse(meter.parity_stopped())
        for amount in ("0.30", 0.30, 1):
            with self.assertRaises(TypeError):
                meter.open_draw(amount)

    def test_ruling_8_a_failed_draw_counts_all_it_booked_and_a_read_draw_nothing(self):
        meter = self.meter("4.00")
        # An answer that could not be read: the draw call and both parsing calls were answered and paid.
        unread = meter.open_draw(Decimal("0.30"))
        self.call(meter, unread, "0.12")
        self.call(meter, unread, "0.0002", model=LUNA, worst="0.01")
        self.call(meter, unread, "0.0002", model=LUNA, worst="0.01")
        meter.close_draw(unread, failed=True, number=1, error_type="ValueError")
        # A call that failed: booked at its worst case.
        down = meter.open_draw(Decimal("0.30"))
        self.call(meter, down)
        meter.close_draw(down, failed=True, number=2, error_type="SyntheticOutage")
        # A draw that was read, a failed draw that booked nothing, and a failed call outside any draw.
        read = meter.open_draw(Decimal("0.30"))
        self.call(meter, read, "0.15")
        meter.close_draw(read, failed=False, number=3)
        refused = meter.open_draw(Decimal("0.30"))
        meter.close_draw(refused, failed=True, number=4, error_type="SpendCapReached")
        self.call(meter, None, purpose=parity.OLD_FORECAST_PURPOSE, worst="0.26")
        self.assertEqual(meter.failed_draws_today, Decimal("0.4204"))
        self.assertEqual(meter.draws_running, Decimal("0"))
        failed = self.lines(spend.DRAW_FAILED_EVENT)
        self.assertEqual(
            [(line["draw"], line["error_type"], line["failed_draw_usd"], line["cap_basis_usd"]) for line in failed],
            [(1, "ValueError", "0.1204", "0"), (2, "SyntheticOutage", "0.30", "0")],
        )
        self.assertEqual(failed[1]["failed_draws_usd"], "0.4204")
        self.assertEqual(failed[1]["failed_draw_allowance_usd"], "1.0000")
        # The log's own lines add nothing to the day's total: the calls' lines hold the money.
        self.assertEqual(meter.spent_today, Decimal("0.1204") + Decimal("0.30") + Decimal("0.15") + Decimal("0.26"))
        self.assertEqual(self.meter("4.00").spent_today, meter.spent_today)
        # Closing a slot again changes nothing.
        meter.close_draw(down, failed=True, number=2, error_type="SyntheticOutage")
        self.assertEqual((meter.failed_draws_today, len(self.lines(spend.DRAW_FAILED_EVENT))), (Decimal("0.4204"), 2))

    def test_ruling_8_parity_stops_once_a_draw_could_not_start_even_with_none_running(self):
        meter = self.meter("4.00")
        self.failed_draw(meter, "0.71")
        self.assertFalse(meter.parity_stopped())
        # 0.71 failed and 0.29 fit the quarter of 1.00 exactly: that draw may start, and asking changes nothing.
        self.assertFalse(meter.parity_stopped(Decimal("0.29")))
        self.assertEqual(self.lines(spend.PARITY_STOPPED_EVENT), [])
        # 0.30 does not fit with nothing running: parity stops for the day, and the log says so once.
        self.assertIsNone(meter.open_draw(Decimal("0.30")))
        self.assertTrue(meter.parity_stopped())
        self.assertIsNone(meter.open_draw(Decimal("0.01")))
        self.assertTrue(meter.parity_stopped(Decimal("0.01")))
        [line] = self.lines(spend.PARITY_STOPPED_EVENT)
        self.assertEqual(
            (line["worst_case_usd"], line["failed_draws_usd"], line["failed_draw_allowance_usd"], line["cap_basis_usd"]),
            ("0.30", "0.71", "1.0000", "0"),
        )
        self.assertEqual(meter.draws_running, Decimal("0"))

    def test_ruling_8_the_failed_draws_and_the_stop_hold_across_runs_and_end_with_the_utc_day(self):
        moment = [NOW.replace(hour=22)]
        meter = self.meter("4.00", clock=lambda: moment[0])
        self.failed_draw(meter, "0.71")
        # The next run of the day reads what failed draws have booked.
        later = self.meter("4.00", clock=lambda: moment[0])
        self.assertEqual((later.failed_draws_today, later.parity_stopped()), (Decimal("0.71"), False))
        self.assertTrue(later.parity_stopped(Decimal("0.30")))
        # And the run after that reads the stop.
        third = self.meter("4.00", clock=lambda: moment[0])
        self.assertEqual((third.failed_draws_today, third.parity_stopped()), (Decimal("0.71"), True))
        self.assertIsNone(third.open_draw(Decimal("0.01")))
        self.assertEqual(len(self.lines(spend.PARITY_STOPPED_EVENT)), 1)
        # After midnight UTC the quarter is the new day's: in a run that is still going, and in a new one.
        moment[0] += timedelta(hours=3)
        for one in (meter, later, third, self.meter("4.00", clock=lambda: moment[0])):
            self.assertEqual((one.failed_draws_today, one.parity_stopped()), (Decimal("0"), False))
            slot = one.open_draw(Decimal("0.30"))
            self.assertIsNotNone(slot)
            one.close_draw(slot, failed=False, number=1)

    def test_ruling_8_the_daily_cap_stays_one_hard_total(self):
        from spend import SpendCapReached

        meter = self.meter("4.00")
        # US$3.80 is spent on other calls: the quarter for failed draws has all its room, the cap has not.
        self.call(meter, None, "3.80", worst="3.90", purpose="forecaster")
        slot = meter.open_draw(Decimal("0.30"))
        self.assertIsNotNone(slot)
        with self.assertRaises(SpendCapReached):
            self.call(meter, slot, "0.10")
        meter.close_draw(slot, failed=True, number=1, error_type="SpendCapReached")
        self.assertEqual((meter.spent_today, meter.failed_draws_today), (Decimal("3.80"), Decimal("0")))
        # And failed draws are counted inside the cap, never beside it: what one books is spent like any call.
        fresh = self.meter("4.00")
        self.failed_draw(fresh, "0.15", worst="0.20")
        self.assertEqual((fresh.spent_today, fresh.failed_draws_today, fresh.remaining()), (Decimal("3.95"), Decimal("0.15"), Decimal("0.05")))

    def test_ruling_8_a_failed_draws_line_that_cannot_be_read_counts_against_the_cap(self):
        write_history([{"event": spend.DRAW_FAILED_EVENT, "utc_day": TODAY, "failed_draw_usd": "SYNTHETIC", "cap_basis_usd": "0"}])
        meter = self.meter("4.00")
        self.assertEqual(len(meter.unreadable_lines), 1)
        self.assertGreater(meter.spent_today, Decimal("0"))

    # ---------------------------------------------------------------- the bot

    def run_questions(self, bot, questions):
        with self.assertLogs("run_log", level="INFO") as logs:
            reports = self.forecast(bot, questions)
        lines = [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]
        return reports, lines

    def test_ruling_8_a_draw_that_fails_is_counted_with_what_it_booked(self):
        # Draw 1's call fails outright (its worst case, US$0.3225 (c)), draw 2 ends at its limit (what it
        # cost), draw 3 gives an answer that cannot be read (what it cost, and its parsing: the only
        # parsing calls here), and every other draw fails like draw 1.
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "draw": "0.05", "parser": "0.0002", "forecast": "0.04"}
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 40)}
        self.fakes.draw_answers.update({2: yes(20), 3: UNREADABLE})
        self.fakes.draw_endings = {2: {"finish_reason": "length"}}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        failed = sorted(self.lines(spend.DRAW_FAILED_EVENT), key=lambda line: line["draw"])
        # Five draws and three of the retry round: the plan's money ends there.
        self.assertEqual([line["draw"] for line in failed], list(range(1, 9)))
        self.assertEqual({(line["question_id"], line["post_id"]) for line in failed}, {(90001, 9001)})
        self.assertEqual([line["error_type"] for line in failed[:2]], ["RuntimeError", "CutOffAtLimit"])
        self.assertEqual([line["failed_draw_usd"] for line in failed[:2]], ["0.322476", "0.05"])
        parsing = [
            Decimal(line["cap_basis_usd"])
            for line in self.spend()
            if line.get("purpose") == parity.FORECASTER_PURPOSE and line["model"] != "anthropic/claude-opus-5.5"
        ]
        self.assertTrue(parsing)
        self.assertEqual(Decimal(failed[2]["failed_draw_usd"]), Decimal("0.05") + sum(parsing))
        # Together they are all that was booked under the draws' purpose, and all of it inside the day's cap.
        booked = [Decimal(line["cap_basis_usd"]) for line in self.spend() if line.get("purpose") == parity.FORECASTER_PURPOSE]
        self.assertEqual(sum(Decimal(line["failed_draw_usd"]) for line in failed), sum(booked))
        self.assertEqual(bot.meter.failed_draws_today, sum(booked))
        self.assertEqual(bot.meter.draws_running, Decimal("0"))
        self.assertEqual(bot.meter.spent_today, self.total(self.spend()))
        # No line holds a word of an answer or of an error's message.
        for line in failed:
            self.assertNotIn("SYNTHETIC", json.dumps(line))

    def test_ruling_8_past_the_quarter_parity_stops_for_the_day_and_questions_get_todays_single_call(self):
        # A cap of US$4.00: failed draws may book US$1.00. Every draw's call fails and books its worst
        # case, US$0.3225 (c); a draw is checked at its whole worst case, parsing included, US$0.3851 (c).
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "parser": "0.0002", "forecast": "0.04"}
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 40)}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(cap="4.00")
        reports, lines = self.run_questions(bot, [binary(1), binary(2), binary(3), binary(4)])
        # Question 1 loses two draws (its own cap has no room for a third). Before question 2, failed
        # draws have booked US$0.6450 and one more draw could not fit in the US$1.00: parity stops.
        self.assertEqual(len(self.fakes.of("draw")), 2)
        self.assertEqual([report.prediction for report in reports], [0.64] * 4)
        notes = self.notes()
        self.assertEqual([notes[90000 + n]["posted"]["source"] for n in (1, 2, 3, 4)], ["single call"] * 4)
        self.assertEqual([notes[90000 + n]["level"] for n in (1, 2, 3, 4)], ["five_and_old", "single", "single", "single"])
        self.assertEqual(bot.meter.failed_draws_today, 2 * Decimal("0.322476"))
        self.assertTrue(bot.meter.parity_stopped())
        stopped = (
            "0 of 5 draws read: the plan gave none: parity is stopped for the day: failed draws have booked "
            "US$0.6450 of the US$1.0000 they may, a quarter of the day's cap, and a draw's worst case here is "
            "US$0.3851; posted: today's single call"
        )
        self.assertEqual(lines[1:], [f"Parity: question {90000 + n} (post {9000 + n}): {stopped}" for n in (2, 3, 4)])
        [line] = self.lines(spend.PARITY_STOPPED_EVENT)
        self.assertEqual((line["question_id"], line["failed_draws_usd"], line["failed_draw_allowance_usd"]), (90002, "0.644952", "1.0000"))
        # Today's single call was never paused: no rest, no fallback forecaster, one call a question.
        self.assertEqual((self.calls_by_purpose()["forecaster"], self.calls_by_purpose()["forecaster_fallback"]), (4, 0))
        self.assertEqual((bot.meter.rested, self.lines("call_rested")), ({}, []))
        # The day's cap counted everything, once.
        self.assertEqual(bot.meter.spent_today, self.total(self.spend()))

        # A later run of the same day reads the stop: no draw, today's single call, posted as today.
        self.fakes.draw_answers = {}
        later = self.parity_bot(cap="4.00", publish=True)
        [report], [line] = self.run_questions(later, [binary(5)])
        self.assertEqual((len(self.fakes.of("draw")), report.prediction), (2, 0.64))
        self.assertIn("parity is stopped for the day", line)
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90005, "probability_yes": 0.64, "source": "api"}])
        self.assertEqual(len(self.lines(spend.PARITY_STOPPED_EVENT)), 1)

        # The next UTC day parity is back.
        self.now = lambda: NOW + timedelta(days=1, seconds=self.loop.time())
        tomorrow = self.parity_bot(cap="4.00")
        self.forecast(tomorrow, [binary(6)])
        self.assertEqual(len(self.fakes.of("draw")), 2 + 5)
        self.assertFalse(tomorrow.meter.parity_stopped())

    def test_ruling_8_a_question_under_way_keeps_the_draws_it_has_when_parity_stops(self):
        # Failed draws booked US$0.50 earlier today; the quarter of the US$4.00 cap is US$1.00. Draw 1 is
        # read, draw 2 fails at its worst case (US$0.8851 booked by failed draws), and draw 3 could not
        # start even alone: parity stops, the one draw read stands, and the single forecast is still made.
        write_history([{"event": spend.DRAW_FAILED_EVENT, "utc_day": TODAY, "run_mode": "tournament",
                        "failed_draw_usd": "0.50", "cap_basis_usd": "0", "synthetic_history": True}])
        self.fakes.costs = {"research": "0.08", "summary": "0.0003", "draw": "0.05", "parser": "0.0002", "forecast": "0.04"}
        self.fakes.draw_answers = {1: yes(10), 2: RuntimeError("SYNTHETIC outage"), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.single_answer = yes(64)
        self.fakes.seconds = {"draw": 40.0}
        bot = self.parity_bot(cap="4.00", max_usd="5.00")
        [report], lines = self.run_questions(bot, [binary(1)])
        note = self.notes()[90001]
        self.assertEqual((len(self.fakes.of("draw")), self.fakes.most_draws_at_once), (2, 1))
        self.assertEqual((note["draws_read"], note["stopped_by"], note["posted"]["source"]), (1, parity.LIMIT_FAILED_DRAWS, "draws"))
        self.assertEqual([(d["n"], d["outcome"], d.get("error")) for d in note["draws"][2:]],
                         [(n, "not started", parity.LIMIT_FAILED_DRAWS) for n in (3, 4, 5)])
        self.assertEqual((report.prediction, note["old"]["made"]), (0.1, True))
        # The draw that was read counts nothing; the single forecast, kept unposted, is no draw.
        self.assertEqual(bot.meter.failed_draws_today, Decimal("0.50") + Decimal("0.322476"))
        self.assertEqual(
            lines,
            [
                "Parity: question 90001 (post 9001): 1 of 5 draws read: 1 failed (1 RuntimeError); "
                "the failed-draw quarter stopped the draws; posted: the draws' aggregate"
            ],
        )
        self.assertTrue(bot.meter.parity_stopped())

    def test_ruling_8_a_draw_waits_for_another_questions_draw_when_only_running_draws_are_in_the_way(self):
        # A cap of US$3.00: failed draws may book US$0.75, which holds one draw at its worst case (US$0.3851
        # (c)) and not two. Two questions run side by side and no draw fails: each still gets its five
        # draws, one draw at a time between them, and nothing is said about fewer draws.
        self.fakes.seconds = {"draw": 40.0}
        self.fakes.draw_answers = {n: yes(10 * (1 + n % 5)) for n in range(1, 11)}
        bot = self.parity_bot(cap="3.00", at_once=2)
        self.assertEqual(bot.meter.failed_draw_allowance, Decimal("0.75"))
        with self.assertLogs("run_log", level="INFO") as logs:
            reports = self.forecast(bot, [binary(1), binary(2)])
        self.assertEqual([isinstance(report, BaseException) for report in reports], [False, False])
        notes = self.notes()
        self.assertEqual([notes[n]["draws_read"] for n in (90001, 90002)], [5, 5])
        self.assertEqual([notes[n]["stopped_by"] for n in (90001, 90002)], [None, None])
        self.assertEqual((len(self.fakes.of("draw")), self.fakes.most_draws_at_once), (10, 1))
        self.assertEqual([r.getMessage() for r in logs.records if r.getMessage().startswith("Parity: question")], [])
        self.assertEqual((bot.meter.failed_draws_today, bot.meter.draws_running, bot.meter.parity_stopped()), (Decimal("0"), Decimal("0"), False))
        # Ten draws of 40 seconds, never two at once: the two questions' draws took turns.
        self.assertGreaterEqual(self.loop.time(), 400.0)

    def test_ruling_8_a_wait_that_no_draw_ends_gives_up_and_the_question_goes_on(self):
        class NoRoom:
            """A meter with running draws in the way that never end."""

            def open_draw(self, worst):
                return None

            def parity_stopped(self, worst=None):
                return False

        gate, _ = Ruling6RoomForTheSingleForecastTests.gate(self, "0")
        made = []

        async def draw(number):
            made.append(number)
            return number

        async def go():
            loop = asyncio.get_running_loop()
            run = await parity.run_draws(
                plan=gate.plan, gate=gate, make_draw=draw, refusal_of=lambda error: None, timer=loop.time,
                room=parity.DrawRoom(NoRoom()),
            )
            return run, loop.time()

        run, seconds = run_virtual(go(), self.loop)
        self.assertEqual((made, run.limited, len(run.draws)), ([], parity.LIMIT_FAILED_DRAWS, 5))
        self.assertEqual(seconds, parity.DRAW_WAIT_SECONDS)

    def test_ruling_8_a_cancelled_question_leaves_no_draw_counted_as_running(self):
        meter = self.meter("4.00")
        gate, _ = Ruling6RoomForTheSingleForecastTests.gate(self, "0", max_usd=Decimal("5.00"))
        room = parity.DrawRoom(meter)
        seen = []

        async def draw(number):
            seen.append(number)
            await asyncio.sleep(100)
            return number

        async def go():
            loop = asyncio.get_running_loop()
            task = asyncio.ensure_future(parity.run_draws(
                plan=gate.plan, gate=gate, make_draw=draw, refusal_of=lambda error: None, timer=loop.time, room=room,
            ))
            await asyncio.sleep(1)
            running = meter.draws_running
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            return running

        running = run_virtual(go(), self.loop)
        # Two draws fit the quarter of US$1.00 at once and were running; none is counted after.
        self.assertEqual((seen, running), ([1, 2], 2 * gate.plan.draw_worst_usd))
        self.assertEqual((meter.draws_running, meter.failed_draws_today), (Decimal("0"), Decimal("0")))


CLASH = (
    "GLASS_EARTH_PARITY is on, but GLASS_EARTH_ENSEMBLE_SIZE is 3, not 1: parity is off in this run, "
    "and every question takes today's path"
)
CLASH_LINE = f"::warning title=A setting could not be used::Run: a setting could not be used: {CLASH}"
RAISED_EARLIER = "Alerts: none new. Raised earlier today and not recorded again: 1 setting_ignored."


class Ruling9OnceADayWarningTests(ParityTestCase):
    """(rule) Ruling 9, on the alert of ruling 17 (parity on beside an ensemble above one): "Once a day, as a warning." """

    ALERTS = "forecasts/alerts.jsonl"

    def book(self, moment):
        from alerts import AlertBook

        said = []
        book = AlertBook(run_mode="tournament", github_actions=True, enabled=True, out=said.append, clock=lambda: moment)
        return book, said

    @staticmethod
    def clash():
        return parity.fit_to_ensemble(parity.ParitySettings(on=True), 3, "GLASS_EARTH_ENSEMBLE_SIZE")[1]

    def test_ruling_9_the_alert_is_a_warning_of_a_once_a_day_kind(self):
        import alerts

        self.assertEqual(self.clash(), CLASH)
        self.assertEqual(alerts.KINDS["setting_ignored"][0], "warning")
        self.assertIn("setting_ignored", alerts.ONCE_A_DAY)

    def test_ruling_9_one_warning_and_one_line_a_day_and_no_run_fails_on_it(self):
        from datetime import datetime, timezone

        first, said = self.book(datetime(2026, 12, 21, 0, 5, tzinfo=timezone.utc))
        self.assertTrue(first.add("setting_ignored", detail=self.clash()).new_today)
        # Met again in the same run: not said, not written.
        self.assertFalse(first.add("setting_ignored", detail=self.clash()).new_today)
        self.assertEqual(said, [CLASH_LINE])
        self.assertEqual([(line["kind"], line["level"], line["utc_day"]) for line in self.read_jsonl(self.ALERTS)],
                         [("setting_ignored", "warning", "2026-12-21")])
        # A warning never ends a run with a failing exit code, so no email either.
        self.assertIsNone(first.finish())

        # The 72nd run of the day: nothing said, nothing written, and its last line says why.
        late, said = self.book(datetime(2026, 12, 21, 23, 59, 59, tzinfo=timezone.utc))
        self.assertFalse(late.add("setting_ignored", detail=self.clash()).new_today)
        self.assertEqual((said, late.alerts), ([], []))
        self.assertEqual(len(self.read_jsonl(self.ALERTS)), 1)
        self.assertEqual(late.summary_line(), RAISED_EARLIER)
        self.assertIsNone(late.finish())

        # The next UTC day it is said again, once.
        next_day, said = self.book(datetime(2026, 12, 22, 0, 0, 1, tzinfo=timezone.utc))
        self.assertTrue(next_day.add("setting_ignored", detail=self.clash()).new_today)
        self.assertEqual(said, [CLASH_LINE])
        self.assertEqual([line["utc_day"] for line in self.read_jsonl(self.ALERTS)], ["2026-12-21", "2026-12-22"])
        self.assertIsNone(next_day.finish())

    def test_ruling_9_another_ensemble_size_is_other_news_and_is_said(self):
        from datetime import datetime, timezone

        moment = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
        first, _ = self.book(moment)
        first.add("setting_ignored", detail=self.clash())
        later, said = self.book(moment)
        other = parity.fit_to_ensemble(parity.ParitySettings(on=True), 5, "GLASS_EARTH_ENSEMBLE_SIZE")[1]
        self.assertTrue(later.add("setting_ignored", detail=other).new_today)
        self.assertEqual(len(said), 1)
        self.assertEqual(len(self.read_jsonl(self.ALERTS)), 2)

    def test_ruling_9_runs_of_one_day_record_the_alert_once_and_each_still_says_why_and_forecasts(self):
        import contextlib
        import io
        from collections import Counter
        from datetime import datetime, timezone

        import main

        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(1)]}
        self.set_env(
            GLASS_EARTH_PARITY="true",
            GLASS_EARTH_ENSEMBLE_SIZE="3",
            OPENROUTER_API_KEY="sk-or-synthetic-key",
            GLASS_EARTH_SIDE_ALLOWANCE_USD="4.00",
        )
        self.fakes.single_answer = yes(64)
        consoles = []
        moments = (
            datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 21, 9, 20, tzinfo=timezone.utc),
            datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc),
        )
        for moment in moments:
            with mock.patch.object(main, "_utc_now", return_value=moment), contextlib.redirect_stdout(io.StringIO()) as console:
                [report] = main.run(["--mode", "test_questions", "--dry-run", "--daily-cap-usd", "9.00"])
            self.assertEqual(report.prediction, 0.64)
            consoles.append(console.getvalue())
        # Every run says on its console that parity is off, and why.
        for console in consoles:
            self.assertIn(f"Parity: {CLASH}.", console)
        # The alert is on file once for each day: the second run of 21 Dec wrote nothing for it.
        alerts = self.read_jsonl("forecasts/dry_run/alerts.jsonl")
        self.assertEqual(
            [(line["kind"], line["level"], line["detail"], line["utc_day"]) for line in alerts],
            [("setting_ignored", "warning", CLASH, "2026-12-21"), ("setting_ignored", "warning", CLASH, "2026-12-22")],
        )
        self.assertIn("Alerts: 1 (1 setting_ignored).", consoles[0])
        self.assertIn(RAISED_EARLIER, consoles[1])
        self.assertIn("Alerts: 1 (1 setting_ignored).", consoles[2])
        # Each run took today's path: three forecasts of the ensemble, no draw.
        made = Counter(line["purpose"] for line in self.read_jsonl("forecasts/dry_run/spend.jsonl") if line["event"] == "model_call")
        self.assertEqual((made["forecaster"], made[parity.FORECASTER_PURPOSE], made[parity.OLD_FORECAST_PURPOSE]), (9, 0, 0))


# ---------------------------------------------------------------- ruling 10

# What the draws and the single forecast answer in these tests, in percent: no two alike, and none like a
# cost, a count, an ID or a time the fakes use.
DRAW_PERCENTS = (13.57, 24.68, 35.79, 46.81, 57.93)
SINGLE_PERCENT = 86.42
MONEY = re.compile(r"US\$-?\d+(?:\.\d+)?")
MODEL_NAMES = ("anthropic/claude-opus-5.5", "openai/gpt-6.1-terra", "anthropic/claude-fable-5.1")
THIRD_PARTY = ("forecasting_tools", "litellm", "LiteLLM", "asyncio", "httpx", "httpcore", "openai", "urllib3")
DRIVER = Path(__file__).resolve().parent / "live_run_driver.py"


def marks_of(*percents: float) -> list[str]:
    """
    How a value would show in a line, however it were written: as a percent (13.57, 13.57%) or as a
    probability (0.1357, .1357, 0.13570000000000002). Four digits each, so nothing else has them by chance.
    """
    marks = []
    for percent in percents:
        digits = f"{round(percent * 100):04d}"
        marks += [f"{digits[:2]}.{digits[2:]}", digits]
    return marks


# The ledger's line shows the first 12 hex digits of each seal, a salted hash, so it can hold any
# four digits by chance (about 1 suite run in 107 hit a value mark there (c), PAR4 checker, 21 Dec
# 2026). It holds no forecast value, so the scans below leave it out.
SEAL_SHOWN = re.compile(r"\(seal [0-9a-f]{12}\)")


def without_seals(text: str) -> str:
    """The text with each seal shown in it replaced by "(seal)"."""
    return SEAL_SHOWN.sub("(seal)", text)


def numbers_shown(line: str) -> list[str]:
    """
    What could be a probability or a percentage in a line: a number with a decimal point, or a percent sign.
    Money (US$ and its amount) and the models' own names are left out first; whole numbers are counts and IDs.
    """
    for name in MODEL_NAMES:
        line = line.replace(name, "")
    return re.findall(r"\d+\.\d+|\d*\s*%|percent", MONEY.sub("", line), flags=re.IGNORECASE)


class Ruling10NoValueShownTests(ParityTestCase):
    """
    (rule) Ruling 10, on the per-question parity lines in a live run's public console (IDs, money, counts):
    "Keep them in the console, as long as they never show a probability or a draw's value."

    The draws and the single forecast answer with values of their own. None of them, in any spelling, may be
    in a line the run shows or logs on the parity path, and parity's own lines hold no probability and no
    percentage at all. The lines read here are every line the bot's own code logs, at any level, and every
    line any other code logs at INFO or above: a run logs from INFO (main.py, run_log.py), so the DEBUG lines
    of forecasting-tools and litellm, which hold each model call's text, are never written by one.
    """

    def setUp(self) -> None:
        super().setUp()
        self.fakes.costs = {"research": "0.02", "summary": "0.0003", "draw": "0.01", "parser": "0.0002", "forecast": "0.04"}
        self.fakes.draw_answers = {n: yes(percent) for n, percent in enumerate(DRAW_PERCENTS, start=1)}
        self.fakes.single_answer = yes(SINGLE_PERCENT)

    def run_and_read(self, bot, questions, every_level: bool = False):
        """
        The reports, and the lines of the run: (logger's name, text) for each line logged, and what it printed.
        With every_level, the DEBUG lines of other code too.
        """
        records: list[logging.LogRecord] = []

        class Keep(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler, root = Keep(level=logging.DEBUG), logging.getLogger()
        level = root.level
        root.setLevel(logging.DEBUG)
        root.addHandler(handler)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                reports = self.forecast(bot, questions)
        finally:
            root.removeHandler(handler)
            root.setLevel(level)
        lines = [
            (record.name, record.getMessage())
            for record in records
            if every_level or record.levelno >= logging.INFO or not record.name.startswith(THIRD_PARTY)
        ]
        lines += [("printed", line) for line in printed.getvalue().splitlines() if line.strip()]
        return reports, lines

    def assert_no_value(self, lines, marks):
        for name, line in lines:
            line = without_seals(line)
            for mark in marks:
                self.assertNotIn(mark, line, f"{name}: {line[:200]}")

    def parity_lines(self, lines):
        """Parity's own lines: each starts with the word."""
        own = [line for _, line in lines if line.startswith("Parity")]
        for line in own:
            self.assertEqual(numbers_shown(line), [], line)
            self.assertNotIn("SYNTHETIC", line)
        return own

    def test_ruling_10_the_checks_would_see_a_value(self):
        self.assertEqual(marks_of(13.57, 5.5), ["13.57", "1357", "05.50", "0550"])
        for shown in ("posted 0.1357", "posted 13.57%", "median .1357", "0.13570000000000002", "1357 basis points"):
            self.assertTrue(any(mark in shown for mark in marks_of(13.57)), shown)
        for line in ("the median is 0.36", "36% yes", "36 %", "about 36 percent", "posted: 0.5", "1.0"):
            self.assertNotEqual(numbers_shown(f"Parity: question 90001 (post 9001): {line}"), [], line)
        ok = (
            "Parity: question 90001 (post 9001): 2 of 5 draws read: 1 failed (1 RuntimeError); the question cap "
            "stopped the draws, with US$0.2603 of it kept for today's single forecast; posted: the draws' aggregate"
        )
        self.assertEqual(numbers_shown(ok), [])
        self.assertEqual(numbers_shown(parity.ParitySettings(on=True).describe()), [])
        # The seal shown in the ledger's line is left out of the scans, and nothing else is.
        seal = "Ledger: sealed question 90001 (seal 2468a1b2c3d4); posted 2468"
        self.assertEqual(without_seals(seal), "Ledger: sealed question 90001 (seal); posted 2468")
        self.assertEqual(without_seals("(seal 2468) (seal 2468A1B2C3D4)"), "(seal 2468) (seal 2468A1B2C3D4)")

    def test_ruling_10_no_line_of_a_question_with_five_draws_shows_a_value(self):
        bot = self.parity_bot(publish=True)
        [report], lines = self.run_and_read(bot, [binary(1)])
        # The draws were read and aggregated, and the single forecast was made, unposted.
        self.assertEqual(report.prediction, 0.3579)
        note = self.notes(publish=True)[90001]
        self.assertEqual((note["draws_read"], note["old"]["made"], note["old"]["forecast"]), (5, True, {"probability_yes": 0.8642}))
        self.assert_no_value(lines, marks_of(*DRAW_PERCENTS, SINGLE_PERCENT))
        own = self.parity_lines(lines)
        self.assertEqual(len(own), 1, own)
        self.assertTrue(own[0].startswith("Parity for question 90001 (post 9001): five_and_old"), own)
        # Each of the six forecasts left its two lines in the log, without its text or its value.
        logged = [line for name, line in lines if name == "main"]
        url = "https://www.metaculus.com/questions/9001/"
        self.assertEqual(logged.count(f"Reasoning for URL {url}: not logged (a parity call)."), 6)
        self.assertEqual(logged.count(f"Forecasted URL {url}: read, and its value is not logged (a parity call)."), 6)
        self.assertEqual([line for line in logged if "with prediction" in line or "Probability" in line], [])

    def test_ruling_10_no_line_of_a_multiple_choice_question_shows_a_share(self):
        draws = [(13.57, 24.68, 61.75), (17.29, 28.31, 54.40), (12.34, 23.45, 64.21), (14.26, 25.37, 60.37), (16.48, 27.59, 55.93)]
        single = (41.53, 37.86, 20.61)
        self.fakes.draw_answers = {n: shares(*row) for n, row in enumerate(draws, start=1)}
        self.fakes.single_answer = shares(*single)
        bot = self.parity_bot()
        [report], lines = self.run_and_read(bot, [choice(1)])
        note = self.notes()[95001]
        self.assertEqual((note["draws_read"], note["old"]["made"], note["posted"]["source"]), (5, True, "draws"))
        posted = [option.probability * 100 for option in report.prediction.predicted_options]
        every = [percent for row in (*draws, single) for percent in row] + posted
        self.assert_no_value(lines, marks_of(*every))
        self.parity_lines(lines)
        self.assertEqual([line for name, line in lines if name == "main" and "with prediction" in line], [])

    def test_ruling_10_the_lines_for_fewer_draws_hold_ids_money_and_counts_only(self):
        from forecasting_tools import NumericQuestion

        seen: list[str] = []

        def collect(bot, questions, marks=marks_of(*DRAW_PERCENTS, SINGLE_PERCENT)):
            reports, lines = self.run_and_read(bot, questions)
            self.assert_no_value([pair for pair in lines if pair[1].startswith("Parity")], marks)
            own = self.parity_lines(lines)
            seen.extend(own)
            return reports, lines

        with self.subTest("a plan of three draws"):
            import main

            question = binary(1)
            worst = self.parity_bot(max_usd="5.00")._worst_case_question_cost(question, main.DEFAULT_FORECASTER)
            collect(self.parity_bot(max_usd="5.00", cap=str(worst + Decimal("1.50"))), [question])
        with self.subTest("no room for draws"):
            write_history(history_lines("2026-12-20", 20, "0.20"))
            collect(self.parity_bot(cap="3.00"), [binary(2)])
            Path("forecasts/spend.jsonl").unlink()
        with self.subTest("failed, cut-off and unreadable draws, and the retry round"):
            self.fakes.counts.clear()
            self.fakes.draw_answers = {1: yes(13.57), 2: RuntimeError("SYNTHETIC 46.81%"), 3: UNREADABLE, 4: yes(24.68),
                                       5: TimeoutError("SYNTHETIC"), 6: yes(35.79), 7: yes(57.93)}
            self.fakes.draw_endings = {4: {"finish_reason": "length"}}
            collect(self.parity_bot(max_usd="5.00"), [binary(3)])
            self.fakes.draw_endings = {}
        with self.subTest("the question's cap, with room kept for the single forecast"):
            self.fakes.counts.clear()
            self.fakes.draw_answers = {1: yes(13.57), 2: RuntimeError("SYNTHETIC"), 3: yes(35.79), 4: yes(46.81), 5: yes(57.93)}
            collect(self.parity_bot(max_usd="0.80"), [binary(4)])
        with self.subTest("the failed draws' quarter, and the day's stop"):
            # Failed draws booked US$0.50 earlier today, of the US$1.00 they may at a cap of US$4.00: draw 1
            # is read, draw 2 fails at its worst case, and no third draw fits. The next question gets none.
            Path("forecasts/spend.jsonl").unlink()
            write_history([{"event": spend.DRAW_FAILED_EVENT, "utc_day": TODAY, "run_mode": "tournament",
                            "failed_draw_usd": "0.50", "cap_basis_usd": "0", "synthetic_history": True}])
            self.fakes.counts.clear()
            self.fakes.draw_answers = {1: yes(13.57), 2: RuntimeError("SYNTHETIC"), 3: yes(35.79), 4: yes(46.81), 5: yes(57.93)}
            self.fakes.seconds = {"draw": 40.0}
            collect(self.parity_bot(cap="4.00", max_usd="5.00"), [binary(5), binary(6)])
            self.fakes.seconds = {}
            Path("forecasts/spend.jsonl").unlink()
        with self.subTest("a type that keeps today's path"):
            numeric = NumericQuestion(
                question_text="SYNTHETIC: How many?", id_of_post=9101, id_of_question=91001,
                page_url="https://www.metaculus.com/questions/9101/", upper_bound=10, lower_bound=0,
                open_upper_bound=False, open_lower_bound=False, background_info="SYNTHETIC background.",
            )
            numeric.already_forecasted = False
            collect(self.parity_bot(), [numeric], marks=[])
        with self.subTest("an error parity did not plan for"):
            self.fakes.counts.clear()
            self.fakes.draw_answers = {n: yes(percent) for n, percent in enumerate(DRAW_PERCENTS, start=1)}

            async def broken(**kwargs):
                raise RuntimeError("SYNTHETIC 13.57%")

            with mock.patch.object(parity, "run_draws", broken):
                collect(self.parity_bot(), [binary(7)])
        # Every kind of line was met: the plan's, and why a question got fewer than five draws.
        kinds = (
            "Parity for question 90001 (post 9001): three",
            "3 of 5 draws read: the plan gave 3: the reserve left room for this much",
            "0 of 5 draws read: the plan gave none: the reserve left no room for extra draws",
            "its one retry round was made",
            "1 CutOffAtLimit",
            "the question cap stopped the draws, with US$",
            "the failed-draw quarter stopped the draws",
            "parity is stopped for the day: failed draws have booked US$",
            "its type keeps today's path",
            "its draws are not used: an error parity did not plan for (RuntimeError)",
            "Parity draw 2 dropped: RuntimeError",
        )
        for kind in kinds:
            self.assertTrue(any(kind in line for line in seen), f"{kind}\n" + "\n".join(seen))

    def test_ruling_10_the_fall_back_single_call_is_logged_as_today_and_no_draw_is(self):
        # Two draws are read and the rest fail, also in the retry round: the question gets today's single
        # call, posted as today, and that call is logged as today. No draw's value is in any line.
        self.fakes.draw_answers = {1: yes(13.57), 2: yes(24.68), **{n: RuntimeError("SYNTHETIC") for n in range(3, 20)}}
        bot = self.parity_bot(max_usd="5.00")
        [report], lines = self.run_and_read(bot, [binary(1)])
        self.assertEqual((report.prediction, self.notes()[90001]["posted"]["source"]), (0.8642, "single call"))
        self.assert_no_value(lines, marks_of(13.57, 24.68))
        self.parity_lines(lines)
        url = "https://www.metaculus.com/questions/9001/"
        logged = [line for name, line in lines if name == "main"]
        self.assertEqual(logged.count(f"Forecasted URL {url} with prediction: 0.8642."), 1)
        self.assertEqual(logged.count(f"Reasoning for URL {url}: {yes(SINGLE_PERCENT)}"), 1)

    def test_ruling_10_with_parity_off_todays_two_lines_are_as_before(self):
        bot = self.parity_bot(on=False)
        [report], lines = self.run_and_read(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.8642)
        url = "https://www.metaculus.com/questions/9001/"
        logged = [line for name, line in lines if name == "main"]
        self.assertIn(f"Reasoning for URL {url}: {yes(SINGLE_PERCENT)}", logged)
        self.assertIn(f"Forecasted URL {url} with prediction: 0.8642.", logged)
        # A multiple choice question: its text, and its options as read.
        self.fakes.single_answer = shares(41.53, 37.86, 20.61)
        [report], more = self.run_and_read(bot, [choice(1)])
        url = "https://www.metaculus.com/questions/9501/"
        logged = [line for name, line in more if name == "main"]
        self.assertIn(f"Reasoning for URL {url}: {shares(41.53, 37.86, 20.61)}", logged)
        self.assertEqual(len([line for line in logged if line.startswith(f"Forecasted URL {url} with prediction: predicted_options=[")]), 1, logged)
        for pair in (*lines, *more):
            self.assertNotIn("parity call", pair[1])
            self.assertFalse(pair[1].startswith("Parity"), pair)

    # Finding 4 of the check of 21 Dec: forecasting-tools logs a reply it could not parse whole, its value
    # included, and each retry's error, which holds the reply too.
    PARSING_LOGGER = "forecasting_tools.ai_models.model_interfaces.outputs_text"
    NOT_PARSED = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\nProbability: about {}%"

    def test_ruling_10_a_draw_whose_parsing_fails_shows_its_value_in_no_line(self):
        self.fakes.draw_answers = {n: yes(percent) for n, percent in enumerate(DRAW_PERCENTS, start=1)}
        self.fakes.draw_answers[2] = self.NOT_PARSED.format(DRAW_PERCENTS[1])
        bot = self.parity_bot(max_usd="5.00")
        [report], lines = self.run_and_read(bot, [binary(1)], every_level=True)
        draws = self.notes()[90001]["draws"]
        self.assertEqual([(draw["n"], draw["outcome"]) for draw in draws][:2], [(1, "ok"), (2, "failed")])
        self.assert_no_value(lines, marks_of(*DRAW_PERCENTS, SINGLE_PERCENT))
        # The library's lines are there, each a fixed sentence.
        library = [line for name, line in lines if name == self.PARSING_LOGGER]
        self.assertTrue(library)
        self.assertEqual(set(library), {main_module().PARITY_LIBRARY_LINE.format(name=self.PARSING_LOGGER)})

    def test_ruling_10_an_unposted_single_forecast_whose_parsing_fails_shows_its_value_in_no_line(self):
        self.fakes.single_answer = self.NOT_PARSED.format(SINGLE_PERCENT)
        bot = self.parity_bot(max_usd="5.00")
        [report], lines = self.run_and_read(bot, [binary(1)], every_level=True)
        note = self.notes()[90001]
        self.assertEqual((note["posted"]["source"], note["old"]["made"], note["old"]["why"]), ("draws", False, "failed (ValueError)"))
        self.assert_no_value(lines, marks_of(*DRAW_PERCENTS, SINGLE_PERCENT))
        self.assertTrue([line for name, line in lines if name == self.PARSING_LOGGER])

    def test_ruling_10_with_parity_off_a_library_line_is_as_before(self):
        # Today's posted path: the reply the parser could not read is logged whole, as before this build.
        self.fakes.single_answer = self.NOT_PARSED.format(SINGLE_PERCENT)
        bot = self.parity_bot(on=False)
        _, lines = self.run_and_read(bot, [binary(1)])
        library = [line for name, line in lines if name == self.PARSING_LOGGER]
        self.assertTrue(library)
        self.assertTrue(all("86.42" in line for line in library), library[:1])
        self.assertEqual([line for _, line in lines if "parity call" in line], [])

    def test_ruling_10_the_record_factory_changes_other_loggers_lines_on_the_parity_path_only(self):
        import main
        from metered_llm import booked_as

        def made(name, message, *args, **more):
            return logging.getLogRecordFactory()(name, logging.WARNING, "x.py", 1, message, args or None, None, **more)

        self.assertIsInstance(logging.getLogRecordFactory(), main._ParityLibraryLines)
        text = f"SYNTHETIC reply: {yes(13.57)}"
        try:
            raise ValueError(text)
        except ValueError:
            error = sys.exc_info()
        for name in ("forecasting_tools.util.misc", "LiteLLM", "root", "synthetic"):
            record = made(name, "Retrying: %s", text)
            self.assertEqual(record.getMessage(), "Retrying: " + text)
        token = booked_as.set(parity.FORECASTER_PURPOSE)
        try:
            for name in ("forecasting_tools.util.misc", "LiteLLM", "root", "synthetic", "mainline"):
                record = logging.getLogRecordFactory()(name, logging.WARNING, "x.py", 1, "Retrying: %s", (text,), error, None, "SYNTHETIC stack")
                self.assertEqual(record.getMessage(), main.PARITY_LIBRARY_LINE.format(name=name))
                self.assertEqual((record.args, record.exc_info, record.stack_info), (None, None, None))
                self.assertNotIn("1357", logging.Formatter().format(record))
            # The bot's own lines pass as made: main's two forecast lines have their filter.
            for name in ("main", "__main__", "parity", "spend", "metered_llm", "option_parsing"):
                self.assertEqual(made(name, "Parity draw %s dropped: %s", 2, "ValueError").getMessage(), "Parity draw 2 dropped: ValueError")
        finally:
            booked_as.reset(token)

    def test_ruling_10_the_filter_changes_two_lines_on_the_parity_path_and_nothing_off_it(self):
        import main
        from metered_llm import booked_as

        def passed(message, *args):
            record = logging.LogRecord("main", logging.INFO, "main.py", 1, message, args or None, None)
            self.assertTrue(main._ParityLogFilter().filter(record))
            return record.getMessage()

        url = "https://www.metaculus.com/questions/9001/"
        text = f"Reasoning for URL {url}: {yes(13.57)}"
        value = f"Forecasted URL {url} with prediction: 0.1357."
        # Off the parity path, as with parity off: every line is as it was written.
        self.assertFalse(main._on_parity_path())
        self.assertEqual((passed(text), passed(value)), (text, value))
        for purpose in (parity.FORECASTER_PURPOSE, parity.OLD_FORECAST_PURPOSE):
            token = booked_as.set(purpose)
            try:
                self.assertTrue(main._on_parity_path())
                self.assertEqual(passed(text), f"Reasoning for URL {url}: not logged (a parity call).")
                self.assertEqual(passed(value), f"Forecasted URL {url}: read, and its value is not logged (a parity call).")
                # A line put together from arguments is read the same way, and a multiple choice or numeric one too.
                self.assertEqual(passed("Reasoning for URL %s: %s", url, yes(13.57)), f"Reasoning for URL {url}: not logged (a parity call).")
                self.assertEqual(
                    passed(f"Forecasted URL {url} with prediction: predicted_options=[PredictedOption(option_name='A', probability=0.1357)]."),
                    f"Forecasted URL {url}: read, and its value is not logged (a parity call).",
                )
                # Any other line passes as written.
                other = "Parity draw 2 dropped: RuntimeError"
                self.assertEqual(passed(other), other)
            finally:
                booked_as.reset(token)
        # Today's own purposes are not the parity path.
        token = booked_as.set("forecaster")
        try:
            self.assertEqual(passed(value), value)
        finally:
            booked_as.reset(token)

    def test_ruling_10_a_runs_own_parity_lines_hold_settings_only(self):
        import main

        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(1)]}
        self.set_env(GLASS_EARTH_PARITY="true", OPENROUTER_API_KEY="sk-or-synthetic-key", GLASS_EARTH_SIDE_ALLOWANCE_USD="4.00")
        with mock.patch.object(main, "_utc_now", return_value=NOW), contextlib.redirect_stdout(io.StringIO()) as console:
            [report] = main.run(["--mode", "test_questions", "--dry-run", "--daily-cap-usd", "9.00"])
        self.assertEqual(report.prediction, 0.3579)
        shown = console.getvalue().splitlines()
        own = [line for line in shown if line.startswith("Parity")]
        self.assertEqual(own, [parity.ParitySettings(on=True).describe()])
        self.assertEqual(numbers_shown(own[0]), [])
        marks = marks_of(*DRAW_PERCENTS, SINGLE_PERCENT)
        self.assertEqual([line for line in shown for mark in marks if mark in line], [])


class Ruling10LiveConsoleTests(unittest.TestCase):
    """
    The public console of a live run on GitHub Actions with parity on: the real main.main() in a process of
    its own (tests/live_run_driver.py, scenario parity), on fakes. What that process writes to stdout and
    stderr is what the run's log on GitHub shows. (rule) Ruling 10: "Keep them in the console, as long as
    they never show a probability or a draw's value."
    """

    @classmethod
    def setUpClass(cls):
        import live_run_driver

        cls.driver = live_run_driver
        cls._tmp = tempfile.TemporaryDirectory()
        folder = Path(cls._tmp.name)
        with open(folder / "stdout.txt", "wb") as out, open(folder / "stderr.txt", "wb") as err:
            process = subprocess.Popen(
                [sys.executable, str(DRIVER), "parity", str(folder)],
                stdout=out, stderr=err, env=dict(os.environ, PYTHONUTF8="1"),
            )
            try:
                cls.exit_code = process.wait(timeout=600)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        cls.console = [
            line
            for name in ("stdout.txt", "stderr.txt")
            for line in (folder / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.log_file = folder / "runner_temp" / "glass-earth-run-4242.log"
        cls.log_text = cls.log_file.read_text(encoding="utf-8") if cls.log_file.exists() else None

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ruling_10_the_run_posted_every_question_with_parity_on(self):
        self.assertEqual(self.exit_code, 0, self.console)
        posted = [line for line in self.console if re.match(r"^Question 7000[123] \(.*\): posted, ", line)]
        self.assertEqual(len(posted), 3, self.console)

    def test_ruling_10_the_parity_lines_stay_in_the_console(self):
        own = [line for line in self.console if line.startswith("Parity")]
        # The driver sets the high-value cap to 0.80 (tests/live_run_driver.py).
        self.assertEqual(own[0], parity.ParitySettings(on=True, high_value_max_usd=Decimal("0.80")).describe())
        fewer = [line for line in own if line.startswith("Parity: question ")]
        # One question lost draws to a failed call and its own cap, one to a draw cut off at its limit.
        self.assertEqual(len(fewer), 2, own)
        self.assertEqual(len(own), 3, own)
        self.assertRegex(
            fewer[0],
            r"^Parity: question 7000\d \(post 700\d\): 2 of 5 draws read: 1 failed \(1 RuntimeError\); the question cap "
            r"stopped the draws, with US\$0\.\d+ of it kept for today's single forecast; posted: the draws' aggregate$",
        )
        self.assertRegex(
            fewer[1],
            r"^Parity: question 7000\d \(post 700\d\): 4 of 5 draws read: 1 failed \(1 CutOffAtLimit\); "
            r"posted: the draws' aggregate$",
        )

    def test_ruling_10_no_console_line_shows_a_draws_value_or_a_forecast(self):
        marks = marks_of(*self.driver.PARITY_DRAW_PERCENTS, self.driver.PARITY_SINGLE_PERCENT)
        for line in self.console:
            for mark in marks:
                self.assertNotIn(mark, line)
            for content in ("SYNTHETIC", "Probability", "probability_yes", "Reference class", self.driver.MARKER):
                self.assertNotIn(content, line)
        for line in self.console:
            if line.startswith("Parity"):
                self.assertEqual(numbers_shown(line), [], line)

    def test_ruling_10_in_the_runners_log_file_only_the_posted_report_lists_its_forecasts(self):
        # The file that stays on the runner and is never uploaded or committed. What the parity path writes
        # to it, for each draw and for the unposted single forecast, holds no text and no value. One thing in
        # it is today's and unchanged: the template's report of each posted forecast (the comment's own text),
        # which lists the forecasts the posted one was made from, here the draws. The unposted single
        # forecast is in no report, so its value is nowhere in the file.
        self.assertIsNotNone(self.log_text)
        start = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} - (\S+) - [A-Z]+ - ")
        records: list[tuple[str, str]] = []
        for line in self.log_text.splitlines():
            found = start.match(line)
            if found:
                records.append((found.group(1), line))
            elif records:
                records[-1] = (records[-1][0], records[-1][1] + "\n" + line)
        self.assertTrue(any(name == "main" and "not logged (a parity call)" in text for name, text in records))
        marks = marks_of(*self.driver.PARITY_DRAW_PERCENTS, self.driver.PARITY_SINGLE_PERCENT)
        report_logger = "forecasting_tools.forecast_bots.forecast_bot"
        for name, text in records:
            if name != report_logger:
                text = without_seals(text)
                for mark in marks:
                    self.assertNotIn(mark, text, f"{name}: {text[:200]}")
        reports = [text for name, text in records if name == report_logger and "parity draw" in text]
        self.assertTrue(reports)
        for mark in marks_of(self.driver.PARITY_SINGLE_PERCENT):
            self.assertNotIn(mark, without_seals(self.log_text))
