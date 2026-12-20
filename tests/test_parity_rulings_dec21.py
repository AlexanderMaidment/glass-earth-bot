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
import json
from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

from litellm import ModelResponse
from litellm.types.utils import Choices, Message, Usage

import parity
from parity_fakes import UNREADABLE, ParityTestCase, binary, choice, shares, yes
from virtual_time import run_virtual

OPUS = "openrouter/anthropic/claude-opus-5.5"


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
        calls = [line for line in self.spend() if line["purpose"] == parity.FORECASTER_PURPOSE and line["model"] == "anthropic/claude-opus-5.5"]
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

    def test_ruling_5_only_the_draws_model_drops_such_replies(self):
        bot = self.parity_bot()
        self.assertTrue(bot._parity_llm.whole_answers_only)
        others = [bot.get_llm(name, "llm") for name in ("forecaster_default", "forecaster_high_value", "researcher", "parser")]
        others += [bot._fallback_llm, bot._degraded_researcher]
        for llm in others:
            if llm is not None:
                self.assertFalse(llm.whole_answers_only, llm.model)

    def test_ruling_5_todays_single_call_is_read_as_before(self):
        # Today's path is not parity's: a single forecast that ended at its limit with a final answer is
        # read as it always was, posted with parity off and kept unposted with parity on.
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        self.fakes.single_answer = yes(64)
        [report] = self.forecast(self.parity_bot(on=False), [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        self.tearDown()
        self.setUp()
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        self.fakes.single_answer = yes(64)
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(self.notes()[90001]["old"]["forecast"], {"probability_yes": 0.64})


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
