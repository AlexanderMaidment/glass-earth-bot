"""
Alex's rulings of 21 Dec 2026 on parity (parity.py, GLASS_EARTH_PARITY), by
their numbers in his answers of that day
(research/bot/MONDAY_RULINGS_2026-12-21.md in the desk). The tests of each
ruling carry its number in their names. Everything runs on fakes: no
network, no real clock, no money. All questions, answers and costs are
SYNTHETIC.
"""

from __future__ import annotations

import json
from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

from litellm import ModelResponse
from litellm.types.utils import Choices, Message, Usage

import parity
from parity_fakes import ParityTestCase, binary, choice, shares, yes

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
