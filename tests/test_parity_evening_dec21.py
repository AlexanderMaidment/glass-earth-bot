"""
Alex's answers of the evening of 21 Dec 2026 on parity (parity.py,
GLASS_EARTH_PARITY), by their numbers in the lead's list of 10
(research/bot/MONDAY_RULINGS_2026-12-21.md in the desk, under "Monday 21 Dec,
evening"). The tests of each answer carry its number in their names. Answers
3 and 5 keep what is built: the tests named for them pin each case exactly.
Everything runs on fakes: no network, no real clock, no money. All questions,
answers and costs are SYNTHETIC.
"""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import spend
from metered_llm import CutOffAtLimit, NoAnswerText, dropped_reply, whole_answers_from
from parity_fakes import NOW, UNREADABLE, ParityTestCase, binary, choice, shares, yes
from virtual_time import run_virtual

OPUS = "openrouter/anthropic/claude-opus-5.5"
COSTS = {"research": "0.08", "summary": "0.0003", "parser": "0.0002", "forecast": "0.04"}
# A value no draw gives, so a dropped single forecast that was read anyway would show.
CUT = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\nProbability: 64.64%"


def parity_lines(logs) -> list[str]:
    return [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]


class Answer4CutOffSingleForecastTests(ParityTestCase):
    """(rule) "Yes: drop a cut-off reply for the unposted single forecast too. That question then has no pair." """

    NO_PAIR = "Parity: question 90001 (post 9001): the unposted single forecast was dropped ({}): this question has no pair"

    def run_question(self, ending, *, draw="0.01", answers=None, single=CUT, publish=False, **bot):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50), **(answers or {})}
        self.fakes.single_answer = single
        self.fakes.single_ending = ending
        self.fakes.costs = {**COSTS, "draw": draw}
        made = self.parity_bot(publish=publish, **bot)
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [binary(1)])
        order = [request["kind"] for request in self.fakes.requests if request["kind"] in ("draw", "forecast")]
        return made, report, self.notes(publish)[90001], parity_lines(logs), order

    def assert_nothing_of_it_read(self, note):
        text = json.dumps(note)
        for value in ("64.64", "0.6464"):
            self.assertNotIn(value, text)
        for request in self.fakes.of("parser"):
            self.assertNotIn("64.64", request["prompt"])

    def test_answer_4_a_cut_off_unposted_single_forecast_is_dropped_and_the_question_has_no_pair(self):
        _, report, note, lines, order = self.run_question({"finish_reason": "length"})
        # Five draws, then the single forecast once: no second try of the call, no other try after it.
        self.assertEqual(order, ["draw"] * 5 + ["forecast"])
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
        self.assert_nothing_of_it_read(note)
        # Never sent to the parsing: two parsing calls for each draw, none for it.
        self.assertEqual(len(self.fakes.of("parser")), 2 * 5)
        # Its money stays booked, under its own purpose, as the call it was.
        [call] = [line for line in self.spend() if line.get("purpose") == parity.OLD_FORECAST_PURPOSE]
        self.assertEqual((call["outcome"], call["cost_usd"]), ("ok", "0.04"))
        self.assertEqual(note["cost_usd"][parity.OLD_FORECAST_PURPOSE], "0.0400")
        # The posted forecast is untouched: the median of the five draws.
        self.assertEqual((report.prediction, note["posted"]["source"], note["draws_read"]), (0.3, "draws", 5))
        self.assertEqual(lines, [self.NO_PAIR.format("CutOffAtLimit")])

    def test_answer_4_output_tokens_at_the_limit_drop_it_whatever_its_finish_reason(self):
        _, _, note, lines, _ = self.run_question({"output_tokens": 10000})
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
        self.assertEqual(lines, [self.NO_PAIR.format("CutOffAtLimit")])

    def test_answer_4_one_token_under_the_limit_ended_by_the_model_is_read(self):
        _, _, note, lines, _ = self.run_question({"output_tokens": 9999})
        self.assertEqual((note["old"]["made"], note["old"]["forecast"]), (True, {"probability_yes": 0.6464}))
        self.assertEqual(lines, [])

    def test_answer_4_a_reply_with_no_answer_text_is_dropped_and_its_reasoning_never_read(self):
        # The draws' second case: forecasting-tools would answer from the reasoning text.
        _, report, note, lines, order = self.run_question({"reasoning": CUT}, single=None)
        self.assertEqual(order, ["draw"] * 5 + ["forecast"])
        self.assertEqual(note["old"], {"made": False, "why": "NoAnswerText", "tries": 1})
        self.assert_nothing_of_it_read(note)
        self.assertEqual(len(self.fakes.of("parser")), 2 * 5)
        self.assertEqual(report.prediction, 0.3)
        self.assertEqual(lines, [self.NO_PAIR.format("NoAnswerText")])

    def test_answer_4_made_before_draw_4_and_dropped_the_draws_go_on(self):
        # At US$0.05 a draw the single forecast is made before draw 4, in the room ruling 6 keeps for it
        # (tests/test_parity_rulings_dec21.py). Dropped, it books its call (0.04), is not tried again,
        # nothing more is held for it, and draws 4 and 5 run.
        _, report, note, lines, order = self.run_question({"finish_reason": "length"}, draw="0.05")
        self.assertEqual(order, ["draw", "draw", "draw", "forecast", "draw", "draw"])
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1, "before_draw": 4})
        self.assertEqual((note["draws_read"], note["stopped_by"], report.prediction), (5, None, 0.3))
        self.assertEqual(note["cost_usd"][parity.OLD_FORECAST_PURPOSE], "0.0400")
        self.assertEqual(lines, [self.NO_PAIR.format("CutOffAtLimit")])

    def test_answer_4_with_fewer_draws_the_run_says_both(self):
        # Draw 2 cannot be read (2 of 5 read, the room kept for the single forecast stops draw 4), and
        # the single forecast made in that room is cut off: two lines, each with types and counts only.
        _, report, note, lines, order = self.run_question({"finish_reason": "length"}, draw="0.05", answers={2: UNREADABLE})
        self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
        self.assertEqual((note["draws_read"], note["posted"]["source"], report.prediction), (2, "draws", 0.2))
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
        self.assertEqual(len(lines), 2)
        self.assertIn("2 of 5 draws read", lines[0])
        self.assertEqual(lines[1], self.NO_PAIR.format("CutOffAtLimit"))

    def test_answer_4_holds_for_a_multiple_choice_question_too(self):
        self.fakes.draw_answers = {n: shares(50, 30, 20) for n in range(1, 6)}
        self.fakes.single_answer = shares(1, 1, 98)
        self.fakes.single_ending = {"finish_reason": "length"}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        self.forecast(self.parity_bot(), [choice(1)])
        note = self.notes()[95001]
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
        self.assertEqual(note["posted"]["forecast"], {"probabilities": [0.5, 0.3, 0.2]})
        self.assertNotIn("0.98", json.dumps(note))

    def test_answer_4_the_sealed_record_holds_no_single_forecast_so_the_question_has_no_pair(self):
        # A live run: the ledger's sealed record is what the round 2 check reads (PARITY_CHECK_RULE.md in
        # the desk: questions both engines forecast). Its "old" holds no forecast, only why, by type.
        _, _, note, _, _ = self.run_question({"finish_reason": "length"}, publish=True)
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
        self.assertNotIn("forecast", note["old"])
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90001, "probability_yes": 0.3, "source": "api"}])
        [record] = self.sealed_records()
        self.assertEqual(record["parity"], note)
        # The posted forecast's record is as with a single forecast that was made: the draws, by the
        # parity model, none of them without a forecast.
        self.assertEqual((record["forecaster_model"], record["models_without_forecast"]), ("anthropic/claude-opus-5.5", []))
        [comment] = self.metaculus.comments()
        self.assertNotIn("64.64", comment["text"])

    def test_answer_4_the_fall_back_single_call_is_posted_and_read_as_it_always_was(self):
        # Every draw fails, so today's single call is the posted forecast: one that ended at its limit
        # with a final answer is read as before, posted, and is no unposted single forecast.
        answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 9)}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        _, report, note, lines, _ = self.run_question({"finish_reason": "length"}, answers=answers, max_usd="5.00")
        self.assertEqual((report.prediction, note["posted"]["source"]), (0.6464, "single call"))
        self.assertEqual(note["old"], {"made": False, "why": "the posted forecast is today's single call"})
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertNotIn("no pair", " ".join(lines))

    def test_answer_4_with_parity_off_todays_single_call_is_read_as_it_always_was(self):
        self.fakes.single_answer = CUT
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        [report] = self.forecast(self.parity_bot(on=False), [binary(1)])
        self.assertEqual(report.prediction, 0.6464)

    def test_answer_4_a_failed_call_of_it_keeps_todays_tries(self):
        # Not a reply dropped whole: an error with no reply is tried again as today (the model's second
        # try inside forecasting-tools), and the forecast is then made.
        self.fakes.single_answer = yes(64)
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        bot = self.parity_bot()
        calls = []
        inner = self.fakes.inner

        async def first_fails(messages, **kwargs):
            if "extra_body" not in kwargs and "You are a professional forecaster" in support.prompt_text(messages):
                calls.append(1)
                if len(calls) == 1:
                    raise RuntimeError("SYNTHETIC outage")
            return await inner(messages, **kwargs)

        self.fakes.inner = first_fails
        self.forecast(bot, [binary(1)])
        note = self.notes()[90001]
        self.assertEqual(len(calls), 2)
        self.assertEqual((note["old"]["made"], note["old"]["tries"], note["old"]["forecast"]), (True, 1, {"probability_yes": 0.64}))


class Answer4ReplyGuardTests(ParityTestCase):
    """metered_llm.whole_answers_from: one model, in the code running now, has its replies dropped whole."""

    def llm_and_call(self, *, ending=None, raise_first=None, named=True, other=False):
        bot = self.parity_bot(on=False)
        llm = bot.get_llm("forecaster_default", "llm")
        parser = bot.get_llm("parser", "llm")
        if ending:
            self.fakes.single_ending = ending
        if raise_first is not None:
            self.models.raise_next = [raise_first]

        async def go():
            token = whole_answers_from.set(llm if named else parser)
            try:
                target = parser if other else llm
                return await target.invoke("You are a professional forecaster. SYNTHETIC question.")
            finally:
                whole_answers_from.reset(token)

        return llm, go

    def test_answer_4_a_cut_off_reply_raises_once_booked_and_is_not_asked_again(self):
        llm, go = self.llm_and_call(ending={"finish_reason": "length"})
        self.assertEqual(llm.allowed_tries, 2)
        with self.assertRaises(CutOffAtLimit):
            run_virtual(go(), self.loop)
        self.assertEqual(len(self.fakes.of("forecast")), 1)
        [line] = [line for line in self.spend() if line.get("event") == "model_call"]
        self.assertEqual(line["outcome"], "ok")

    def test_answer_4_a_reply_with_no_answer_text_raises_and_is_not_asked_again(self):
        _, go = self.llm_and_call(ending={"reasoning": "SYNTHETIC reasoning. Probability: 64%"})
        with self.assertRaises(NoAnswerText):
            run_virtual(go(), self.loop)
        self.assertEqual(len(self.fakes.of("forecast")), 1)

    def test_answer_4_another_error_keeps_the_models_own_second_try(self):
        _, go = self.llm_and_call(raise_first=RuntimeError("SYNTHETIC outage"))
        self.assertIn("Probability", run_virtual(go(), self.loop))
        self.assertEqual(len(self.fakes.of("forecast")), 2)

    def test_answer_4_only_the_model_named_is_held_to_it(self):
        # Another model named: this one reads its cut-off reply as before.
        _, go = self.llm_and_call(ending={"finish_reason": "length"}, named=False)
        self.assertIn("Probability", run_virtual(go(), self.loop))
        # Unset: as before too.
        bot = self.parity_bot(on=False)
        self.assertFalse(bot.get_llm("forecaster_default", "llm").whole_answers_now())

    def test_answer_4_dropped_reply_finds_the_type_in_what_caused_an_error(self):
        try:
            try:
                raise NoAnswerText("SYNTHETIC")
            except NoAnswerText as inner:
                raise RuntimeError("SYNTHETIC wrapper") from inner
        except RuntimeError as outer:
            self.assertEqual(dropped_reply(outer), "NoAnswerText")
        self.assertEqual(dropped_reply(CutOffAtLimit("SYNTHETIC")), "CutOffAtLimit")
        self.assertIsNone(dropped_reply(RuntimeError("SYNTHETIC")))
        self.assertEqual(parity.DROPPED_OLD, {"CutOffAtLimit", "NoAnswerText"})
        self.assertIsNone(parity.why_no_pair({"made": False, "why": "question cap", "tries": 0}))
        self.assertIsNone(parity.why_no_pair({"made": True, "forecast": None}))
        self.assertIsNone(parity.why_no_pair(None))
