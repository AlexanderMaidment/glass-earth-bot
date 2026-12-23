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
from pathlib import Path
from unittest import mock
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

    def test_answer_4_the_fall_back_single_call_is_never_a_cut_off_reply_either(self):
        # Every draw fails, so today's single call is the forecast to post. Since 24 Dec 2026 a reply of
        # it that ended at its limit is a failed try, whatever it holds: here all three tries are cut off
        # (today's model twice, then the fallback forecaster), so nothing is posted.
        answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 9)}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        self.fakes.draw_answers, self.fakes.single_answer = answers, CUT
        self.fakes.single_ending = {"finish_reason": "length"}
        bot = self.parity_bot(max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertIsInstance(report, BaseException)
        self.assertEqual(self.notes(), {})
        purposes = self.calls_by_purpose()
        self.assertEqual((purposes["forecaster"], purposes["forecaster_fallback"]), (2, 1))
        self.assertEqual(bot.alerts.counts()["question_failed"], 1)

    def test_answer_4_with_parity_off_todays_single_call_is_never_a_cut_off_reply_either(self):
        self.fakes.single_answer = CUT
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        [report] = self.forecast(self.parity_bot(on=False), [binary(1)])
        self.assertIsInstance(report, BaseException)
        self.assertEqual(len(self.fakes.of("forecast")), 3)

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
        # The forecaster named: the parser reads its own cut-off reply as before.
        _, go = self.llm_and_call(ending={"finish_reason": "length"}, other=True)
        self.assertIn("Probability", run_virtual(go(), self.loop))
        # Unset: as before too. (The forecaster is held to it named or not since 24 Dec 2026, by whole_answers_only.)
        bot = self.parity_bot(on=False)
        self.assertFalse(bot.get_llm("parser", "llm").whole_answers_now())
        self.assertTrue(bot.get_llm("forecaster_default", "llm").whole_answers_now())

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


HIGH = "fall-futureeval-2026"  # a tournament the bot's own test calls high value (routing.is_high_value)
FABLE = "openrouter/anthropic/claude-fable-5.1"
# 20 Dec 2026 (m): US$0.1486 a draw on average, US$0.1482 of it the draw call and US$0.0004 its two parsing
# calls (research/bot/PARITY_MEASURE_2026-12-20.md in the desk).
MEAN_20_DEC = "0.1482"
# A draw at the gate's own worst case for the tests' binary question (US$0.3851404 (c), with its parsing).
WORST_DRAW = "0.3847404"


class Answer6HighValueCapTests(ParityTestCase):
    """
    (rule) "A higher cap for high-value questions only: 1.60 USD, so the pair is made and draws 4 and 5 can run.
    The daily cap and its reserve still apply."

    (c) For the tests' binary question a draw's worst case is US$0.3851404 and today's single forecast's
    US$0.2603404 with Opus, US$0.6195004 with Fable (the high-value model, GLASS_EARTH_HIGH_VALUE_MODEL).
    The research and its summary book US$0.0803 first.
    """

    def run_question(self, *, slug=HIGH, draw=MEAN_20_DEC, fable=False, answers=None, **bot):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50), **(answers or {})}
        self.fakes.single_answer = yes(64)
        self.fakes.costs = {**COSTS, "draw": draw}
        self.set_env(GLASS_EARTH_HIGH_VALUE_MODEL="true" if fable else "false")
        made = self.parity_bot(**bot)
        self.assertEqual(made.high_value_model, fable)
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [binary(1, slug=slug)])
        order = "".join("d" if r["kind"] == "draw" else "F" for r in self.fakes.requests if r["kind"] in ("draw", "forecast"))
        return made, report, self.notes()[90001], parity_lines(logs), order

    def outcome(self, note, order):
        return order, note["draws_read"], note["old"]["made"], note["stopped_by"], note["plan"]["question_cap_usd"]

    def fresh(self):
        self.tearDown()
        self.setUp()

    # ---------------------------------------------------------------- the setting

    def test_answer_6_the_high_value_cap_is_its_own_setting_unset_160(self):
        on = {parity.PARITY_ENV: "true"}
        self.assertEqual(parity.HIGH_VALUE_MAX_USD_ENV, "GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD")
        self.assertEqual(parity.DEFAULT_HIGH_VALUE_MAX_USD, Decimal("1.60"))
        settings = parity.settings_from_env(on)
        self.assertEqual((settings.max_usd, settings.high_value_max_usd), (Decimal("0.80"), Decimal("1.60")))
        self.assertEqual((settings.question_cap(False), settings.question_cap(True)), (Decimal("0.80"), Decimal("1.60")))
        for raw in ("", "  "):
            self.assertEqual(parity.settings_from_env({**on, parity.HIGH_VALUE_MAX_USD_ENV: raw}).high_value_max_usd, Decimal("1.60"))
        self.assertEqual(parity.settings_from_env({**on, parity.HIGH_VALUE_MAX_USD_ENV: "2.40"}).high_value_max_usd, Decimal("2.40"))
        for raw in ("0", "-1", "a lot", "nan"):
            with self.subTest(raw=raw), self.assertRaises(parity.ParitySettingError):
                parity.settings_from_env({**on, parity.HIGH_VALUE_MAX_USD_ENV: raw})
        # With the switch off it is not read.
        self.assertEqual(parity.settings_from_env({parity.HIGH_VALUE_MAX_USD_ENV: "nonsense"}), parity.ParitySettings())
        self.assertIn(
            "at most US$0.80 a question (GLASS_EARTH_PARITY_MAX_USD) and US$1.60 a high-value one "
            "(GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD)",
            settings.describe(),
        )

    def test_answer_6_each_cap_is_used_as_set_with_no_max_between_them(self):
        # The low-value cap set above the high-value one: each question gets its own, as set.
        on = {parity.PARITY_ENV: "true", parity.MAX_USD_ENV: "2.00"}
        settings = parity.settings_from_env(on)
        self.assertEqual((settings.question_cap(False), settings.question_cap(True)), (Decimal("2.00"), Decimal("1.60")))
        bot = self.parity_bot(max_usd="2.00")
        low, high = binary(1), binary(2, slug=HIGH)
        plans = [bot._parity_plan_for(q, bot._route_for(q), Decimal("0.30"), False, 0) for q in (low, high)]
        self.assertEqual([plan.max_usd for plan in plans], [Decimal("2.00"), Decimal("1.60")])
        # And the high-value one set lower than the low-value default.
        self.fresh()
        self.set_env(GLASS_EARTH_PARITY_MAX_USD="")
        bot = self.parity_bot(high_value_max_usd="0.50")
        plans = [bot._parity_plan_for(q, bot._route_for(q), Decimal("0.30"), False, 0) for q in (low, high)]
        self.assertEqual([plan.max_usd for plan in plans], [Decimal("0.80"), Decimal("0.50")])

    def test_answer_6_the_tournament_workflow_passes_it_beside_the_low_value_cap(self):
        workflow = (Path(parity.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml")
        text = workflow.read_text(encoding="utf-8")
        low = f"{parity.MAX_USD_ENV}: ${{{{ vars.{parity.MAX_USD_ENV} }}}}"
        high = f"{parity.HIGH_VALUE_MAX_USD_ENV}: ${{{{ vars.{parity.HIGH_VALUE_MAX_USD_ENV} }}}}"
        self.assertIn(f"{low}\n          {high}\n", text.replace("\r\n", "\n"))
        self.assertIn("GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD a high-value one (unset:", text.replace("\r\n", "\n").replace("\n          # ", " "))

    # ---------------------------------------------------------------- which questions

    def test_answer_6_high_value_is_the_bots_own_test_and_every_plan_carries_the_cap(self):
        from routing import is_high_value, prize_value_usd

        low, high = binary(1), binary(2, slug=HIGH)
        self.assertEqual([is_high_value(prize_value_usd(q.tournament_slugs, q.question_weight)) for q in (low, high)], [False, True])
        bot = self.parity_bot()
        for question, cap in ((low, Decimal("0.80")), (high, Decimal("1.60"))):
            with self.subTest(question=question.id_of_question):
                route = bot._route_for(question)
                self.assertEqual(bot._parity_plan_for(question, route, Decimal("0.30"), False, 0).max_usd, cap)
                # The cheaper path's plan and a stopped day's plan carry it too.
                self.assertEqual(bot._parity_plan_for(question, route, Decimal("0.30"), True, 0).max_usd, cap)
        with mock.patch.object(type(bot.meter), "parity_stopped", return_value=True):
            stopped = bot._parity_plan_for(high, bot._route_for(high), Decimal("0.30"), False, 0)
        self.assertEqual((stopped.level, stopped.max_usd), (parity.LEVEL_SINGLE, Decimal("1.60")))

    def test_answer_6_minibench_at_full_value_is_high_value_by_that_test_and_keeps_opus(self):
        # As live (GLASS_EARTH_MINIBENCH_FULL_VALUE true): every MiniBench question is high value, so it
        # gets the high-value cap; it is lifted, so its calls keep Opus even with the high-value model on.
        self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
        for fable in (False, True):
            with self.subTest(fable=fable):
                self.fresh()
                self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
                _, _, note, _, order = self.run_question(slug="minibench", fable=fable)
                self.assertEqual(self.outcome(note, order), ("dddddF", 5, True, None, "1.60"))
                self.assertEqual({r["model"] for r in self.fakes.of("forecast")}, {OPUS})

    # ---------------------------------------------------------------- the pair and draws 4 and 5

    def test_answer_6_at_20_decs_mean_cost_a_high_value_question_runs_draws_4_and_5_and_makes_the_pair(self):
        seen = {}
        for fable in (False, True):
            for cap in ("0.80", "1.60"):
                self.fresh()
                _, report, note, _, order = self.run_question(fable=fable, high_value_max_usd=cap)
                seen[fable, cap] = self.outcome(note, order)
                # Today's single forecast, when made, from the route's model.
                self.assertLessEqual({r["model"] for r in self.fakes.of("forecast")}, {FABLE if fable else OPUS})
                self.assertLessEqual(sum(Decimal(v) for v in note["cost_usd"].values()), Decimal(cap))
        self.assertEqual(
            seen,
            {
                # Opus: 0.80 stopped the draws at three (0.5273 booked, a fourth's worst case passes 0.80);
                # 1.60 has room for draws 4 and 5 with the single forecast's room kept, then the forecast.
                (False, "0.80"): ("dddF", 3, True, "question cap", "0.80"),
                (False, "1.60"): ("dddddF", 5, True, None, "1.60"),
                # Fable: under 0.80 the pair was never made (0.5273 + 0.6195 passes it); under 1.60 only the
                # single forecast's room is in the way of draw 5, so it is made there, and draw 5 runs.
                (True, "0.80"): ("ddd", 3, False, "question cap", "0.80"),
                (True, "1.60"): ("ddddFd", 5, True, None, "1.60"),
            },
        )

    def test_answer_6_at_the_gates_own_worst_case_the_pair_is_made_with_three_draws(self):
        # (c) Each draw books its whole worst case, US$0.3851404. 1.60 holds three of them and the single
        # forecast with Opus (1.2357 + 0.2603), not a fourth draw (1.6208). With Fable the single
        # forecast's worst case (0.6195) does not fit after three draws, and nothing is held for it
        # before draw 3 (ruling 6 holds room before draws 4 and 5 only).
        seen = {}
        for fable in (False, True):
            for cap in ("0.80", "1.60"):
                self.fresh()
                _, _, note, _, order = self.run_question(fable=fable, draw=WORST_DRAW, high_value_max_usd=cap)
                seen[fable, cap] = self.outcome(note, order)
        self.assertEqual(
            seen,
            {
                (False, "0.80"): ("dF", 1, True, "question cap", "0.80"),
                (False, "1.60"): ("dddF", 3, True, "question cap", "1.60"),
                (True, "0.80"): ("d", 1, False, "question cap", "0.80"),
                (True, "1.60"): ("ddd", 3, False, "question cap", "1.60"),
            },
        )

    def test_answer_6_the_most_a_draw_may_book_for_all_five_and_the_pair_under_160(self):
        # (c) With Opus: at US$0.2704 a draw (0.27 and its parsing) all five run and the pair is made; at
        # US$0.2739 the fifth has no room. Under 0.80 the same draws stop at two and no pair.
        for draw, expected in (("0.27", ("dddddF"[:4] + "Fd", 5, True, None, "1.60")), ("0.2735", ("ddddF", 4, True, "question cap", "1.60"))):
            with self.subTest(draw=draw):
                self.fresh()
                _, _, note, _, order = self.run_question(draw=draw)
                self.assertEqual(self.outcome(note, order), expected)
        self.fresh()
        _, _, note, _, order = self.run_question(draw="0.27", high_value_max_usd="0.80")
        self.assertEqual(self.outcome(note, order), ("dd", 2, False, "question cap", "0.80"))

    def test_answer_6_a_low_value_question_is_unchanged(self):
        # The same question and costs with the high-value cap at 1.60 and as it was (0.80 for all): the
        # same sealed note, its cap 0.80, with the high-value model off and on.
        for fable in (False, True):
            notes = {}
            for cap in ("0.80", "1.60"):
                self.fresh()
                _, report, note, lines, order = self.run_question(slug="minibench", fable=fable, high_value_max_usd=cap)
                note = dict(note)
                note.pop("seconds")
                notes[cap] = (note, lines, order, report.prediction)
            self.assertEqual(notes["0.80"], notes["1.60"])
            self.assertEqual((notes["1.60"][0]["plan"]["question_cap_usd"], notes["1.60"][2]), ("0.80", "dddF"))

    # ---------------------------------------------------------------- what still binds

    def test_answer_6_the_daily_cap_still_sets_a_high_value_questions_plan(self):
        # (c) Room 1.20 after the question on today's path (0.4638964): a plan at five draws would hold the
        # whole 1.60, and under 1.60 the room holds three draws (1.1554) and no pair. Under the low-value cap
        # it holds the full plan (0.80), so the question takes that (the PAR4 checker's finding 1, 21 Dec):
        # three draws and the pair at 20 Dec's mean cost, as 0.80 gave before answer 6.
        _, _, note, _, order = self.run_question(cap=str(Decimal("0.4638964") + Decimal("1.20")), reserve="0")
        self.assertEqual((note["level"], note["plan"]["extra_usd"], note["plan"]["question_cap_usd"]), (parity.LEVEL_FULL, "0.80", "0.80"))
        self.assertEqual((order, note["old"]["made"], note["stopped_by"]), ("dddF", True, "question cap"))
        # And room for the whole 1.60 gives the full plan at 1.60.
        self.fresh()
        _, _, note, _, order = self.run_question(cap=str(Decimal("0.4638964") + Decimal("1.60")), reserve="0")
        self.assertEqual((note["level"], note["plan"]["extra_usd"], order), (parity.LEVEL_FULL, "1.60", "dddddF"))
        # Room short of even the low-value cap: today's single call, as for any question.
        self.fresh()
        _, _, note, _, order = self.run_question(cap=str(Decimal("0.4638964") + Decimal("0.79")), reserve="0")
        self.assertEqual((note["level"], note["plan"]["question_cap_usd"], order), (parity.LEVEL_SINGLE, "1.60", "F"))

    def test_answer_6_the_daily_cap_still_stops_a_high_value_questions_draws_and_its_single_forecast(self):
        from spend import SpendCapReached

        # Under 1.60 draw 5 fits beside draw 4 while it runs (in flight at its worst case), so both start;
        # the meter refuses draw 4: the draws end there, and the single forecast is left out (ruling 6).
        _, report, note, _, order = self.run_question(answers={4: SpendCapReached("SYNTHETIC refusal")})
        self.assertEqual(order, "ddddd")
        self.assertEqual((note["stopped_by"], note["old"]), ("daily cap", {"made": False, "why": "daily cap", "tries": 0}))
        self.assertEqual((note["draws_read"], report.prediction), (4, 0.25))

    def test_answer_6_the_reserve_for_questions_still_to_come_binds_a_high_value_question(self):
        from parity_fakes import history_lines, write_history

        # The busiest day had 10 questions at 0.20: 2.00 is held for those still to come today (c).
        write_history(history_lines("2026-12-20", 10, "0.20"))
        _, _, note, _, order = self.run_question(cap=str(Decimal("0.4638964") + Decimal("2.00") + Decimal("1.20")), reserve="0")
        plan = note["plan"]
        self.assertEqual((plan["reserve_usd"], plan["room_usd"], plan["high_value_reserve_usd"]), ("2.00", "1.2000000", "0"))
        # Room 1.20 holds no plan at 1.60 above three draws, so the question takes the low-value cap's full plan.
        self.assertEqual((note["level"], plan["question_cap_usd"], order), (parity.LEVEL_FULL, "0.80", "dddF"))

    def test_answer_6_at_the_live_reserve_a_low_value_question_holds_it_back_and_a_high_value_one_does_not(self):
        # GLASS_EARTH_HIGH_VALUE_RESERVE_USD is 1.00 in the live repository. Cap: today's path, 1.60, 0.10.
        # (c) The low-value question has room 0.70 after the 1.00: not the 0.80 even three draws hold, so
        # today's single call. The high-value one has room 1.70: the full plan at its 1.60.
        cap = str(Decimal("0.4638964") + Decimal("1.60") + Decimal("0.10"))
        rooms = {}
        for slug in ("minibench", HIGH):
            self.fresh()
            _, _, note, _, order = self.run_question(slug=slug, cap=cap, reserve="1.00")
            rooms[slug] = (note["plan"]["high_value_reserve_usd"], note["plan"]["room_usd"], note["level"], note["plan"]["question_cap_usd"], order)
        self.assertEqual(rooms["minibench"], ("1.00", "0.7000000", parity.LEVEL_SINGLE, "0.80", "F"))
        self.assertEqual(rooms[HIGH], ("0", "1.7000000", parity.LEVEL_FULL, "1.60", "dddddF"))

    def test_answer_6_the_failed_draws_quarter_still_binds_a_high_value_question(self):
        # A cap of US$4.00: failed draws may book US$1.00. Every draw's call fails at its worst case
        # (US$0.322476 (c)). Under 0.80 the question's own cap stopped them at two; under 1.60 its cap
        # has room for a third, and the quarter stops it: parity stops for the day.
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 40)}
        bot = self.parity_bot(cap="4.00")
        self.fakes.single_answer = yes(64)
        self.fakes.costs = dict(COSTS)
        [report] = self.forecast(bot, [binary(1, slug=HIGH)])
        note = self.notes()[90001]
        self.assertEqual((len(self.fakes.of("draw")), note["stopped_by"], note["plan"]["question_cap_usd"]), (2, parity.LIMIT_FAILED_DRAWS, "1.60"))
        self.assertEqual((report.prediction, note["posted"]["source"]), (0.64, "single call"))
        self.assertEqual(bot.meter.failed_draws_today, 2 * Decimal("0.322476"))
        self.assertLessEqual(bot.meter.failed_draws_today, bot.meter.failed_draw_allowance)
        self.assertTrue(bot.meter.parity_stopped())


class Answer3AsBuiltTests(ParityTestCase):
    """
    (rule) "As built: post from the 1 or 2 read draws, with the single forecast made in the room kept for it."
    Two read: tests/test_parity_rulings_dec21.py,
    test_ruling_6_with_fewer_than_three_read_the_draws_stop_at_the_room_kept_and_the_forecast_is_made. One read,
    and either with the single forecast cut off (answer 4), here.
    """

    def run_question(self, answers, ending=None, publish=False):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50), **answers}
        self.fakes.single_answer = yes(64)
        self.fakes.single_ending = ending or {}
        self.fakes.costs = {**COSTS, "draw": "0.05"}
        made = self.parity_bot(publish=publish)
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [binary(1)])
        order = [request["kind"] for request in self.fakes.requests if request["kind"] in ("draw", "forecast")]
        return report, self.notes(publish)[90001], parity_lines(logs), order

    def test_answer_3_two_of_the_first_three_fail_only_the_room_kept_blocks_draw_4_and_the_one_read_is_posted(self):
        # (c) 0.0803 + 3 x 0.05 + the read draw's parsing 0.0004 + the two unread draws' parsing: draw 4 alone
        # fits under 0.80; with the single forecast's room kept (0.2603) it does not. With one draw read the
        # draws stop there, and the single forecast is made from that room.
        report, note, lines, order = self.run_question({1: UNREADABLE, 2: UNREADABLE}, publish=True)
        self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
        self.assertEqual((note["draws_read"], note["stopped_by"], note["kept_for_old_usd"]), (1, "question cap", "0.2603404"))
        self.assertEqual([d["outcome"] for d in note["draws"]], ["failed", "failed", "ok", "not started", "not started"])
        self.assertEqual((note["posted"]["source"], note["posted"]["forecast"], report.prediction), ("draws", {"probability_yes": 0.3}, 0.3))
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90001, "probability_yes": 0.3, "source": "api"}])
        self.assertEqual((note["old"]["made"], note["old"]["forecast"], note["old"]["tries"]), (True, {"probability_yes": 0.64}, 1))
        self.assertNotIn("before_draw", note["old"])
        self.assertLessEqual(sum(Decimal(v) for v in note["cost_usd"].values()), Decimal("0.80"))
        [line] = lines
        self.assertTrue(line.startswith("Parity: question 90001 (post 9001): 1 of 5 draws read: 2 failed (2 "), line)
        self.assertTrue(line.endswith(
            "the question cap stopped the draws, with US$0.2603 of it kept for today's single forecast; "
            "posted: the draws' aggregate"), line)

    def test_answer_3_with_two_read_or_one_the_single_forecast_made_in_the_room_is_held_to_answer_4(self):
        for answers, read, posted in (({2: UNREADABLE}, 2, 0.2), ({1: UNREADABLE, 2: UNREADABLE}, 1, 0.3)):
            with self.subTest(read=read):
                self.tearDown()
                self.setUp()
                report, note, lines, order = self.run_question(answers, ending={"finish_reason": "length"})
                self.assertEqual(order, ["draw", "draw", "draw", "forecast"])
                self.assertEqual((note["draws_read"], note["kept_for_old_usd"], report.prediction), (read, "0.2603404", posted))
                self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})
                self.assertEqual(lines[-1], Answer4CutOffSingleForecastTests.NO_PAIR.format("CutOffAtLimit"))


class Answer5AsBuiltTests(ParityTestCase):
    """
    (rule) "As built: parity stays stopped until the next UTC day." The stop of ruling 8, then the daily cap
    raised the same day: still stopped; the next UTC day it starts again. The stop and the next day with the
    same cap: tests/test_parity_rulings_dec21.py, test_ruling_8_the_failed_draws_and_the_stop_hold_across_runs_
    and_end_with_the_utc_day and test_ruling_8_past_the_quarter_parity_stops_for_the_day_and_questions_get_
    todays_single_call.
    """

    def test_answer_5_raising_the_daily_cap_the_same_day_leaves_parity_stopped_until_the_next_utc_day(self):
        # A cap of US$4.00: failed draws may book US$1.00. Every draw's call fails at its worst case
        # (US$0.322476 (c)): after question 1, US$0.6450 is booked and one more draw (US$0.3851) cannot
        # fit: parity stops for the day.
        self.fakes.costs = dict(COSTS)
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 40)}
        self.fakes.single_answer = yes(64)
        self.forecast(self.parity_bot(cap="4.00"), [binary(1), binary(2)])
        self.assertEqual(len(self.fakes.of("draw")), 2)
        stops = [line for line in self.read_jsonl("forecasts/spend.jsonl") if line.get("event") == spend.PARITY_STOPPED_EVENT]
        self.assertEqual([line["failed_draw_allowance_usd"] for line in stops], ["1.0000"])

        # The same UTC day, later: the cap raised to US$19.40. Its quarter, US$4.85, would hold many more
        # draws, and parity stays stopped: no draw, today's single call, posted as today.
        self.fakes.draw_answers = {}
        raised = self.parity_bot(cap="19.40", publish=True)
        self.assertEqual(raised.meter.failed_draw_allowance, Decimal("4.85"))
        self.assertTrue(raised.meter.parity_stopped())
        self.assertIsNone(raised.meter.open_draw(Decimal("0.01")))
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(raised, [binary(3)])
        self.assertEqual((len(self.fakes.of("draw")), report.prediction), (2, 0.64))
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90003, "probability_yes": 0.64, "source": "api"}])
        note = self.notes(publish=True)[90003]
        self.assertEqual((note["level"], note["posted"]["source"]), (parity.LEVEL_SINGLE, "single call"))
        # The line names the stop, with the money as it stands under the raised cap.
        self.assertEqual(parity_lines(logs), [
            "Parity: question 90003 (post 9003): 0 of 5 draws read: the plan gave none: parity is stopped for the "
            "day: failed draws have booked US$0.6450 of the US$4.8500 they may, a quarter of the day's cap, and a "
            "draw's worst case here is US$0.3851; posted: today's single call"
        ])

        # Still the same day, at 23:59:59 UTC: still stopped.
        self.now = lambda: NOW.replace(hour=23, minute=59, second=59) + timedelta(seconds=self.loop.time())
        late = self.parity_bot(cap="19.40")
        self.forecast(late, [binary(4)])
        self.assertEqual(len(self.fakes.of("draw")), 2)
        self.assertTrue(late.meter.parity_stopped())

        # The next UTC day, the raised cap kept: parity starts again, five draws and the single forecast.
        self.now = lambda: NOW + timedelta(days=1, seconds=self.loop.time())
        tomorrow = self.parity_bot(cap="19.40")
        self.assertFalse(tomorrow.meter.parity_stopped())
        self.forecast(tomorrow, [binary(5)])
        self.assertEqual(len(self.fakes.of("draw")), 2 + 5)
        self.assertEqual(self.notes()[90005]["draws_read"], 5)
        self.assertFalse(tomorrow.meter.parity_stopped())

    def test_answer_5_in_the_same_run_a_raised_cap_does_not_start_parity_again(self):
        # The meter of a run that stopped parity, its cap raised while the run goes on (as a later run
        # would read it): the stop holds for the rest of the UTC day, and ends with it.
        moment = [NOW.replace(hour=20)]
        meter = self.make_meter(cap="4.00", reserve="0", clock=lambda: moment[0])
        slot = meter.open_draw(Decimal("0.30"))
        token = spend.current_draw.set(slot)
        try:
            reservation = meter.reserve_call(Decimal("0.80"), OPUS, parity.FORECASTER_PURPOSE)
        finally:
            spend.current_draw.reset(token)
        meter.settle_failed(reservation, "SyntheticOutage")
        meter.close_draw(slot, failed=True, number=1, error_type="SyntheticOutage")
        self.assertTrue(meter.parity_stopped(Decimal("0.30")))
        meter.cap = Decimal("19.40")
        self.assertEqual(meter.failed_draw_allowance, Decimal("4.85"))
        self.assertTrue(meter.parity_stopped())
        self.assertIsNone(meter.open_draw(Decimal("0.01")))
        moment[0] += timedelta(hours=4)
        self.assertFalse(meter.parity_stopped())
        self.assertIsNotNone(meter.open_draw(Decimal("0.30")))


class Answer7GapTests(ParityTestCase):
    """
    (rule) Answer 7: "Leave them for now. Write both into the hand-off as must-fix before P2 or AskNews is
    switched on." Both are closed. The first, P2's re-ask priced without the AskNews tokens (main.py,
    _p2_reask_cost), is held by tests/test_p2_wiring.py,
    test_the_worst_case_holds_the_reask_and_the_searches_when_p2_and_asknews_are_both_on. The second is held
    here: parity's reading of the spend log (parity.read_history) counts a question P2 alone forecast (purpose
    p2_forecaster) in the busiest day and in today's done, as it counts one today's path or the draws forecast.
    """

    def test_answer_7_a_question_p2_alone_forecast_is_in_the_busiest_day_and_in_todays_done(self):
        from parity_fakes import history_lines, write_history

        write_history(
            history_lines("2026-12-20", 2, "0.20", first_id=1000)
            + history_lines("2026-12-20", 3, "0.20", first_id=1100, purpose="p2_forecaster")
            + history_lines(NOW.date().isoformat(), 1, "0.20", first_id=1200)
            + history_lines(NOW.date().isoformat(), 2, "0.20", first_id=1300, purpose="p2_forecaster")
        )
        history = parity.read_history([Path("forecasts/spend.jsonl")], NOW.date().isoformat())
        self.assertEqual((history.busiest_day, history.done_today), (2 + 3, frozenset({1200, 1300, 1301})))
