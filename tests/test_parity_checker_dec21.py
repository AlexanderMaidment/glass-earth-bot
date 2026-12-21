"""
The PAR4 checker's findings of 21 Dec 2026 on parity's evening answers
(2948a45..46986f4), with a test for each mutant that lived. Each test here
passes on this branch and fails with its mutant in a scratch copy (m,
research/bot/PARITY_EVENING_2026-12-21.md in the desk, section "PAR4 fixer").
They pin, besides: a cancelled call of a model held to whole answers is not
made again (the checker's finding 2), and a dropped reply inside an
exception group is found (main._caused_by looks there too).
Everything runs on fakes: no network, no real clock, no money. All
questions, answers and costs are SYNTHETIC.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
import parity_fakes
from metered_llm import CutOffAtLimit, NoAnswerText, dropped_reply, whole_answers_from
from parity_fakes import UNREADABLE, ParityModels, ParityTestCase, binary, yes
from virtual_time import VirtualTimeLoop, run_virtual

OPUS = "openrouter/anthropic/claude-opus-5.5"
HIGH = "fall-futureeval-2026"
COSTS = {"research": "0.08", "summary": "0.0003", "parser": "0.0002", "forecast": "0.04"}

CUT = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\nProbability: 64.64%"


class SurvivorTests(ParityTestCase):
    # ---------------------------------------------------------------- K1: ML18, ML19
    def test_k1_a_model_held_to_whole_answers_waits_between_its_tries_as_the_library_does(self):
        # forecasting-tools 0.3.5: wait_random_exponential(exp_base=2, multiplier=10, min=5, max=60);
        # before the second try that is between 5 and 10 seconds, on the virtual clock.
        waited = {}
        for named in (True, False):
            self.tearDown()
            self.setUp()
            bot = self.parity_bot(on=False)
            llm = bot.get_llm("forecaster_default", "llm")
            self.models.raise_next = [RuntimeError("SYNTHETIC outage")]

            async def go():
                token = whole_answers_from.set(llm if named else None)
                try:
                    return await llm.invoke("You are a professional forecaster. SYNTHETIC question.")
                finally:
                    whole_answers_from.reset(token)

            loop = VirtualTimeLoop()
            self.assertIn("Probability", run_virtual(go(), loop))
            self.assertEqual(len(self.fakes.of("forecast")), 2)
            waited[named] = loop.time()
        for named, seconds in waited.items():
            self.assertGreaterEqual(seconds, 5, (named, waited))
            self.assertLessEqual(seconds, 10, (named, waited))

    # ---------------------------------------------------------------- K2: MA04
    def test_k2_the_question_weight_counts_in_the_high_value_test_that_sets_the_cap(self):
        from routing import is_high_value, prize_value_usd

        full, light = binary(1, slug=HIGH), binary(2, slug=HIGH)
        light.question_weight = 0.01
        self.assertTrue(is_high_value(prize_value_usd(full.tournament_slugs, full.question_weight)))
        self.assertFalse(is_high_value(prize_value_usd(light.tournament_slugs, light.question_weight)))
        bot = self.parity_bot()
        caps = [bot._parity_plan_for(q, bot._route_for(q), Decimal("0.30"), False, 0).max_usd for q in (full, light)]
        self.assertEqual(caps, [Decimal("1.60"), Decimal("0.80")])

    # ---------------------------------------------------------------- K3: MA09, MA10
    def test_k3_the_plans_log_line_names_the_questions_cap_and_its_value(self):
        bot = self.parity_bot()
        ends = []
        for question in (binary(1), binary(2, slug=HIGH)):
            with self.assertLogs("main", level="INFO") as logs:
                bot._parity_plan_for(question, bot._route_for(question), Decimal("0.30"), False, 0)
            [line] = [r.getMessage() for r in logs.records if r.getMessage().startswith("Parity for question")]
            ends.append(line.rsplit("; ", 1)[1])
        self.assertEqual(ends, ["its cap US$0.8000 (low value).", "its cap US$1.6000 (high value)."])

    # ---------------------------------------------------------------- K4: MA24
    def test_k4_the_fallback_forecasters_cut_off_reply_is_dropped_on_the_unposted_forecasts_last_try(self):
        # The route's model gives two whole replies that cannot be read, so the unposted single
        # forecast's third try is the fallback forecaster's: its reply ends at its limit.
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        bot = self.parity_bot(max_usd="5.00")
        fallback = bot._fallback_llm.model
        self.assertNotEqual(fallback, OPUS)
        own_answer = self.fakes._forecast_answer

        def answer(model, prompt, n):
            kind, _ = parity_fakes._call.get()
            if kind == "forecast":
                return CUT if model == fallback else UNREADABLE
            return own_answer(model, prompt, n)

        self.models.forecast_answer = answer
        inner = self.fakes.inner

        async def cut_the_fallback(messages, **kwargs):
            response = await inner(messages, **kwargs)
            if kwargs.get("model") == fallback and ParityModels.kind_of(support.prompt_text(messages), kwargs) == "forecast":
                response.choices[0].finish_reason = "length"
            return response

        self.fakes.inner = cut_the_fallback
        [report] = self.forecast(bot, [binary(1)])
        note = self.notes()[90001]
        self.assertEqual([r["model"] for r in self.fakes.of("forecast")], [OPUS, OPUS, fallback])
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 3})
        self.assertNotIn("64.64", json.dumps(note))
        self.assertEqual((report.prediction, note["posted"]["source"]), (0.3, "draws"))


class UnpostedForecastTriesTests(ParityTestCase):
    def forecast_calls_cut_from(self, first_cut: int) -> None:
        """Every forecast call from the first_cut-th on ends at its limit (finish_reason "length")."""
        inner, seen = self.fakes.inner, {"n": 0}

        async def cut(messages, **kwargs):
            response = await inner(messages, **kwargs)
            if ParityModels.kind_of(support.prompt_text(messages), kwargs) == "forecast":
                seen["n"] += 1
                if seen["n"] >= first_cut:
                    response.choices[0].finish_reason = "length"
            return response

        self.fakes.inner = cut

    # ---------------------------------------------------------------- K5: MA30 (and MA29)
    def test_k5_a_cut_off_reply_on_the_second_try_is_dropped_too(self):
        # Try 1: a whole reply that cannot be read. Try 2, the same model: cut off at its limit.
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        bot = self.parity_bot(max_usd="5.00")
        own_answer, asked = self.fakes._forecast_answer, {"n": 0}

        def answer(model, prompt, n):
            kind, _ = parity_fakes._call.get()
            if kind == "forecast":
                asked["n"] += 1
                return UNREADABLE if asked["n"] == 1 else CUT
            return own_answer(model, prompt, n)

        self.models.forecast_answer = answer
        self.forecast_calls_cut_from(2)
        [report] = self.forecast(bot, [binary(1)])
        note = self.notes()[90001]
        self.assertEqual([r["model"] for r in self.fakes.of("forecast")], [OPUS, OPUS])
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 2})
        self.assertNotIn("64.64", json.dumps(note))
        self.assertEqual((report.prediction, note["posted"]["source"]), (0.3, "draws"))

    # ---------------------------------------------------------------- K7: MA25
    def test_k7a_no_model_is_held_to_whole_answers_once_the_unposted_forecast_is_made(self):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        bot = self.parity_bot()
        real, after = bot._parity_draws_for, []

        async def spy(question, research, plan):
            try:
                return await real(question, research, plan)
            finally:
                after.append(whole_answers_from.get())

        bot._parity_draws_for = spy
        self.forecast(bot, [binary(1)])
        self.assertTrue(self.notes()[90001]["old"]["made"])
        self.assertEqual(after, [None])

    def test_k7b_a_posted_single_call_after_the_unposted_forecast_is_read_as_before_when_cut_off(self):
        # The unposted forecast is made (whole); then an error parity did not plan for sends the
        # question to today's single call, in the same task. That posted call ends at its limit and
        # can be read: it is read and posted on its first try, as at 2948a45.
        from unittest import mock

        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(30), 4: yes(40), 5: yes(50)}
        self.fakes.single_answer = CUT
        self.fakes.costs = {**COSTS, "draw": "0.01"}
        bot = self.parity_bot()
        self.forecast_calls_cut_from(2)
        with mock.patch.object(parity, "aggregate", side_effect=ValueError("SYNTHETIC")):
            [report] = self.forecast(bot, [binary(1)])
        self.assertEqual([r["model"] for r in self.fakes.of("forecast")], [OPUS, OPUS])
        self.assertEqual(report.prediction, 0.6464)

    # ---------------------------------------------------------------- K8: PA10
    def test_k8_a_bad_high_value_cap_is_named_by_its_own_setting(self):
        on = {parity.PARITY_ENV: "true"}
        for raw in ("a lot", "nan", "0", "-1"):
            with self.subTest(raw=raw), self.assertRaises(parity.ParitySettingError) as caught:
                parity.settings_from_env({**on, parity.HIGH_VALUE_MAX_USD_ENV: raw})
            self.assertIn("GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD", str(caught.exception))
        for raw in ("a lot", "0"):
            with self.subTest(low=raw), self.assertRaises(parity.ParitySettingError) as caught:
                parity.settings_from_env({**on, parity.MAX_USD_ENV: raw})
            self.assertNotIn("HIGH_VALUE", str(caught.exception))

    # ---------------------------------------------------------------- K6: CH06, CH07, CH08, CH09
    def test_k6_the_newest_dated_line_holds_the_codes_figures(self):
        from pathlib import Path

        import main

        text = (Path(parity.__file__).resolve().parent / "CHANGES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        newest = " ".join(text.split("\n- ")[1].split())
        self.assertTrue(newest.startswith("2026-12-21 (fingerprint ddaf292c8c80): Parity with the public bot template"))
        for claim in (
            f"({parity.PARITY_ENV}, off by default)",
            f"each from {parity.MODEL_ENV} (unset: Claude Opus 5.5) at reasoning effort "
            f"{parity.DRAW_EFFORT[parity.DEFAULT_MODEL]}, writing at most {main.PARITY_DRAW_MAX_TOKENS:,} tokens",
            f"With fewer than {parity.MIN_DRAWS} read after one more round",
            f"at most US${parity.DEFAULT_MAX_USD} a question ({parity.MAX_USD_ENV}) and "
            f"US${parity.DEFAULT_HIGH_VALUE_MAX_USD} a high-value one ({parity.HIGH_VALUE_MAX_USD_ENV}), inside the daily cap",
        ):
            self.assertIn(claim, newest)
        self.assertEqual((parity.DRAWS, parity.DEFAULT_MODEL), (5, "anthropic/claude-opus-5.5"))
        self.assertIn("gets five forecasts from the same research", newest)


class DryRunTableTests(unittest.TestCase):
    # ---------------------------------------------------------------- K9: DD03
    def test_k9_the_dry_runs_table_names_the_high_value_cap_when_none_is_given(self):
        import tempfile
        from pathlib import Path

        import parity_dry_day as dry
        from test_parity_dry_run import made_up_log

        with tempfile.TemporaryDirectory() as folder:
            spend = Path(folder) / "spend.jsonl"
            made_up_log(spend)
            inputs = dry.measure(spend)
            day = dry.run_day(inputs, spend_path=spend, cap="50.00", questions=2)
            text = dry.table(inputs, spend, [day], questions=2, max_usd=parity.DEFAULT_MAX_USD)
        self.assertIn("per-question cap US$0.80, US$1.60 for a high-value question", text)


class NoPairLineTests(unittest.TestCase):
    # ---------------------------------------------------------------- K10: PA22 (equivalent as built)
    def test_k10_a_made_forecast_never_gives_the_no_pair_line(self):
        self.assertIsNone(parity.why_no_pair({"made": True, "forecast": {"probability_yes": 0.5}, "tries": 1}))
        # No record of a made forecast carries a "why" today; were one to, it still has its pair.
        self.assertIsNone(parity.why_no_pair({"made": True, "why": "CutOffAtLimit", "tries": 1}))
        self.assertIsNone(parity.why_no_pair(None))
        self.assertIsNone(parity.why_no_pair({"made": False, "why": "dropped by the plan"}))
        self.assertEqual(
            parity.why_no_pair({"made": False, "why": "NoAnswerText", "tries": 1}),
            "the unposted single forecast was dropped (NoAnswerText): this question has no pair",
        )


class DryRunScriptTests(unittest.TestCase):
    # ---------------------------------------------------------------- K11: DR01, DR03
    def test_k11_the_dry_run_script_uses_and_names_the_high_value_cap_it_is_given(self):
        import contextlib
        import importlib.util
        import io
        import tempfile
        from pathlib import Path

        from test_parity_dry_run import made_up_log

        root = Path(parity.__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("parity_dry_run_script", root / "scripts" / "parity_dry_run.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        shown = {}
        with tempfile.TemporaryDirectory() as folder:
            spend = Path(folder) / "spend.jsonl"
            made_up_log(spend)
            for cap in (None, "0.80"):
                argv = ["--spend", str(spend), "--questions", "2", "--caps", "7.60", "--at-once", "1"]
                argv += ["--high-value-max-usd", cap] if cap else []
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(script.main(argv), 0)
                shown[cap] = out.getvalue()
        # Unset: US$1.60, and at this daily cap neither question has room for five draws under it.
        self.assertIn("per-question cap US$0.80, US$1.60 for a high-value question", shown[None])
        self.assertRegex(shown[None], r"today's tokens\s+0 of 2 ")
        # Given 0.80: the table says so, and the day is run under it (both questions get five draws).
        self.assertIn("per-question cap US$0.80, US$0.80 for a high-value question", shown["0.80"])
        self.assertRegex(shown["0.80"], r"today's tokens\s+2 of 2 ")


class CancelTests(ParityTestCase):
    # ---------------------------------------------------------------- K12: ML12 (equivalent since finding 2's fix)
    def test_k12_a_cancelled_call_of_a_model_that_is_not_named_is_not_made_again(self):
        bot = self.parity_bot(on=False)
        llm = bot.get_llm("forecaster_default", "llm")
        self.assertEqual(llm.allowed_tries, 2)
        self.fakes.seconds = {"forecast": 30.0}

        async def scenario():
            task = asyncio.ensure_future(llm.invoke("You are a professional forecaster. SYNTHETIC question."))
            await asyncio.sleep(10)  # the first call is in flight
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                return "cancelled"
            return "went on"

        loop = VirtualTimeLoop()
        self.assertEqual(run_virtual(scenario(), loop), "cancelled")
        self.assertEqual((len(self.fakes.of("forecast")), loop.time()), (1, 10.0))

    # ---------------------------------------------------------------- finding 2
    def outcome(self, *, named: bool, draw: bool = False):
        """A call cancelled 10 s into its first try: what ended, the calls made and the virtual seconds."""
        self.tearDown()
        self.setUp()
        bot = self.parity_bot(on=draw)
        llm = bot._parity_llm if draw else bot.get_llm("forecaster_default", "llm")
        kind = "draw" if draw else "forecast"
        self.fakes.seconds = {kind: 30.0}

        async def go():
            token = whole_answers_from.set(llm if named else None)
            try:
                return await llm.invoke("You are a professional forecaster. SYNTHETIC question.")
            finally:
                whole_answers_from.reset(token)

        async def scenario():
            task = asyncio.ensure_future(go())
            await asyncio.sleep(10)  # the first call is in flight
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                return "cancelled"
            return "went on"

        loop = VirtualTimeLoop()
        ended = run_virtual(scenario(), loop)
        booked = [(line["outcome"], line.get("error_type")) for line in self.spend() if line.get("event") == "model_call"]
        return ended, len(self.fakes.of(kind)), round(loop.time(), 1), llm.allowed_tries, booked

    def test_finding_2_a_cancelled_call_of_a_model_held_to_whole_answers_is_not_made_again(self):
        # The unposted single forecast's model (named by whole_answers_from, two tries) stops as the
        # library's own path does and as a draw's model (one try) does: one call, at 10.0 s, booked as failed.
        named = self.outcome(named=True)
        library = self.outcome(named=False)
        draw = self.outcome(named=False, draw=True)
        self.assertEqual(named[:4], ("cancelled", 1, 10.0, 2))
        self.assertEqual(library[:4], ("cancelled", 1, 10.0, 2))
        self.assertEqual(draw[:4], ("cancelled", 1, 10.0, 1))
        self.assertEqual(named[4], [("failed (CancelledError)", None)])

    def test_finding_2_a_named_model_still_tries_an_error_again_and_never_a_dropped_reply(self):
        bot = self.parity_bot(on=False)
        llm = bot.get_llm("forecaster_default", "llm")
        inner = self.fakes.inner

        async def cut(messages, **kwargs):
            response = await inner(messages, **kwargs)
            response.choices[0].finish_reason = "length"
            return response

        async def go():
            token = whole_answers_from.set(llm)
            try:
                return await llm.invoke("You are a professional forecaster. SYNTHETIC question.")
            finally:
                whole_answers_from.reset(token)

        self.fakes.inner = cut
        with self.assertRaises(CutOffAtLimit):
            run_virtual(go(), VirtualTimeLoop())
        self.assertEqual(len(self.fakes.of("forecast")), 1)


class DroppedReplyTests(unittest.TestCase):
    def test_a_dropped_reply_inside_an_exception_group_is_found(self):
        def caused(inner: BaseException) -> RuntimeError:
            try:
                raise RuntimeError("SYNTHETIC outer") from inner
            except RuntimeError as error:
                return error

        group = ExceptionGroup("SYNTHETIC", [ValueError("SYNTHETIC"), NoAnswerText("SYNTHETIC")])
        self.assertEqual(dropped_reply(group), "NoAnswerText")
        self.assertEqual(dropped_reply(caused(group)), "NoAnswerText")
        nested = ExceptionGroup("SYNTHETIC", [ExceptionGroup("SYNTHETIC", [CutOffAtLimit("SYNTHETIC")])])
        self.assertEqual(dropped_reply(nested), "CutOffAtLimit")
        self.assertIsNone(dropped_reply(ExceptionGroup("SYNTHETIC", [ValueError("SYNTHETIC")])))
        self.assertIsNone(dropped_reply(asyncio.CancelledError()))

