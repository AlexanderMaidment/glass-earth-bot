"""
Parity's draws drop a reply that was refused or that ended in an error, even
when it holds text (metered_llm.RefusedReply; Alex, 22 Dec 2026). So does
today's single call, since 24 Dec 2026 (SingleCallTests): there a refused, an
errored or a cut-off reply is a failed try, and never a forecast.

The replies are OpenRouter-shaped JSON put through litellm's own conversion
(OpenrouterConfig.transform_response), so what the bot sees is what litellm
makes of them. No model call, no network, a virtual clock.

The tests of numeric draws need GLASS_EARTH_PARITY_NUMERIC and are skipped in
a copy of the bot without it.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import unittest
from decimal import Decimal
from typing import Any
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import forecasting_tools.ai_models.general_llm as general_llm
import httpx
import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openrouter.chat.transformation import OpenrouterConfig
from litellm.types.utils import ModelResponse

import main
import metered_llm
import parity
import parity_fakes
from metered_llm import (
    CutOffAtLimit,
    MeteredLlm,
    NoAnswerText,
    RefusedReply,
    finish_reasons,
    refused_or_errored,
    whole_answers_from,
)
from parity_fakes import UNREADABLE, ParityTestCase, binary, yes
from virtual_time import VirtualTimeLoop, run_virtual

D = Decimal
OPUS = "openrouter/anthropic/claude-opus-5.5"
NEEDS_NUMERIC = unittest.skipUnless(hasattr(parity, "NUMERIC_ENV"), "needs GLASS_EARTH_PARITY_NUMERIC")
_litellm_acompletion = litellm.acompletion
# Under this cap a question's numeric draws run one at a time, so a re-ask has room and is the next request.
ONE_AT_A_TIME = {"max_usd": "0.79", "high_value_max_usd": "0.79"}

# How a reply ends: the fields of OpenRouter's choice that differ from a whole reply's.
CONTENT_FILTER = {"finish_reason": "content_filter", "native_finish_reason": "refusal"}
NATIVE_ONLY = {"finish_reason": "stop", "native_finish_reason": "refusal"}
ERROR = {"finish_reason": "error", "native_finish_reason": "error"}
CHOICE_ERROR = {"error": {"code": 502, "message": "SYNTHETIC provider words"}}
MESSAGE_REFUSAL = {"refusal": "SYNTHETIC refusal words"}


def raw_reply(text: str | None, *, cost: float = 0.05, prompt: int = 900, written: int = 40, **ending: Any) -> dict:
    """One reply as OpenRouter's JSON. `ending` may hold any field of the choice, and the message's refusal."""
    message = {"role": "assistant", "content": text, "refusal": ending.pop("refusal", None), "reasoning": None}
    choice = {"index": 0, "finish_reason": "stop", "native_finish_reason": "end_turn", "logprobs": None, "message": message}
    return {
        "id": "gen-synthetic", "object": "chat.completion", "created": 1, "provider": "Anthropic",
        "model": "anthropic/claude-opus-5.5", "choices": [{**choice, **ending}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": written, "total_tokens": prompt + written, "cost": cost},
    }


def converted(raw: dict, model: str = OPUS) -> ModelResponse:
    """The reply as litellm hands it to the bot."""
    return OpenrouterConfig().transform_response(
        model=model, raw_response=httpx.Response(200, json=raw), model_response=ModelResponse(model=model),
        logging_obj=mock.MagicMock(), request_data={}, messages=[], optional_params={}, litellm_params={}, encoding=None,
    )


class ReadingTests(unittest.TestCase):
    """finish_reasons and refused_or_errored, on what litellm makes of the JSON."""

    def read(self, **ending: Any) -> tuple[str | None, str | None, str | None]:
        reply = converted(raw_reply("SYNTHETIC text", **ending))
        found = finish_reasons(reply)
        return found["finish_reason"], found["native_finish_reason"], refused_or_errored(reply)

    def test_what_litellm_leaves_of_each_ending_and_how_it_is_read(self):
        for ending, wanted in (
            ({}, ("stop", "end_turn", None)),
            ({"finish_reason": "length", "native_finish_reason": "max_tokens"}, ("length", "max_tokens", None)),
            (CONTENT_FILTER, ("content_filter", "refusal", "refused")),
            ({**CONTENT_FILTER, "native_finish_reason": None}, ("content_filter", None, "refused")),
            (NATIVE_ONLY, ("stop", "refusal", "refused")),
            ({"finish_reason": None, "native_finish_reason": "Refusal"}, ("stop", "Refusal", "refused")),
            # litellm turns these into its own words, and puts the one received over OpenRouter's native one.
            ({"finish_reason": "refusal", "native_finish_reason": "x"}, ("content_filter", "refusal", "refused")),
            (ERROR, ("stop", "error", "error")),
            ({"finish_reason": "ERROR", "native_finish_reason": "x"}, ("stop", "ERROR", "error")),
            ({"finish_reason": "error", "native_finish_reason": "refusal"}, ("stop", "error", "error")),
            ({"finish_reason": "a new word", "native_finish_reason": "end_turn"}, ("stop", "a new word", None)),
            # With both finish reasons those of a whole reply.
            (MESSAGE_REFUSAL, ("stop", "end_turn", "refused")),
            ({"refusal": " "}, ("stop", "end_turn", None)),
            (CHOICE_ERROR, ("stop", "end_turn", "error")),
            ({"error": {"code": 0}}, ("stop", "end_turn", "error")),
            ({"error": "SYNTHETIC"}, ("stop", "end_turn", "error")),
            ({"error": {}}, ("stop", "end_turn", None)),
            ({"error": None}, ("stop", "end_turn", None)),
        ):
            with self.subTest(ending=ending):
                self.assertEqual(self.read(**ending), wanted)

    def test_a_reply_with_no_choice_or_with_odd_fields_is_read_as_neither(self):
        for odd in (None, object(), mock.Mock(choices=[]), mock.Mock(choices=None)):
            self.assertEqual(finish_reasons(odd), {"finish_reason": None, "native_finish_reason": None})
            self.assertIsNone(refused_or_errored(odd))

    def test_the_whole_way_through_litellm_gives_the_same(self):
        """litellm.acompletion itself, with only the HTTP request replaced: the conversion above is the one it uses."""

        async def ask(raw: dict) -> Any:
            async def post(self, url, **kwargs):
                return httpx.Response(200, json=raw, request=httpx.Request("POST", url))

            with mock.patch.object(AsyncHTTPHandler, "post", post):
                return await _litellm_acompletion(
                    model=OPUS, messages=[{"role": "user", "content": "SYNTHETIC"}], api_key="sk-or-synthetic", max_tokens=99
                )

        for ending in (CONTENT_FILTER, NATIVE_ONLY, ERROR, CHOICE_ERROR, MESSAGE_REFUSAL, {}):
            raw = raw_reply("SYNTHETIC text", **ending)
            made, ours = asyncio.run(ask(raw)), converted(raw)
            self.assertEqual(finish_reasons(made), finish_reasons(ours))
            self.assertEqual(refused_or_errored(made), refused_or_errored(ours))
            self.assertEqual(made.choices[0].message.content, "SYNTHETIC text")


class RefusedCase(ParityTestCase):
    """The parity fakes, with chosen replies sent as OpenRouter's JSON through litellm's conversion."""

    def setUp(self) -> None:
        super().setUp()
        # How a reply ends, by a draw's number, and for every call of today's forecast.
        self.draw_raw: dict[int, dict[str, Any]] = {}
        self.single_raw: dict[str, Any] | None = None
        # The same for one call of today's forecast by its number, the fallback forecaster's calls counted too.
        self.single_raws: dict[int, dict[str, Any]] = {}
        self.fakes.costs = {
            "research": "0.08", "summary": "0.0003", "draw": "0.05", "parser": "0.0002", "forecast": "0.04"
        }
        self.fakes.draw_answers = {n: yes(10 * n) for n in range(1, 6)}
        self.fakes.single_answer = yes(64)
        general_llm.acompletion = self.acompletion  # type: ignore[assignment]

    async def acompletion(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        response = await self.fakes.acompletion(messages, **kwargs)
        kind, number = parity_fakes._call.get()
        ending = None
        if kind == "draw":
            ending = self.draw_raw.get(number)
        elif kind == "forecast":
            ending = self.single_raws.get(number, self.single_raw)
        if ending is None:
            return response
        ending = dict(ending)
        text = ending.pop("text", response.choices[0].message.content)
        usage = response.usage
        written = ending.pop("written", usage.completion_tokens)
        return converted(
            raw_reply(
                text, cost=float(self.fakes.costs[kind]), prompt=usage.prompt_tokens, written=written, **ending
            ),
            kwargs["model"],
        )

    def run_one(self, question: Any = None, **bot: Any) -> tuple[Any, Any, dict[str, Any] | None, list[str]]:
        """The bot, the question's report, its parity note, and the run's lines about parity."""
        question = question or binary(1)
        made = self.parity_bot(**{"max_usd": "5.00", **bot})
        with self.assertLogs("run_log", level="INFO") as logs:
            [report] = self.forecast(made, [question])
        lines = [record.getMessage() for record in logs.records if record.getMessage().startswith("Parity: question")]
        return made, report, self.notes().get(question.id_of_question), lines

    def draw_lines(self) -> list[dict[str, Any]]:
        """The spend lines of the draws' own calls, their parsing left out."""
        return [
            line for line in self.spend()
            if line.get("purpose") == parity.FORECASTER_PURPOSE and line["model"].startswith("anthropic/")
        ]


class GuardTests(RefusedCase):
    """MeteredLlm alone, so without the bot."""

    def ask(self, ending: dict[str, Any], *, whole: bool = True, named: bool = False, tries: int = 2, **kwargs: Any):
        self.single_raw = ending
        meter = self.make_meter(cap="50.00", reserve="0", clock=self.now)
        llm = MeteredLlm(
            "openrouter/anthropic/claude-opus-5.5", purpose="forecaster", meter=meter, max_tokens=16000, timeout=300,
            allowed_tries=tries, whole_answers_only=whole, **kwargs,
        )

        async def call() -> str:
            token = whole_answers_from.set(llm if named else None)
            try:
                return await llm.invoke("You are a professional forecaster. SYNTHETIC")
            finally:
                whole_answers_from.reset(token)

        self.loop = VirtualTimeLoop()
        return run_virtual(call(), self.loop)

    def refused(self, ending: dict[str, Any], **kwargs: Any) -> RefusedReply:
        with self.assertRaises(RefusedReply) as raised:
            self.ask(ending, **kwargs)
        return raised.exception

    def test_each_ending_raises_once_with_its_kind_booked_at_its_cost_and_with_no_text_of_the_reply(self):
        for ending, kind in (
            (CONTENT_FILTER, "refused"), (NATIVE_ONLY, "refused"), (MESSAGE_REFUSAL, "refused"),
            (ERROR, "error"), (CHOICE_ERROR, "error"),
        ):
            with self.subTest(ending=ending):
                before = len(self.spend())
                self.fakes.counts.clear()
                error = self.refused({**ending, "text": "SYNTHETIC draft. Probability: 37.37%"})
                self.assertEqual(error.kind, kind)
                self.assertEqual(
                    str(error),
                    "openrouter/anthropic/claude-opus-5.5 (forecaster): the reply "
                    + ("was refused" if kind == "refused" else "ended in an error") + ", so it is not used",
                )
                # allowed_tries is 2 here: it is not asked again.
                self.assertEqual(self.fakes.counts["forecast"], 1)
                [line] = self.spend()[before:]
                self.assertEqual((line["outcome"], line["cost_usd"]), ("ok", "0.04"))

    def test_a_refused_reply_is_named_so_when_it_is_also_empty_or_cut_off(self):
        self.assertEqual(self.refused({**CONTENT_FILTER, "text": None}).kind, "refused")
        self.assertEqual(self.refused({**NATIVE_ONLY, "text": ""}).kind, "refused")
        self.assertEqual(self.refused({"finish_reason": "length", "native_finish_reason": "refusal"}).kind, "refused")
        with self.assertRaises(NoAnswerText):
            self.ask({"text": None})
        with self.assertRaises(CutOffAtLimit):
            self.ask({"finish_reason": "length", "native_finish_reason": "max_tokens"})

    def test_a_model_not_built_for_it_reads_the_reply_as_before_named_or_not(self):
        for ending in (CONTENT_FILTER, NATIVE_ONLY, ERROR, CHOICE_ERROR, MESSAGE_REFUSAL):
            for named in (False, True):
                self.assertEqual(self.ask(ending, whole=False, named=named), yes(64))
        # The unposted single forecast's guards are the two it had (answer 4 of 21 Dec 2026, evening).
        with self.assertRaises(NoAnswerText):
            self.ask({**CONTENT_FILTER, "text": None}, whole=False, named=True)
        self.assertNotIn(RefusedReply, metered_llm.DROPPED_REPLIES)


class DrawTests(RefusedCase):
    """Yes/no draws."""

    def test_five_draws_with_one_refused_post_the_other_four(self):
        for ending in (CONTENT_FILTER, NATIVE_ONLY, ERROR):
            with self.subTest(ending=ending):
                self.fakes.counts.clear()
                self.fakes.requests.clear()
                shutil.rmtree("forecasts", ignore_errors=True)
                self.draw_raw = {2: {**ending, "text": "SYNTHETIC draft.\nProbability: 37.37%"}}
                bot, report, note, lines = self.run_one()
                # The median of 10, 30, 40 and 50.
                self.assertEqual((note["draws_read"], note["retried"], report.prediction), (4, False, 0.35))
                second = next(draw for draw in note["draws"] if draw["n"] == 2)
                self.assertEqual((second["outcome"], second["error"]), ("failed", "RefusedReply"))
                self.assertNotIn("forecast", second)
                # Booked at what it cost, never parsed, and counted as a failed draw.
                self.assertEqual([(l["outcome"], l["cost_usd"]) for l in self.draw_lines()], [("ok", "0.05")] * 5)
                self.assertEqual(len(self.fakes.of("parser")), 2 * 4 + 2)
                self.assertEqual(bot.meter.failed_draws_today, D("0.05"))
                self.assertEqual(
                    lines,
                    ["Parity: question 90001 (post 9001): 4 of 5 draws read: 1 failed (1 RefusedReply); "
                     "posted: the draws' aggregate"],
                )
                self.assertNotIn("37.37", json.dumps(note))

    def test_three_refused_get_one_more_round_and_then_todays_path(self):
        self.draw_raw = {n: dict(CONTENT_FILTER) for n in (1, 3, 5, 6)}
        _, report, note, lines = self.run_one()
        self.assertEqual([d["n"] for d in note["draws"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual((note["draws_read"], note["retried"]), (2, True))
        self.assertEqual((note["posted"]["source"], report.prediction), ("single call", 0.64))
        self.assertEqual(
            lines,
            ["Parity: question 90001 (post 9001): 2 of 5 draws read: 4 failed (4 RefusedReply); "
             "its one retry round was made; posted: today's single call"],
        )

    def test_nothing_of_a_refused_reply_or_of_its_refusal_reaches_the_log(self):
        self.draw_raw = {
            2: {**CONTENT_FILTER, "text": "MARKTEXT Probability: 37.37%", "refusal": "MARKREFUSAL"},
            4: {**ERROR, "text": "MARKTEXT Probability: 37.37%", "error": {"code": 502, "message": "MARKERROR"}},
        }
        with self.assertLogs(level="DEBUG") as logged:
            _, _, note, _ = self.run_one()
        text = "\n".join(record.getMessage() + str(record.exc_info or "") for record in logged.records) + json.dumps(note)
        self.assertEqual(note["draws_read"], 3)
        for mark in ("MARKTEXT", "37.37", "MARKREFUSAL", "MARKERROR"):
            self.assertNotIn(mark, text)


# Every way today's single call can end without a forecast (Alex, 24 Dec 2026), each with text a parser could read.
DRAFT = "SYNTHETIC draft. Probability: 37.37%"
CUT = {"finish_reason": "length", "native_finish_reason": "max_tokens"}
AT_LIMIT = {"written": main.FORECASTER_MAX_TOKENS}
SINGLE_ENDINGS = (
    ("RefusedReply", CONTENT_FILTER), ("RefusedReply", NATIVE_ONLY), ("RefusedReply", MESSAGE_REFUSAL),
    ("RefusedReply", ERROR), ("RefusedReply", CHOICE_ERROR), ("CutOffAtLimit", CUT), ("CutOffAtLimit", AT_LIMIT),
)


class SingleCallTests(RefusedCase):
    """
    (rule) Alex, 24 Dec 2026: "a refused, errored or cut-off reply is a failed
    try, never a forecast", for today's single call.
    """

    def single_lines(self) -> list[dict[str, Any]]:
        """The spend lines of today's forecast calls, their parsing left out."""
        names = ("forecaster", "forecaster_fallback", parity.OLD_FORECAST_PURPOSE)
        return [l for l in self.spend() if l.get("purpose") in names and l["model"] != "openai/gpt-6-luna"]

    def off(self, question: Any = None, **bot: Any) -> tuple[Any, Any]:
        """The bot with parity off, so today's path alone, and what it made of one question."""
        shutil.rmtree("forecasts", ignore_errors=True)
        self.fakes.counts.clear()
        self.fakes.requests.clear()
        made = self.parity_bot(on=False, **bot)
        [report] = self.forecast(made, [question or binary(1)])
        return made, report

    def test_each_such_reply_is_a_failed_try_and_the_next_one_is_the_forecast(self):
        for name, ending in SINGLE_ENDINGS:
            with self.subTest(ending=ending):
                self.single_raws = {1: {**ending, "text": DRAFT}}
                bot, report = self.off()
                self.assertEqual(report.prediction, 0.64)
                self.assertEqual([r["model"] for r in self.fakes.of("forecast")], [OPUS] * 2)
                # Both booked at what they cost; only the second one is parsed; the research is made once.
                self.assertEqual([(l["outcome"], l["cost_usd"]) for l in self.single_lines()], [("ok", "0.04")] * 2)
                self.assertFalse([r for r in self.fakes.of("parser") if "37.37" in r["prompt"]])
                self.assertEqual(len(self.fakes.of("research")), 1)
                self.assertEqual(bot.alerts.counts(), {"retry_used": 1})
                self.assertIn(name, bot.alerts.alerts[0].detail)
                self.assertNotIn("37.37", report.explanation)

    def test_two_such_replies_go_to_the_fallback_forecaster(self):
        for _, ending in SINGLE_ENDINGS:
            with self.subTest(ending=ending):
                self.single_raws = {n: {**ending, "text": DRAFT} for n in (1, 2)}
                bot, report = self.off()
                self.assertEqual(report.prediction, 0.64)
                self.assertEqual([r["model"] for r in self.fakes.of("forecast")], [OPUS, OPUS, bot.fallback_forecaster])
                self.assertEqual(bot.alerts.counts(), {"retry_used": 2, "fallback_forecaster": 1})
                self.assertIn("the fallback forecaster", report.explanation)

    def test_when_every_try_ends_so_there_is_no_forecast_and_an_alert_says_so(self):
        for _, ending in SINGLE_ENDINGS:
            with self.subTest(ending=ending):
                self.single_raw = {**ending, "text": DRAFT}
                bot, report = self.off()
                self.assertIsInstance(report, BaseException)
                self.assertEqual(len(self.fakes.of("forecast")), 3)
                self.assertEqual(len(self.single_lines()), 3)
                self.assertEqual(bot.alerts.counts()["question_failed"], 1)
                self.assertEqual(self.read_jsonl("forecasts/dry_run/ledger.jsonl"), [])

    def test_it_holds_for_every_question_type(self):
        self.fakes.single_answer = None
        for question in (binary(1), parity_fakes.choice(1), parity_fakes.numeric_q(1), parity_fakes.discrete_q(1)):
            with self.subTest(question=type(question).__name__):
                # Its text is a whole answer of the question's type, so only how it ended stops it.
                self.single_raws = {1: dict(CONTENT_FILTER)}
                bot, report = self.off(question)
                self.assertEqual(len(self.fakes.of("forecast")), 2)
                self.assertEqual(bot.alerts.counts(), {"retry_used": 1})
                self.assertNotIsInstance(report, BaseException)

    def test_it_holds_for_every_model_that_makes_todays_forecast_and_for_no_other(self):
        bot = self.parity_bot(on=False)
        for llm in (
            bot.get_llm("default", "llm"), bot.get_llm("forecaster_default", "llm"),
            bot.get_llm("forecaster_high_value", "llm"), bot._fallback_llm,
        ):
            self.assertTrue(llm.whole_answers_only, llm.model)
        for llm in (
            bot.get_llm("researcher", "llm"), bot.get_llm("parser", "llm"), bot.get_llm("summarizer", "llm"),
            bot._degraded_researcher,
        ):
            self.assertFalse(llm.whole_answers_only, llm.model)

    def test_nothing_of_such_a_reply_reaches_the_log_or_an_alert(self):
        self.single_raws = {
            1: {**CONTENT_FILTER, "text": "MARKTEXT Probability: 37.37%", "refusal": "MARKREFUSAL"},
            2: {**ERROR, "text": "MARKTEXT Probability: 37.37%", "error": {"code": 502, "message": "MARKERROR"}},
        }
        with self.assertLogs(level="DEBUG") as logged:
            bot, report = self.off()
        text = "\n".join(r.getMessage() + str(r.exc_info or "") for r in logged.records)
        text += " ".join(str(a) for a in bot.alerts.alerts) + report.explanation
        for mark in ("MARKTEXT", "37.37", "MARKREFUSAL", "MARKERROR"):
            self.assertNotIn(mark, text)

    def test_with_parity_on_the_unposted_forecast_is_tried_again_after_a_refusal(self):
        # As today's path now does. A cut-off one is still dropped with no other try (answer 4 of 21 Dec 2026).
        for ending in (CONTENT_FILTER, NATIVE_ONLY, ERROR):
            with self.subTest(ending=ending):
                shutil.rmtree("forecasts", ignore_errors=True)
                self.fakes.counts.clear()
                self.fakes.requests.clear()
                self.single_raws = {1: {**ending, "text": DRAFT}}
                _, report, note, _ = self.run_one()
                self.assertEqual((note["old"]["made"], note["old"]["tries"]), (True, 2))
                self.assertEqual(note["old"]["forecast"], {"probability_yes": 0.64})
                self.assertEqual((report.prediction, len(self.fakes.of("forecast"))), (0.3, 2))
        shutil.rmtree("forecasts", ignore_errors=True)
        self.fakes.counts.clear()
        self.single_raws = {1: {**CUT, "text": DRAFT}}
        _, _, note, _ = self.run_one()
        self.assertEqual(note["old"], {"made": False, "why": "CutOffAtLimit", "tries": 1})

    @NEEDS_NUMERIC
    def test_a_numeric_question_whose_draws_fail_never_posts_a_refused_single_forecast(self):
        # Every draw is refused, and so is the first single forecast, though its text is a whole answer.
        self.set_env(**{parity.NUMERIC_ENV: "true"})
        self.fakes.draw_answers, self.fakes.single_answer = {}, None
        self.draw_raw = {n: dict(CONTENT_FILTER) for n in range(1, 9)}
        self.single_raws = {1: dict(NATIVE_ONLY)}
        bot, _, note, _ = self.run_one(parity_fakes.numeric_q(1))
        self.assertEqual((note["draws_read"], note["posted"]["source"]), (0, "single call"))
        self.assertEqual(len(self.fakes.of("forecast")), 2)
        self.assertEqual(bot.alerts.counts().get("retry_used"), 1)


def on_requests(case: RefusedCase) -> list[dict[str, Any]]:
    """Every request to the parity model that is a draw's: all but the single forecast's, whatever they carry."""
    return [r for r in case.fakes.requests if r["model"] == "openrouter/anthropic/claude-opus-5.6"]


class EffortTests(RefusedCase):
    # The single forecast is Opus 5.5's, so on 5.6 every request to that model is a draw's.
    MODEL = "anthropic/claude-opus-5.6"
    HIGH = {"reasoning": {"effort": "high"}}

    def test_every_draw_on_opus_56_asks_for_effort_high_the_retry_round_included(self):
        self.draw_raw = {n: dict(CONTENT_FILTER) for n in (1, 3, 5)}
        self.fakes.draw_answers[6] = yes(60)
        self.run_one(model=self.MODEL)
        sent = on_requests(self)
        self.assertEqual(len(sent), 6)
        self.assertEqual([request["kwargs"].get("extra_body") for request in sent], [self.HIGH] * 6)

    @NEEDS_NUMERIC
    def test_a_numeric_draws_reask_on_opus_56_asks_for_effort_high_too(self):
        self.set_env(**{parity.NUMERIC_ENV: "true"})
        self.fakes.draw_answers, self.fakes.single_answer = {1: UNREADABLE}, None
        self.run_one(parity_fakes.numeric_q(1), model=self.MODEL, **ONE_AT_A_TIME)
        sent = on_requests(self)
        self.assertEqual(len(sent), 6)
        self.assertEqual(sum("There is a problem with your answer:" in request["prompt"] for request in sent), 1)
        self.assertEqual([request["kwargs"].get("extra_body") for request in sent], [self.HIGH] * 6)


@NEEDS_NUMERIC
class NumericDrawTests(RefusedCase):
    """Draws on P2's path, and their one re-ask."""

    def setUp(self) -> None:
        super().setUp()
        self.set_env(**{parity.NUMERIC_ENV: "true"})
        # Nothing scripted: every P2 prompt gets an answer P2 reads.
        self.fakes.draw_answers = {}
        self.fakes.single_answer = None

    def test_a_refused_draw_is_dropped_and_not_asked_again(self):
        self.draw_raw = {2: dict(NATIVE_ONLY)}
        _, _, note, _ = self.run_one(parity_fakes.numeric_q(1))
        self.assertEqual((note["draws_read"], note["posted"]["source"]), (4, "draws"))
        self.assertEqual([d.get("error") for d in note["draws"]], [None, "RefusedReply", None, None, None])
        self.assertEqual(len(self.fakes.of("draw")), 5)

    def test_a_refused_reask_drops_its_draw_with_both_calls_booked(self):
        self.fakes.costs["draw"] = "0.02"
        self.fakes.draw_answers = {1: UNREADABLE}
        self.draw_raw = {2: dict(CONTENT_FILTER)}
        bot, _, note, _ = self.run_one(parity_fakes.numeric_q(1), **ONE_AT_A_TIME)
        self.assertIn("There is a problem with your answer:", self.fakes.of("draw")[1]["prompt"])
        first = note["draws"][0]
        self.assertEqual((first["n"], first["error"], first["answer"]["asked_again"]), (1, "RefusedReply", True))
        self.assertEqual((note["draws_read"], note["posted"]["source"]), (4, "draws"))
        self.assertEqual([(l["outcome"], l["cost_usd"]) for l in self.draw_lines()], [("ok", "0.02")] * 6)
        self.assertEqual(bot.meter.failed_draws_today, D("0.04"))

    def test_three_refused_get_one_more_round_and_then_todays_path(self):
        self.draw_raw = {n: dict(ERROR) for n in (1, 3, 5, 6)}
        _, _, note, _ = self.run_one(parity_fakes.numeric_q(1))
        self.assertEqual((note["draws_read"], note["retried"], note["posted"]["source"]), (2, True, "single call"))
        self.assertEqual(len(self.fakes.of("forecast")), 1)


if __name__ == "__main__":
    unittest.main()
