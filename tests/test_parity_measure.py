"""
Parity measurement 2 (scripts/parity_measure.py; Alex's ruling 7 of 21 Dec
2026), on fakes only: no network, no real clock, no money, no key. Pinned
here: each draw is a live parity draw, its settings the bot's own and not
copied; the limits of the rule (20 draws, US$5.00), counted under the second
measurement's own label, and the money stop before each draw, on worst
cases and with what is in flight; the booking lines; the failure kinds and
the replies that end at the limit; the key read from an env file alone and
never shown; nothing posted; no forecast value kept; the guards that keep
litellm from reading a .env file at import.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib.util
import io
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import litellm
from forecasting_tools.ai_models import general_llm
from litellm import ModelResponse
from litellm.types.utils import Choices, CompletionTokensDetailsWrapper, Message, Usage

import main as bot_main
import parity
import spend
from metered_llm import booked_as
from spend import ModelRested, SpendCapReached
from support import FAKE_TOKEN, OfflineTestCase, SyntheticModels, prompt_text
from virtual_time import VirtualTimeLoop, run_virtual

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "parity_measure.py"
SPEC = importlib.util.spec_from_file_location("parity_measure", SCRIPT)
measure = importlib.util.module_from_spec(SPEC)
sys.modules["parity_measure"] = measure
SPEC.loader.exec_module(measure)
# The script's own paid_spend_log. Every test runs with it patched to the test's paid/spend.jsonl
# (MeasureTestCase), so that no test books in a checkout's forecasts/dry_run/spend.jsonl. A run on
# fakes books in run/spend.jsonl, as it may not book in the paid one.
PAID_LOG = "paid/spend.jsonl"
PAID_SPEND_LOG = measure.paid_spend_log

NOW = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)
DRAW_MODEL = "openrouter/anthropic/claude-opus-5.5"
DRAW_KEY = "anthropic/claude-opus-5.5"
PARSER_KEY = "openai/gpt-6-luna"
LABEL = "parity_measure_2"
# The first measurement's label (20 Dec 2026): its lines count toward neither limit of the second.
FIRST_LABEL = "parity_measure"
# Not shaped like a real key (tests/test_safety.py).
FAKE_KEY = "SYNTHETIC-openrouter-key-for-tests-only"
ROW_KEYS = {
    "draw", "fixture_id", "question_id", "post_id", "type", "outcome", "failure", "stage", "error_type",
    "refused_by", "draw_call_made", "finish_reason", "at_limit", "dropped", "empty_answer", "input_tokens",
    "output_tokens", "reasoning_tokens", "parser_calls", "draw_call_seconds", "worst_case_usd",
    "booked_under_label_before_usd", "booked_usd", "draw_call_booked_usd", "draw_call_cost_source", "seconds",
}


def reply(
    model: str,
    prompt: str,
    answer: str,
    *,
    finish_reason: str = "stop",
    reasoning_tokens: int | None = None,
    cost: str | None = None,
) -> ModelResponse:
    """A SYNTHETIC litellm reply, with OpenRouter's reported cost when given."""
    prompt_tokens = SyntheticModels.tokens(prompt)
    completion_tokens = SyntheticModels.tokens(answer) + (reasoning_tokens or 0)
    response = ModelResponse(
        id="synthetic",
        model=model,
        choices=[Choices(finish_reason=finish_reason, index=0, message=Message(content=answer, role="assistant"))],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            completion_tokens_details=(
                CompletionTokensDetailsWrapper(reasoning_tokens=reasoning_tokens)
                if reasoning_tokens is not None
                else None
            ),
        ),
    )
    response._hidden_params = (
        {"additional_headers": {"llm_provider-x-litellm-response-cost": float(cost)}} if cost is not None else {}
    )
    return response


class DrawModels:
    """
    SYNTHETIC models for the measurement. A draw call is told by its reasoning
    request (extra_body), parsing by its prompt. Draw call n follows plan[n]:
    its answer (text, or a function of the prompt), why it ended, its
    reasoning tokens, its reported cost, its seconds on the virtual clock, or
    an error it raises. `during` runs inside every request.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.plan: dict[int, dict[str, Any]] = {}
        self.draw_calls = 0
        self.parse_cost = "0.0001"
        self.during: Callable[[], None] | None = None

    async def acompletion(self, messages: list[dict[str, Any]], **kwargs: Any) -> ModelResponse:
        prompt = prompt_text(messages)
        kind = "draw" if "extra_body" in kwargs else "parse"
        tag = spend.current_question.get()
        self.requests.append(
            {
                "kind": kind,
                "kwargs": dict(kwargs),
                "question_id": tag.question_id if tag else None,
                "post_id": tag.post_id if tag else None,
            }
        )
        if self.during is not None:
            self.during()
        await asyncio.sleep(0)
        if kind == "parse":
            if "You are a data analyst helping to convert text into structured data" not in prompt:
                raise AssertionError(f"Unexpected prompt: {prompt[:200]}")
            return reply(kwargs["model"], prompt, SyntheticModels.parse_answer(prompt), cost=self.parse_cost)
        if "You are a professional forecaster" not in prompt:
            raise AssertionError(f"Unexpected prompt: {prompt[:200]}")
        self.draw_calls += 1
        step = self.plan.get(self.draw_calls, {})
        if step.get("seconds"):
            await asyncio.sleep(step["seconds"])
        if "error" in step:
            raise step["error"]
        answer = step.get("answer")
        if callable(answer):
            answer = answer(prompt)
        if answer is None:
            answer = SyntheticModels.default_forecast_answer(kwargs["model"], prompt, self.draw_calls)
        return reply(
            kwargs["model"],
            prompt,
            answer,
            finish_reason=step.get("finish_reason", "stop"),
            reasoning_tokens=step.get("reasoning_tokens"),
            cost=step.get("cost", "0.0100"),
        )

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [request for request in self.requests if request["kind"] == kind]


def booked_line(
    *,
    day: str = "2026-12-20",
    run_mode: str = LABEL,
    model: str = DRAW_KEY,
    purpose: str = "parity_forecaster",
    cost: str = "0.10",
    outcome: str = "ok",
    at: str | None = None,
) -> dict[str, Any]:
    """A spend line of an earlier run, for SYNTHETIC question 70001 (post 7001)."""
    return {
        "spend_version": 1,
        "recorded_at_utc": at or f"{day}T05:00:00Z",
        "utc_day": day,
        "run_mode": run_mode,
        "dry_run": run_mode == LABEL,
        "event": "model_call",
        "question_id": 70001,
        "post_id": 7001,
        "purpose": purpose,
        "model": model,
        "web_search": False,
        "outcome": outcome,
        "cost_usd": cost if outcome == "ok" else "Unknown",
        "cost_source": "openrouter_reported" if outcome == "ok" else "unknown",
        "worst_case_usd": cost,
        "cap_basis_usd": cost,
        "daily_cap_usd": "5.00",
    }


def write_log(lines: list[dict[str, Any]], path: str = "run/spend.jsonl") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def total(lines: list[dict[str, Any]], **where: Any) -> Decimal:
    return sum(
        (
            Decimal(line["cap_basis_usd"])
            for line in lines
            if line.get("event") == "model_call" and all(line.get(k) == v for k, v in where.items())
        ),
        Decimal("0"),
    )


class _CurrentStderr(logging.Handler):
    """A library's console handler: it writes to whatever sys.stderr is when a record comes."""

    def emit(self, record: logging.LogRecord) -> None:
        sys.stderr.write(self.format(record) + "\n")


class MeasureTestCase(OfflineTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.fake = DrawModels()
        self.loop = VirtualTimeLoop()
        self.stdout = ""
        self.stderr = ""
        paid_log = mock.patch.object(measure, "paid_spend_log", return_value=Path(PAID_LOG).resolve())
        paid_log.start()
        self.addCleanup(paid_log.stop)

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.loop.time())

    def run_measure(
        self,
        *args: str,
        out: str = "run/out.json",
        spend_log: str | None = "",
        acompletion: Any = "fake",
    ) -> int:
        if spend_log == "":
            # A run on fakes books in run/spend.jsonl; a paid run, given no --spend-log, in the paid one.
            spend_log = None if "--paid" in args else "run/spend.jsonl"
        argv = ["--out", out, *(["--spend-log", spend_log] if spend_log else []), *args]
        self.loop = VirtualTimeLoop()
        loop = self.loop
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = measure.main(
                argv,
                acompletion=self.fake.acompletion if acompletion == "fake" else acompletion,
                clock=self.now,
                runner=lambda coroutine: run_virtual(coroutine, loop),
            )
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code

    @staticmethod
    def result(out: str = "run/out.json") -> dict[str, Any]:
        return json.loads(Path(out).read_text(encoding="utf-8"))

    def meter(self, path: str = "run/spend.jsonl") -> Any:
        return measure.MeasureMeter(
            limit=Decimal("5.00"), log_path=Path(path), draw_model_key=DRAW_KEY, clock=self.now
        )

    def env_file(self, text: str) -> Path:
        """A SYNTHETIC env file in a folder of its own, outside the test's working folder."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "synthetic.env"
        path.write_text(text, encoding="utf-8")
        return path


class TheDrawsTest(MeasureTestCase):
    def test_on_fakes_the_run_needs_no_key_and_makes_twenty_draws_half_of_each_type(self):
        before = general_llm.acompletion
        code = self.run_measure(spend_log=None, acompletion=None)
        self.assertEqual(code, 0, self.stdout)
        result = self.result()
        self.assertFalse(result["paid"])
        totals = result["totals"]
        self.assertEqual((totals["draws_made"], totals["ok"], totals["failed"], totals["refused"]), (20, 20, 0, 0))
        self.assertEqual(totals["failure_rate"], 0.0)
        self.assertEqual(
            {kind: counts["made"] for kind, counts in totals["by_type"].items()},
            {"binary": 10, "multiple_choice": 10},
        )
        self.assertIsNone(result["stopped_by"])
        # The spend log of a run on fakes goes beside --out, never the bot's own.
        lines = self.read_jsonl("run/out.spend.jsonl")
        self.assertEqual(Counter(line["model"] for line in lines), {DRAW_KEY: 20, PARSER_KEY: 40})
        self.assertFalse(Path("forecasts").exists())
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertEqual(general_llm.acompletion, before)

    def test_the_draws_take_turns_on_saved_fixtures_none_under_forecasts(self):
        inputs = measure.load_inputs()
        self.assertEqual(
            {question_id: item.kind for question_id, item in inputs.items()},
            {990001: "binary", 6001: "binary", 6002: "multiple_choice"},
        )
        self.assertEqual({item.question.id_of_post for item in inputs.values()}, {None, 601, 602})
        for item in inputs.values():
            self.assertTrue(item.fixture.is_file())
            self.assertEqual(item.fixture.parent, ROOT / "tests" / "fixtures" / "shadow")
            self.assertNotIn("forecasts", item.fixture.relative_to(ROOT).parts)
        self.assertEqual(measure.schedule(7), [990001, 6002, 6001, 6002, 990001, 6002, 6001])
        self.assertEqual(Counter(measure.schedule(20)), {990001: 5, 6001: 5, 6002: 10})
        for draws in range(1, 21):
            kinds = Counter(inputs[question_id].kind for question_id in measure.schedule(draws))
            self.assertLessEqual(abs(kinds["binary"] - kinds["multiple_choice"]), 1)
        # No research is saved with these fixtures; the run says so.
        self.assertEqual(measure.RESEARCH, "")
        self.assertEqual(self.run_measure("--draws", "1"), 0)
        self.assertIn("no saved research", self.result()["research"])

    def test_each_draw_is_a_live_parity_draw(self):
        self.set_env(GLASS_EARTH_PARITY="true")
        live = self.make_bot(publish=False)
        mine = measure.build_bot(self.meter(), self.now, Path("run/alerts.jsonl"))
        self.assertEqual(mine.parity, live.parity)
        self.assertEqual(mine.parity, parity.ParitySettings(on=True))
        for name in ("model", "litellm_kwargs", "allowed_tries", "retry_waits", "max_output_tokens", "purpose", "whole_answers_only"):
            self.assertEqual(getattr(mine._parity_llm, name), getattr(live._parity_llm, name), name)
        kwargs = live._parity_llm.litellm_kwargs
        self.assertEqual(
            (kwargs["model"], kwargs["max_tokens"], kwargs["timeout"], kwargs["extra_body"]),
            (DRAW_MODEL, 16000, 300, {"reasoning": {"effort": "high"}}),
        )
        self.assertEqual((live._parity_llm.allowed_tries, live._parity_llm.retry_waits), (1, ()))
        self.assertEqual(spend.rest_key(mine.parity.model, mine._parity_llm.purpose), f"{DRAW_KEY} (parity_forecaster)")
        # What the model is sent is that request, as it stands, for each draw.
        self.assertEqual(self.run_measure("--draws", "2"), 0)
        draws = self.fake.of("draw")
        self.assertEqual(len(draws), 2)
        for request in draws:
            self.assertEqual(request["kwargs"], kwargs)
        self.assertEqual([request["question_id"] for request in draws], [990001, 6002])
        # The parsing of a draw goes to the bot's parser and is booked as the draw.
        self.assertEqual({request["kwargs"]["model"] for request in self.fake.of("parse")}, {"openrouter/openai/gpt-6-luna"})
        self.assertEqual(self.result()["request"], {
            "max_tokens": 16000, "timeout_s": 300, "tries": 1, "retry_waits_s": [],
            "extra_body": {"reasoning": {"effort": "high"}},
        })

    def test_the_draws_settings_are_the_bots_own_and_not_copied(self):
        # Rulings 4 and 5 of 21 Dec 2026 live in the bot. The script holds no token limit and no
        # effort of its own, so a change there reaches the measurement with no edit here.
        source = SCRIPT.read_text(encoding="utf-8")
        for copied in ("16000", "16_000", '"high"', "'high'", "reasoning_request", "DRAW_EFFORT["):
            self.assertNotIn(copied, source)
        self.assertEqual(self.run_measure("--draws", "1"), 0)
        result = self.result()
        self.assertEqual(result["request"]["max_tokens"], bot_main.PARITY_DRAW_MAX_TOKENS)
        self.assertEqual(result["effort"], parity.DRAW_EFFORT[parity.DEFAULT_MODEL])
        self.assertEqual(result["request"]["extra_body"], parity.reasoning_request(result["effort"])["extra_body"])

        # With another limit and another effort in the bot, the measurement's request follows.
        @dataclasses.dataclass(frozen=True)
        class OtherSettings(parity.ParitySettings):
            effort: str = "medium"

        with mock.patch.object(bot_main, "PARITY_DRAW_MAX_TOKENS", 12345), mock.patch.object(
            parity, "ParitySettings", OtherSettings
        ):
            self.assertEqual(self.run_measure("--draws", "1", out="run/other.json", spend_log="run/other.jsonl"), 0)
        other = self.result("run/other.json")
        self.assertEqual((other["request"]["max_tokens"], other["effort"]), (12345, "medium"))
        self.assertEqual(other["request"]["extra_body"], {"reasoning": {"effort": "medium"}})
        sent = self.fake.of("draw")[-1]["kwargs"]
        self.assertEqual((sent["max_tokens"], sent["extra_body"]), (12345, {"reasoning": {"effort": "medium"}}))

    def test_the_booking_lines(self):
        self.assertEqual(self.run_measure("--draws", "3"), 0)
        lines = self.read_jsonl("run/spend.jsonl")
        self.assertEqual(len(lines), 9)
        for line in lines:
            self.assertEqual(
                (line["event"], line["run_mode"], line["dry_run"], line["purpose"], line["outcome"], line["daily_cap_usd"]),
                ("model_call", LABEL, True, "parity_forecaster", "ok", "5.00"),
            )
        result = self.result()
        for number, row in enumerate(result["draws"]):
            own = lines[3 * number: 3 * number + 3]
            self.assertEqual([line["model"] for line in own], [DRAW_KEY, PARSER_KEY, PARSER_KEY])
            self.assertEqual({(line["question_id"], line["post_id"]) for line in own}, {(row["question_id"], row["post_id"])})
            self.assertEqual(Decimal(row["booked_usd"]), total(own))
            self.assertEqual(row["draw_call_booked_usd"], own[0]["cap_basis_usd"])
            self.assertEqual(row["draw_call_cost_source"], "openrouter_reported")
            self.assertEqual(row["parser_calls"], 2)
            self.assertEqual(set(row), ROW_KEYS)
        self.assertEqual([(row["question_id"], row["post_id"]) for row in result["draws"]], [(990001, None), (6002, 602), (6001, 601)])
        self.assertEqual(Decimal(result["totals"]["booked_usd"]), total(lines))
        self.assertEqual(Decimal(result["totals"]["booked_under_label_usd"]), total(lines, run_mode=LABEL))
        self.assertEqual(result["booked_as"], {"run_mode": LABEL, "purpose": "parity_forecaster", "dry_run": True})

    def test_the_result_holds_the_gate_s_figures_for_the_report(self):
        # What the bot's gate works with for a live question, by the bot's own count: the question's cap,
        # and for each fixture the worst case of a draw (at the draws' token limit) and of today's single
        # forecast (at today's), which is the room kept before draws 4 and 5 (ruling 6 of 21 Dec 2026).
        self.assertEqual(self.run_measure("--draws", "1"), 0)
        result = self.result()
        self.assertEqual(
            result["gate"],
            {"question_cap_usd": "0.80", "high_value_question_cap_usd": "1.60", "draws_a_question": 5, "draws_needed": 3},
        )
        self.set_env(GLASS_EARTH_PARITY="true")
        live = self.make_bot(publish=False)
        inputs = measure.load_inputs()
        self.assertEqual([item["question_id"] for item in result["inputs"]], [990001, 6001, 6002])
        for item in result["inputs"]:
            question = inputs[item["question_id"]].question
            draw = live._forecast_worst(question, live.parity.model, bot_main.PARITY_DRAW_MAX_TOKENS)
            single = live._forecast_worst(question, bot_main.DEFAULT_FORECASTER, bot_main.FORECASTER_MAX_TOKENS)
            self.assertEqual((Decimal(item["worst_case_usd"]), Decimal(item["single_forecast_worst_case_usd"])), (draw, single))
            self.assertGreater(draw, single)
            self.assertGreater(single, Decimal("0.20"))

    def test_failure_kinds_tokens_and_seconds(self):
        self.fake.plan = {
            1: {"error": litellm.Timeout(message="SYNTHETIC timeout", model=DRAW_MODEL, llm_provider="openrouter"), "seconds": 300},
            2: {"error": litellm.APIError(status_code=502, message="SYNTHETIC bad gateway", llm_provider="openrouter", model=DRAW_MODEL)},
            # Cut at max_tokens before its final answer.
            3: {"answer": "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTH", "finish_reason": "length", "reasoning_tokens": 9000},
            # At max_tokens with its final answer: dropped all the same (ruling 5 of 21 Dec 2026).
            4: {"finish_reason": "length", "reasoning_tokens": 3210, "seconds": 42},
            5: {"answer": "Reference class and base rate: SYNTHETIC.\nNo final answer given."},
            6: {"answer": ""},
            7: {"reasoning_tokens": 1200, "seconds": 30},
            # It says it stopped by itself, and its output tokens reached the limit: dropped as well.
            8: {"reasoning_tokens": bot_main.PARITY_DRAW_MAX_TOKENS},
        }
        self.assertEqual(self.run_measure("--draws", "8"), 0, self.stdout)
        result = self.result()
        rows = result["draws"]
        self.assertEqual(
            [(row["outcome"], row["failure"], row["stage"], row["error_type"]) for row in rows],
            [
                ("failed", "timeout", "draw", "Timeout"),
                ("failed", "api_error", "draw", "APIError"),
                ("failed", "length", "draw", "CutOffAtLimit"),
                ("failed", "length", "draw", "CutOffAtLimit"),
                ("failed", "unparsed", "parser", rows[4]["error_type"]),
                ("failed", "unparsed", "draw", "NoAnswerText"),
                ("ok", None, None, None),
                ("failed", "length", "draw", "CutOffAtLimit"),
            ],
        )
        # What the reply shows (at_limit) and what the bot did with it (dropped): no reply, no answer.
        self.assertEqual([row["at_limit"] for row in rows], [None, None, True, True, False, False, False, True])
        self.assertEqual([row["dropped"] for row in rows], [False, False, True, True, False, False, False, True])
        self.assertEqual([row["fixture_id"] for row in rows], [990001, 6002, 6001, 6002, 990001, 6002, 6001, 6002])
        self.assertEqual([row["fixture_id"] for row in rows], [row["question_id"] for row in rows])
        rows, last = rows[:7], rows[7]
        self.assertEqual((last["finish_reason"], last["parser_calls"]), ("stop", 0))
        self.assertGreaterEqual(last["output_tokens"], bot_main.PARITY_DRAW_MAX_TOKENS)
        self.assertEqual([row["type"] for row in rows], ["binary", "multiple_choice"] * 3 + ["binary"])
        self.assertEqual([row["finish_reason"] for row in rows], [None, None, "length", "length", "stop", "stop", "stop"])
        self.assertEqual([row["reasoning_tokens"] for row in rows], [None, None, 9000, 3210, None, None, 1200])
        # A dropped draw's reply is not sent to the parsing.
        self.assertEqual([row["parser_calls"] for row in rows[2:4]], [0, 0])
        self.assertTrue(rows[5]["empty_answer"])
        self.assertEqual((rows[0]["seconds"], rows[0]["draw_call_seconds"]), (300.0, 300.0))
        self.assertEqual((rows[3]["draw_call_seconds"], rows[6]["draw_call_seconds"]), (42.0, 30.0))
        # A failed draw call is booked at its worst case, as the bot books one, and is a draw made.
        lines = self.read_jsonl("run/spend.jsonl")
        first = [line for line in lines if line["model"] == DRAW_KEY][0]
        self.assertEqual((first["outcome"], first["cost_usd"], first["cap_basis_usd"]), ("failed (Timeout)", "Unknown", first["worst_case_usd"]))
        self.assertEqual(rows[0]["booked_usd"], first["cap_basis_usd"])
        self.assertTrue(all(row["draw_call_made"] for row in rows))
        totals = result["totals"]
        self.assertEqual(totals["failures"], {"timeout": 1, "length": 3, "unparsed": 2, "api_error": 1, "other": 0})
        self.assertEqual((totals["ok"], totals["failed"], totals["failure_rate"]), (1, 7, 0.875))
        # No draw that hit the limit is read any more.
        self.assertEqual((totals["ended_at_limit"], totals["dropped_at_limit"], totals["ok_that_hit_max_tokens"]), (3, 3, 0))
        self.assertEqual(
            (totals["reasoning_tokens"], totals["reasoning_tokens_reported_by_draws"]),
            (13410 + bot_main.PARITY_DRAW_MAX_TOKENS, 4),
        )
        self.assertEqual(totals["by_type"]["binary"], {"made": 4, "ok": 1, "failed": 3})
        self.assertIn("failed (timeout at the draw, Timeout) in 300.0 s", self.stdout)

    def test_judge_names_refusals_and_errors_before_any_call(self):
        self.assertEqual(
            {key: measure.judge(ValueError("SYNTHETIC"), [])[key] for key in ("outcome", "failure", "stage")},
            {"outcome": "failed", "failure": "other", "stage": "before the call"},
        )
        for error, name in (
            (measure.MeasurementLimitReached("SYNTHETIC"), "measurement limit"),
            (ModelRested("SYNTHETIC"), "model rest"),
            (SpendCapReached("SYNTHETIC"), "daily cap"),
        ):
            row = measure.judge(error, [])
            self.assertEqual((row["outcome"], row["refused_by"], row["failure"]), ("refused", name, None))


class TheLimitsTest(MeasureTestCase):
    def test_the_rule_s_limits_are_in_code(self):
        self.assertEqual((measure.MAX_DRAWS, measure.MAX_USD, measure.LABEL), (20, Decimal("5.00"), LABEL))

    def test_limits_past_the_rule_are_refused_before_any_call(self):
        for number, args in enumerate(
            (
                ["--draws", "21"],
                ["--draws", "0"],
                ["--draws", "two"],
                ["--max-usd", "5.01"],
                ["--max-usd", "0"],
                ["--max-usd", "NaN"],
                ["--max-usd", "Infinity"],
                ["--max-usd", "five"],
            )
        ):
            with self.subTest(args=args):
                self.assertEqual(self.run_measure(*args, out=f"run/out{number}.json"), 2)
                self.assertIn("Refused to start", self.stdout)
                self.assertFalse(Path(f"run/out{number}.json").exists())
        self.assertEqual(self.fake.requests, [])
        self.assertFalse(Path("run/spend.jsonl").exists())

    def test_the_draw_limit_counts_every_run_under_the_label(self):
        write_log(
            [booked_line(day="2026-12-19", cost="0.05") for _ in range(18)]
            + [booked_line(day="2026-12-19", model=PARSER_KEY, cost="0.001") for _ in range(4)]
            # Another run's draws to the same model are not the measurement's.
            + [booked_line(run_mode="tournament", cost="0.05") for _ in range(5)]
        )
        self.assertEqual(self.run_measure(), 1)
        result = self.result()
        self.assertEqual((result["draws_under_label_before"], len(result["draws"])), (18, 2))
        self.assertEqual(result["stopped_by"], "draw limit")
        self.assertEqual(len(self.fake.of("draw")), 2)
        lines = self.read_jsonl("run/spend.jsonl")
        self.assertEqual(sum(1 for line in lines if line["run_mode"] == LABEL and line["model"] == DRAW_KEY), 20)
        self.assertIn(f"Stopped before draw 3: 20 draws are booked under {LABEL}, the limit is 20.", self.stdout)

    def test_the_first_measurement_s_lines_count_toward_neither_limit(self):
        # (rule) Ruling 7 of 21 Dec 2026 gives the second measurement 20 draws and US$5.00 of its own.
        # The first booked 20 draws and US$2.9721 (m) on 20 Dec under its own label, in the same log.
        self.assertEqual((measure.LABEL, measure.FIRST_LABEL), ("parity_measure_2", "parity_measure"))
        write_log(
            [booked_line(day="2026-12-19", run_mode=FIRST_LABEL, cost="0.1482") for _ in range(20)]
            + [booked_line(day="2026-12-19", run_mode=FIRST_LABEL, model=PARSER_KEY, cost="0.0002") for _ in range(40)]
        )
        totals = measure.label_totals(Path("run/spend.jsonl"), DRAW_KEY)
        self.assertEqual((totals.draws, totals.booked, totals.unreadable), (0, Decimal("0"), 0))
        self.assertEqual(self.run_measure(), 0, self.stdout)
        result = self.result()
        self.assertEqual((result["draws_under_label_before"], result["booked_under_label_before_usd"]), (0, "0"))
        self.assertEqual((result["totals"]["draws_made"], result["stopped_by"]), (20, None))
        self.assertEqual((result["label"], result["first_measurement_label"]), (LABEL, FIRST_LABEL))
        lines = self.read_jsonl("run/spend.jsonl")
        self.assertEqual(Counter(line["run_mode"] for line in lines), {FIRST_LABEL: 60, LABEL: 60})
        # A second run of the second measurement counts the first run's twenty: it makes no call.
        self.assertEqual(self.run_measure(out="run/again.json"), 1)
        self.assertEqual((self.result("run/again.json")["stopped_by"], len(self.fake.of("draw"))), ("draw limit", 20))

    def test_the_money_stop_before_each_draw(self):
        # One earlier draw booked US$4.30 the day before: the limit counts every day.
        write_log([booked_line(day="2026-12-19", cost="4.30")])
        self.fake.plan = {number: {"cost": "0.2000"} for number in range(1, 21)}
        self.fake.parse_cost = "0.0010"
        self.assertEqual(self.run_measure(), 1)
        result = self.result()
        self.assertEqual(result["stopped_by"], "money limit")
        rows = result["draws"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertLessEqual(Decimal(row["booked_under_label_before_usd"]) + Decimal(row["worst_case_usd"]), Decimal("5.00"))
        booked = total(self.read_jsonl("run/spend.jsonl"), run_mode=LABEL)
        self.assertEqual(booked, Decimal("4.30") + 2 * (Decimal("0.2000") + 2 * Decimal("0.0010")))
        next_worst = Decimal(next(item["worst_case_usd"] for item in result["inputs"] if item["question_id"] == 6001))
        self.assertGreater(booked + next_worst, Decimal("5.00"))
        self.assertLessEqual(booked, Decimal("5.00"))
        self.assertEqual(Decimal(result["totals"]["booked_under_label_usd"]), booked)
        self.assertIn("would pass US$5.0000", self.stdout)
        self.assertEqual(len(self.fake.of("draw")), 2)

    def test_no_draw_starts_if_booked_in_flight_and_its_worst_case_would_pass_the_limit(self):
        totals = measure.LabelTotals(draws=3, booked=Decimal("4.00"), unreadable=0)
        limit = Decimal("5.00")
        # Booked 4.00: a draw of worst case 0.40 may start with 0.60 in flight, and not with a cent more.
        self.assertIsNone(measure.stop_before(totals, Decimal("0.60"), Decimal("0.40"), limit))
        self.assertEqual(measure.stop_before(totals, Decimal("0.61"), Decimal("0.40"), limit), "money limit")
        self.assertEqual(measure.stop_before(totals, Decimal("0"), Decimal("1.01"), limit), "money limit")
        self.assertIsNone(measure.stop_before(totals, Decimal("0"), Decimal("1.00"), limit))
        twenty = measure.LabelTotals(draws=20, booked=Decimal("1.00"), unreadable=0)
        self.assertEqual(measure.stop_before(twenty, Decimal("0"), Decimal("0.40"), limit), "draw limit")
        broken = measure.LabelTotals(draws=0, booked=Decimal("0"), unreadable=1)
        self.assertEqual(measure.stop_before(broken, Decimal("0"), Decimal("0.40"), limit), "unreadable spend log")

    def test_the_money_stop_counts_what_is_in_flight(self):
        # During draw 1 a call of US$4.70 at its worst case starts and stays in flight. Almost nothing
        # is booked, yet draw 2 does not start: 4.70 in flight and its own worst case would pass US$5.00.
        meters: list[Any] = []
        held: list[Any] = []
        real = measure.MeasureMeter

        def capture(**given: Any) -> Any:
            meters.append(real(**given))
            return meters[-1]

        def during() -> None:
            if not held and len(self.fake.of("parse")) == 2:
                held.append(meters[0].reserve_call(Decimal("4.70"), DRAW_MODEL, "parity_forecaster"))

        self.fake.during = during
        with mock.patch.object(measure, "MeasureMeter", capture):
            self.assertEqual(self.run_measure(), 1)
        self.assertEqual(len(held), 1)
        result = self.result()
        self.assertEqual((result["stopped_by"], len(result["draws"]), result["draws"][0]["outcome"]), ("money limit", 1, "ok"))
        self.assertEqual(len(self.fake.of("draw")), 1)
        booked = total(self.read_jsonl("run/spend.jsonl"), run_mode=LABEL)
        worst = Decimal(next(item["worst_case_usd"] for item in result["inputs"] if item["question_id"] == 6002))
        self.assertLess(booked + worst, Decimal("5.00"))
        self.assertGreater(booked + Decimal("4.70") + worst, Decimal("5.00"))
        self.assertIn(f"Stopped before draw 2: US${booked:.4f} booked under {LABEL}, US$4.7000 in flight and this", self.stdout)
        self.assertIn("would pass US$5.0000", self.stdout)
        # No refusal was needed: the draw never reached the meter.
        self.assertEqual([line["event"] for line in self.read_jsonl("run/spend.jsonl")], ["model_call"] * 3)
        meters[0].settle_failed(held[0], "SyntheticError")

    def test_a_lower_limit_counts_what_earlier_runs_booked(self):
        write_log([booked_line(day="2026-12-19", cost="0.90")])
        self.assertEqual(self.run_measure("--max-usd", "1.00"), 1)
        result = self.result()
        self.assertEqual((result["stopped_by"], result["draws"], result["limits"]["usd"]), ("money limit", [], "1.00"))
        self.assertEqual(self.fake.requests, [])

    def test_the_meter_refuses_any_call_past_the_limit(self):
        write_log([booked_line(day="2026-12-19", cost="4.95")])
        meter = self.meter()
        self.assertEqual(meter.ensure_affordable(Decimal("0.05"), DRAW_MODEL, "parity_forecaster"), spend.ZERO)
        with self.assertRaises(measure.MeasurementLimitReached):
            meter.ensure_affordable(Decimal("0.06"), DRAW_MODEL, "parity_forecaster")
        refused = self.read_jsonl("run/spend.jsonl")[-1]
        self.assertEqual(
            (refused["event"], refused["run_mode"], refused["purpose"], refused["worst_case_usd"], refused["cap_basis_usd"]),
            ("call_refused", LABEL, "parity_forecaster", "0.06", "0"),
        )
        # What is in flight counts too.
        reservation = meter.reserve_call(Decimal("0.04"), DRAW_MODEL, "parity_forecaster")
        with self.assertRaises(measure.MeasurementLimitReached):
            meter.ensure_affordable(Decimal("0.02"), "openrouter/openai/gpt-6-luna", "parity_forecaster")
        meter.settle_failed(reservation, "SyntheticError")

    def test_the_meter_s_daily_cap_is_the_limit_and_counts_every_run_of_the_day(self):
        write_log([booked_line(run_mode="tournament", cost="3.00")])
        meter = self.meter()
        self.assertEqual(meter.ensure_affordable(Decimal("1.99"), DRAW_MODEL, "parity_forecaster"), spend.ZERO)
        with self.assertRaises(SpendCapReached) as caught:
            meter.ensure_affordable(Decimal("2.01"), DRAW_MODEL, "parity_forecaster")
        self.assertNotIsInstance(caught.exception, measure.MeasurementLimitReached)

    def test_a_spend_log_that_cannot_be_read_stops_every_call(self):
        write_log([booked_line(day="2026-12-19", cost="0.10")])
        with open("run/spend.jsonl", "a", encoding="utf-8") as file:
            file.write('{"utc_day": "2026-12-20", "run_mode"\n')
        self.assertEqual(self.run_measure(), 2)
        self.assertIn("cannot be read", self.stdout)
        self.assertEqual(self.fake.requests, [])
        with self.assertRaises(measure.MeasurementLimitReached):
            self.meter().ensure_affordable(Decimal("0.01"), DRAW_MODEL, "parity_forecaster")

    def test_a_line_that_cannot_be_read_stops_the_run_before_the_next_draw(self):
        def during() -> None:
            # While the last parsing of draw 1 runs, something writes a line no one can read.
            if len(self.fake.of("parse")) == 2:
                with open("run/spend.jsonl", "a", encoding="utf-8") as file:
                    file.write("SYNTHETIC broken line\n")

        self.fake.during = during
        self.assertEqual(self.run_measure("--draws", "3"), 1)
        result = self.result()
        self.assertEqual((result["stopped_by"], len(result["draws"])), ("unreadable spend log", 1))
        self.assertEqual(result["draws"][0]["outcome"], "ok")
        self.assertEqual(len(self.fake.of("draw")), 1)

    def test_the_draws_rest_apart_from_the_live_single_call(self):
        recent = (NOW - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Failed draws booked US$1.26 today, a quarter of the US$5.00 cap and more: the draws are rested.
        write_log([booked_line(cost="0.21", outcome="failed (Timeout)", at=recent) for _ in range(6)])
        self.assertEqual(self.run_measure(), 1)
        result = self.result()
        self.assertEqual(result["stopped_by"], "model rest")
        self.assertEqual((result["draws"][0]["outcome"], result["draws"][0]["refused_by"]), ("refused", "model rest"))
        self.assertFalse(result["draws"][0]["draw_call_made"])
        self.assertEqual(self.fake.requests, [])
        rested = [line for line in self.read_jsonl("run/spend.jsonl") if line["event"] == "call_rested"]
        self.assertEqual([(line["purpose"], line["model"], line["run_mode"]) for line in rested], [("parity_forecaster", DRAW_KEY, LABEL)])
        self.assertEqual(result["rested_as"], f"{DRAW_KEY} (parity_forecaster)")
        # The same failures of the live single call leave the draws free.
        write_log(
            [booked_line(run_mode="tournament", purpose="forecaster", cost="0.21", outcome="failed (Timeout)", at=recent) for _ in range(6)],
            path="other/spend.jsonl",
        )
        self.assertEqual(self.run_measure("--draws", "2", out="other/out.json", spend_log="other/spend.jsonl"), 0)
        self.assertEqual(self.result("other/out.json")["totals"]["ok"], 2)


class TheGuardsTest(MeasureTestCase):
    def test_the_key_comes_from_the_env_file_alone_and_is_never_shown(self):
        env_file = self.env_file(
            f"OPENROUTER_API_KEY={FAKE_KEY}\nMETACULUS_TOKEN=SYNTHETIC-other-token\nSYNTHETIC_OTHER_NAME=1\n"
        )
        library = logging.getLogger("synthetic.library")
        handler = _CurrentStderr()
        library.addHandler(handler)
        library.propagate = False
        self.addCleanup(library.removeHandler, handler)
        self.addCleanup(setattr, library, "propagate", True)
        seen: list[tuple[Any, ...]] = []

        def during() -> None:
            seen.append((os.environ.get("OPENROUTER_API_KEY"), os.environ.get("METACULUS_TOKEN"), "SYNTHETIC_OTHER_NAME" in os.environ))
            # A library that shows the key on the console.
            print(f"SYNTHETIC library line {FAKE_KEY}")
            library.warning("SYNTHETIC library warning %s", FAKE_KEY)
            # A library's line made on the parity path is a fixed sentence (main.py, ruling 10); one made off
            # it is written as made, and the key in it is withheld.
            outside = booked_as.set(None)
            try:
                library.warning("SYNTHETIC library warning off the parity path %s", FAKE_KEY)
            finally:
                booked_as.reset(outside)

        self.fake.during = during
        # A provider error that echoes the key.
        self.fake.plan = {2: {"error": RuntimeError(f"SYNTHETIC provider error {FAKE_KEY}")}}
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertEqual(self.run_measure("--paid", "--env-file", str(env_file), "--draws", "3"), 0, self.stdout)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {(FAKE_KEY, FAKE_TOKEN, False)})
        self.assertNotIn(FAKE_KEY, self.stdout + self.stderr)
        self.assertIn(measure.WITHHELD, self.stdout)
        self.assertIn(measure.WITHHELD, self.stderr)
        self.assertIn(bot_main.PARITY_LIBRARY_LINE.format(name="synthetic.library"), self.stderr)
        self.assertIn(f"SYNTHETIC library warning off the parity path {measure.WITHHELD}", self.stderr)
        files = [path for path in Path.cwd().rglob("*") if path.is_file()]
        self.assertTrue(files)
        for path in files:
            self.assertNotIn(FAKE_KEY.encode(), path.read_bytes(), path.name)
        # Taken away after the run, and nothing else was loaded.
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertEqual(os.environ["METACULUS_TOKEN"], FAKE_TOKEN)
        self.assertNotIn("SYNTHETIC_OTHER_NAME", os.environ)
        result = self.result()
        self.assertTrue(result["paid"])
        self.assertEqual([row["failure"] for row in result["draws"]], [None, "api_error", None])

    def test_an_error_in_the_run_is_said_without_the_key_and_the_results_are_kept(self):
        env_file = self.env_file(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
        real = measure.draw_worst_case
        calls = {"n": 0}

        def worst_case(bot: Any, question: Any) -> Decimal:
            # Three for the inputs, two for draws 1 and 2, then the check before draw 3 breaks.
            calls["n"] += 1
            if calls["n"] == 6:
                raise RuntimeError(f"SYNTHETIC unexpected error {FAKE_KEY}")
            return real(bot, question)

        with mock.patch.object(measure, "draw_worst_case", side_effect=worst_case):
            self.assertEqual(self.run_measure("--paid", "--env-file", str(env_file), "--draws", "4"), 1)
        result = self.result()
        self.assertEqual((result["stopped_by"], len(result["draws"]), result["totals"]["ok"]), ("error", 2, 2))
        self.assertIn("RuntimeError: SYNTHETIC unexpected error [key withheld]", self.stderr)
        self.assertNotIn(FAKE_KEY, self.stdout + self.stderr)
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)

    def test_paid_needs_an_env_file_holding_the_key(self):
        self.assertEqual(self.run_measure("--paid"), 2)
        self.assertIn("--paid needs --env-file", self.stdout)
        env_file = self.env_file(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
        with mock.patch.object(measure.dotenv, "dotenv_values", side_effect=AssertionError("read")) as reader:
            self.assertEqual(self.run_measure("--env-file", str(env_file)), 2)
        reader.assert_not_called()
        self.assertIn("--env-file goes with --paid only", self.stdout)
        no_key = self.env_file("SYNTHETIC_OTHER_NAME=1\nOPENROUTER_API_KEY=\n")
        self.assertEqual(self.run_measure("--paid", "--env-file", str(no_key)), 2)
        self.assertIn("holds no OPENROUTER_API_KEY", self.stdout)
        self.assertEqual(self.run_measure("--paid", "--env-file", str(Path(no_key.parent, "missing.env"))), 2)
        self.assertNotIn("SYNTHETIC_OTHER_NAME", os.environ)
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertEqual(self.fake.requests, [])
        self.assertFalse(Path("run").exists())

    def test_every_checkout_of_a_clone_books_paid_runs_in_its_main_checkout(self):
        # A SYNTHETIC clone with a second worktree, as the bot has one per branch: a paid run from either
        # books in forecasts/dry_run/spend.jsonl of the main checkout, so the limits count both.
        # git runs with no global or system settings, and never above the test's folder.
        settings = Path("synthetic.gitconfig").resolve()
        settings.write_text("", encoding="utf-8")
        env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=str(settings), GIT_CONFIG_NOSYSTEM="1", GIT_CEILING_DIRECTORIES=str(Path.cwd()))

        def git(*args: str) -> None:
            subprocess.run(["git", *args], check=True, capture_output=True, env=env, timeout=60)

        main_checkout = Path("clone").resolve()
        git("init", "-q", str(main_checkout))
        identity = ("-c", "user.name=SYNTHETIC", "-c", "user.email=synthetic@example.invalid")
        git("-C", str(main_checkout), *identity, "commit", "-q", "--allow-empty", "-m", "SYNTHETIC")
        worktree = Path("clone-synthetic-branch").resolve()
        git("-C", str(main_checkout), "worktree", "add", "-q", "-b", "synthetic", str(worktree))
        outside = Path("not-a-clone").resolve()
        outside.mkdir()
        with mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": str(Path.cwd())}):
            self.assertEqual(PAID_SPEND_LOG(main_checkout), (main_checkout / "forecasts" / "dry_run" / "spend.jsonl").resolve())
            self.assertEqual(PAID_SPEND_LOG(worktree), PAID_SPEND_LOG(main_checkout))
            # Where git cannot say, a paid run does not start.
            with self.assertRaisesRegex(measure.StartRefused, "git cannot say"):
                PAID_SPEND_LOG(outside)

    def test_the_paid_spend_log_is_where_a_local_bot_run_books(self):
        self.assertEqual(spend.spend_log_paths(github_actions=False)[0], Path("forecasts/dry_run/spend.jsonl"))
        env_file = self.env_file(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
        with mock.patch.object(measure.dotenv, "dotenv_values", side_effect=AssertionError("read")):
            settings = measure.check(measure.parse_args(["--paid", "--env-file", str(env_file), "--out", "run/out.json"]))
            # Naming the paid log itself is no other log.
            named = measure.check(
                measure.parse_args(["--paid", "--env-file", str(env_file), "--out", "run/out.json", "--spend-log", PAID_LOG])
            )
        self.assertEqual(settings.spend_log, measure.paid_spend_log())
        self.assertEqual(named.spend_log, settings.spend_log)
        self.assertEqual((settings.draws, settings.limit), (20, Decimal("5.00")))

    def test_a_paid_run_with_another_spend_log_is_refused_before_any_call(self):
        # The limits count one log, so a paid run books in one log only (measure.paid_spend_log). Twenty
        # draws are booked there already: a paid run with a new log would start again from zero.
        write_log([booked_line(cost="0.05") for _ in range(20)], PAID_LOG)
        env_file = self.env_file(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
        with mock.patch.object(measure.dotenv, "dotenv_values", side_effect=AssertionError("read")) as reader:
            code = self.run_measure("--paid", "--env-file", str(env_file), out="other/out.json", spend_log="other/spend.jsonl")
        self.assertEqual(code, 2, self.stdout)
        self.assertIn("Refused to start: a paid run books in ", self.stdout)
        self.assertIn("give no --spend-log", self.stdout)
        reader.assert_not_called()
        self.assertEqual(self.fake.requests, [])
        self.assertFalse(Path("other").exists())
        # The same paid run on the paid log stops before its first draw: the twenty are booked there.
        self.assertEqual(self.run_measure("--paid", "--env-file", str(env_file), out="other/out.json", spend_log=None), 1)
        self.assertEqual((self.result("other/out.json")["stopped_by"], self.fake.requests), ("draw limit", []))

    def test_an_existing_out_or_fake_spend_log_is_refused(self):
        Path("run").mkdir()
        Path("run/out.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.run_measure(), 2)
        self.assertEqual(Path("run/out.json").read_text(encoding="utf-8"), "{}")
        Path("run/new.spend.jsonl").write_text("", encoding="utf-8")
        self.assertEqual(self.run_measure(out="run/new.json", spend_log=None), 2)
        self.assertIn("give a new --out or a --spend-log", self.stdout)
        self.assertEqual(self.fake.requests, [])

    def test_a_run_on_fakes_given_the_paid_spend_log_is_refused_before_any_call(self):
        # Made-up draws booked there would count toward the 20 draws and the US$5.00 of every paid run.
        write_log([booked_line(cost="0.05")], PAID_LOG)
        before = Path(PAID_LOG).read_bytes()
        self.assertEqual(self.run_measure("--draws", "1", spend_log=PAID_LOG), 2)
        self.assertIn("is the spend log of paid runs", self.stdout)
        self.assertEqual((self.fake.requests, Path(PAID_LOG).read_bytes()), ([], before))
        self.assertFalse(Path("run").exists())
        # Where git cannot say which log is the paid one, no paid run can book in it: a run on fakes goes on.
        with mock.patch.object(measure, "paid_spend_log", side_effect=measure.StartRefused("SYNTHETIC")):
            self.assertEqual(self.run_measure("--draws", "1"), 0, self.stdout)

    def test_nothing_is_posted(self):
        refused: list[str] = []
        lookups: list[Any] = []

        def lookup(host: Any, *args: Any, **kwargs: Any) -> Any:
            # Stands for the system's lookup, so this test never asks a name server.
            lookups.append(host)
            raise OSError("SYNTHETIC: no lookup in this test")

        def during() -> None:
            try:
                socket.getaddrinfo("www.metaculus.com", 443)
            except measure.MetaculusRefused:
                refused.append("www.metaculus.com")

        self.fake.during = during
        with mock.patch.object(socket, "getaddrinfo", lookup):
            self.assertEqual(self.run_measure("--draws", "2"), 0)
            self.assertIs(socket.getaddrinfo, lookup)
        self.assertEqual(lookups, [])
        self.assertTrue(self.fake.requests)
        self.assertEqual(len(refused), len(self.fake.requests))
        self.assertEqual((self.metaculus.gets, self.metaculus.posts), ([], []))
        written = sorted(path.relative_to(Path.cwd()).as_posix() for path in Path.cwd().rglob("*") if path.is_file())
        self.assertEqual(written, ["run/out.json", "run/spend.jsonl"])
        bot = measure.build_bot(self.meter(), self.now, Path("run/alerts.jsonl"))
        self.assertIsInstance(bot.metaculus_client, measure.NoMetaculus)
        self.assertFalse(bot.publish_reports_to_metaculus)
        for name in ("post_question_prediction", "get_all_open_questions_from_tournament", "get_question_by_url"):
            with self.assertRaises(measure.MetaculusRefused):
                getattr(bot.metaculus_client, name)

    def test_no_forecast_value_is_kept_or_shown(self):
        def answer(prompt: str) -> str:
            head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
            if "Option_A" not in prompt:
                return head + "Probability: 37.37%"
            options = re.findall(r"'([^']+)'", support._between(prompt, "The options are: [", "]"))
            return head + "\n".join(f"{name}: {share}%" for name, share in zip(options, ("41.41", "37.37", "21.22")))

        self.fake.plan = {number: {"answer": answer} for number in range(1, 5)}
        self.assertEqual(self.run_measure("--draws", "4"), 0, self.stdout)
        result = self.result()
        self.assertEqual(result["totals"]["ok"], 4)
        for row in result["draws"]:
            self.assertEqual(set(row), ROW_KEYS)
        text = Path("run/out.json").read_text(encoding="utf-8") + Path("run/spend.jsonl").read_text(encoding="utf-8")
        text += self.stdout + self.stderr
        for value in ("37.37", "0.3737", "41.41", "0.4141", "21.22", "0.2122"):
            self.assertNotIn(value, text)

    def test_a_draw_whose_parsing_fails_shows_its_value_on_no_console_line(self):
        # The library logs a reply it could not parse whole; on the parity path main.py makes that line a
        # fixed sentence (ruling 10, the check's finding 4 of 21 Dec).
        head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
        self.fake.plan = {1: {"answer": head + "Probability: about 46.81%"}}
        self.assertEqual(self.run_measure("--draws", "2"), 0, self.stdout)
        rows = self.result()["draws"]
        self.assertEqual((rows[0]["outcome"], rows[0]["failure"], rows[1]["outcome"]), ("failed", "unparsed", "ok"), rows[0])
        self.assertIn("on a parity call, not shown", self.stdout + self.stderr)
        for value in ("46.81", "4681", "0.4681"):
            self.assertNotIn(value, self.stdout + self.stderr + Path("run/out.json").read_text(encoding="utf-8"))

    def test_the_import_guards_come_before_litellm(self):
        guard = (
            "import os, socket, sys\n"
            "def refuse(*args, **kwargs):\n"
            "    raise OSError('SYNTHETIC: no network in this test')\n"
            "real_connect = socket.socket.connect\n"
            "def loopback_only(self, address):\n"
            "    # asyncio on Windows connects a socket pair over loopback; nothing else.\n"
            "    host = address[0] if isinstance(address, tuple) and address else address\n"
            "    if host not in ('127.0.0.1', '::1', 'localhost'):\n"
            "        refuse()\n"
            "    return real_connect(self, address)\n"
            "socket.socket.connect = loopback_only\n"
            "socket.create_connection = refuse\n"
            "socket.getaddrinfo = refuse\n"
            "import dotenv, dotenv.main\n"
            "def no_dotenv(*args, **kwargs):\n"
            "    os._exit(4)\n"
            "dotenv.load_dotenv = no_dotenv\n"
            "dotenv.main.load_dotenv = no_dotenv\n"
            "class Guard:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'litellm' and not (\n"
            "            os.environ.get('LITELLM_MODE') == 'PRODUCTION'\n"
            "            and os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP') == 'True'\n"
            "            and os.environ.get('GLASS_EARTH_SKIP_DOTENV') == '1'\n"
            "        ):\n"
            "            os._exit(3)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Guard())\n"
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('parity_measure', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['parity_measure'] = module\n"
            "spec.loader.exec_module(module)\n"
            "assert 'litellm' in sys.modules and 'main' in sys.modules\n"
            "assert 'OPENROUTER_API_KEY' not in os.environ\n"
            "print('guards held')\n"
        )
        unset = {"LITELLM_MODE", "LITELLM_LOCAL_MODEL_COST_MAP", "GLASS_EARTH_SKIP_DOTENV", "OPENROUTER_API_KEY", "METACULUS_TOKEN"}
        env = {name: value for name, value in os.environ.items() if name not in unset}
        done = subprocess.run(
            [sys.executable, "-I", "-c", guard, str(SCRIPT)],
            cwd=Path.cwd(),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        self.assertIn("guards held", done.stdout)
