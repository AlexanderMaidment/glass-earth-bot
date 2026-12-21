"""
Fakes for the parity tests (parity.py). ParityModels stands in front of
SyntheticModels: it tells a parity draw from today's forecast by the
reasoning setting in the request, keeps every request with its keyword
arguments, and lets a test script each draw's answer, cost and duration.
Nothing here reaches a network or a real clock: durations are slept on the
test's virtual loop (virtual_time.py).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import forecasting_tools.ai_models.general_llm as general_llm
from forecasting_tools import BinaryQuestion, DiscreteQuestion, MultipleChoiceQuestion, NumericQuestion
from litellm.types.utils import Message

import parity
from support import OfflineTestCase, SyntheticModels, _between, prompt_text
from virtual_time import VirtualTimeLoop, run_virtual

NOW = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
TODAY = "2026-12-21"
FAR = datetime(2099, 1, 1, tzinfo=timezone.utc)
COST_HEADER = "llm_provider-x-litellm-response-cost"
OPTIONS = ["SYNTHETIC Amberflow", "SYNTHETIC Brightwater", "SYNTHETIC Coldbrook"]
UNREADABLE = "SYNTHETIC answer with no final line."

# The kind of the call being answered and its number among calls of its kind.
_call: ContextVar[tuple[str, int]] = ContextVar("parity_fake_call", default=("", 0))


def binary(n: int, *, slug: str = "minibench") -> BinaryQuestion:
    q = BinaryQuestion(
        question_text=f"SYNTHETIC: Will made-up event number {n} happen?",
        id_of_post=9000 + n,
        id_of_question=90000 + n,
        page_url=f"https://www.metaculus.com/questions/{9000 + n}/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=[slug],
        close_time=FAR + timedelta(minutes=n),
    )
    q.already_forecasted = False
    return q


def choice(n: int, *, slug: str = "minibench", options: list[str] | None = None) -> MultipleChoiceQuestion:
    q = MultipleChoiceQuestion(
        question_text=f"SYNTHETIC: Which made-up river number {n} floods first?",
        id_of_post=9500 + n,
        id_of_question=95000 + n,
        page_url=f"https://www.metaculus.com/questions/{9500 + n}/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=[slug],
        options=list(options or OPTIONS),
        close_time=FAR + timedelta(minutes=n),
    )
    q.already_forecasted = False
    return q


def numeric_q(n: int, *, slug: str = "minibench", **fields: Any) -> NumericQuestion:
    """A numeric question on 0 to 100, both bounds open; `fields` changes any of it."""
    return _ranged(NumericQuestion, n, 9700, slug, dict(cdf_size=201), fields)


def discrete_q(n: int, *, outcomes: int = 11, slug: str = "minibench", **fields: Any) -> DiscreteQuestion:
    """A discrete question whose outcomes are 0, 1, 2 and so on, both bounds closed; `fields` changes any of it."""
    shape = dict(
        lower_bound=-0.5, upper_bound=outcomes - 0.5, open_lower_bound=False, open_upper_bound=False,
        cdf_size=outcomes + 1, unit_of_measure="storms",
    )
    return _ranged(DiscreteQuestion, n, 9800, slug, shape, fields)


def _ranged(kind: Any, n: int, first_post: int, slug: str, shape: dict[str, Any], fields: dict[str, Any]) -> Any:
    values = dict(
        question_text=f"SYNTHETIC: How high will made-up gauge number {n} read?",
        id_of_post=first_post + n,
        id_of_question=first_post * 10 + n,
        page_url=f"https://www.metaculus.com/questions/{first_post + n}/",
        background_info="SYNTHETIC background.",
        resolution_criteria="SYNTHETIC criteria.",
        fine_print="SYNTHETIC fine print.",
        tournament_slugs=[slug],
        close_time=FAR + timedelta(minutes=n),
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        zero_point=None,
        unit_of_measure="points",
    )
    q = kind(**{**values, **shape, **fields})
    q.already_forecasted = False
    return q


def is_p2_prompt(prompt: str) -> bool:
    """P2's prompt, or its re-ask, which repeats it (the markers of tests/p2_mix.py, MixAnswers)."""
    return "Percentile 99:" in prompt or "Give one probability for each outcome below" in prompt


def p2_answer(prompt: str, shift: float = 0.0) -> str:
    """
    A SYNTHETIC answer P2 can use, in the lines its prompt asks for, for a range from 0 up whose top the
    prompt states: a middle that moves by `shift` (a share of the range), and 2% beyond each open bound.
    """
    asked = [line.strip() for line in prompt.split("as a percent such as 3%:", 1)[1].split('"')[1].splitlines()]
    out = ["Reference class and base rate: SYNTHETIC."]
    levels = [line for line in asked if re.fullmatch(r"Percentile \d+: XX", line)]
    if levels:
        low, high = SyntheticModels.bounds_in(prompt)
        out.append(f"Unit: {_between(prompt, 'Units for answer: ', chr(10)).strip()}")
        for line in levels:
            p = int(line.split()[1].rstrip(":"))
            out.append(f"Percentile {p}: {round(low + (0.15 + 0.6 * p / 100 + shift) * (high - low), 4)}")
        out += [line.replace("XX%", "0.5%") for line in asked if line.startswith("Probability ")]
        return "\n".join(out)
    outcomes = [line for line in asked if re.fullmatch(r"-?[\d.]+: XX%", line)]
    beyond = [line for line in asked if line.startswith(("Below ", "Above "))]
    middle = (0.5 + shift) * (len(outcomes) - 1)
    weights = [1 / (1 + abs(i - middle)) for i in range(len(outcomes))]
    whole = (100 - 2 * len(beyond)) / sum(weights)
    out += [line.replace("XX%", "2%") for line in beyond if line.startswith("Below ")]
    out += [line.replace("XX%", f"{w * whole:.6f}%") for line, w in zip(outcomes, weights)]
    out += [line.replace("XX%", "2%") for line in beyond if line.startswith("Above ")]
    return "\n".join(out)


def yes(percent: float) -> str:
    return f"Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\nProbability: {percent}%"


def shares(*percents: float, options: list[str] | None = None) -> str:
    lines = "\n".join(f"{name}: {p}%" for name, p in zip(options or OPTIONS, percents))
    return f"Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n{lines}"


def history_lines(day: str, questions: int, cost: str = "0.13", *, first_id: int = 1000, **fields: Any) -> list[dict]:
    """Spend lines of `questions` questions forecast on one UTC day, each costing `cost` on today's path."""
    lines = []
    for n in range(questions):
        lines.append(
            {
                "event": "model_call", "utc_day": day, "run_mode": "tournament", "dry_run": False,
                "question_id": first_id + n, "purpose": "forecaster", "cost_usd": cost, "cap_basis_usd": cost,
                "synthetic_history": True,
                **fields,
            }
        )
    return lines


def write_history(lines: list[dict], path: str = "forecasts/spend.jsonl") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as out:
        for line in lines:
            out.write(json.dumps(line) + "\n")


class ParityModels:
    def __init__(self, models: SyntheticModels) -> None:
        self.models = models
        self.inner = models.acompletion
        self.requests: list[dict[str, Any]] = []
        self.counts: Counter = Counter()
        # By a draw's number among the draw calls (1 is the first made): its
        # answer text, or an exception its call raises.
        self.draw_answers: dict[int, Any] = {}
        self.single_answer: str | None = None
        # How a reply ends, by a draw's number, and for every call of today's
        # forecast (ruling 5 of 21 Dec 2026). Keys, each optional:
        # finish_reason ("stop" unless given), output_tokens (the tokens the
        # reply says it wrote), reasoning (the reply then has no answer text
        # at all, and this text as its reasoning).
        self.draw_endings: dict[int, dict[str, Any]] = {}
        self.single_ending: dict[str, Any] = {}
        # By kind (research, summary, parser, draw, forecast): the cost each
        # call reports in US dollars, and the seconds it takes.
        self.costs: dict[str, str] = {}
        self.seconds: dict[str, float] = {}
        # By a draw's number: the cost its own call reports, in place of the
        # cost of its kind.
        self.draw_costs: dict[int, str] = {}
        self.running = 0
        self.most_draws_at_once = 0
        models.forecast_answer = self._forecast_answer

    @staticmethod
    def kind_of(prompt: str, kwargs: dict[str, Any]) -> str:
        if "You are an assistant to a superforecaster" in prompt:
            return "research"
        if "Please summarize the following research" in prompt:
            return "summary"
        if "You are a data analyst helping to convert text into structured data" in prompt:
            return "parser"
        return "draw" if "extra_body" in kwargs else "forecast"

    async def acompletion(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        prompt = prompt_text(messages)
        kind = self.kind_of(prompt, kwargs)
        self.counts[kind] += 1
        number = self.counts[kind]
        self.requests.append({"kind": kind, "n": number, "model": kwargs.get("model"), "kwargs": dict(kwargs), "prompt": prompt})
        _call.set((kind, number))
        if kind == "draw":
            self.running += 1
            self.most_draws_at_once = max(self.most_draws_at_once, self.running)
        try:
            if self.seconds.get(kind):
                await asyncio.sleep(self.seconds[kind])
            if kind == "draw" and isinstance(self.draw_answers.get(number), BaseException):
                raise self.draw_answers[number]
            response = await self.inner(messages, **kwargs)
        finally:
            if kind == "draw":
                self.running -= 1
        cost = self.draw_costs.get(number) if kind == "draw" else None
        cost = cost if cost is not None else self.costs.get(kind)
        if cost is not None:
            response._hidden_params = {"additional_headers": {COST_HEADER: float(cost)}}
        ending = self.draw_endings.get(number) if kind == "draw" else self.single_ending if kind == "forecast" else None
        if ending:
            self._end(response, ending)
        return response

    @staticmethod
    def _end(response: Any, ending: dict[str, Any]) -> None:
        reply = response.choices[0]
        if "finish_reason" in ending:
            reply.finish_reason = ending["finish_reason"]
        if "output_tokens" in ending:
            response.usage.completion_tokens = ending["output_tokens"]
            response.usage.total_tokens = response.usage.prompt_tokens + ending["output_tokens"]
        if "reasoning" in ending:
            reply.message = Message(content=None, role="assistant", reasoning_content=ending["reasoning"])

    def _forecast_answer(self, model: str, prompt: str, n: int) -> str:
        kind, number = _call.get()
        if kind == "draw" and number in self.draw_answers:
            return self.draw_answers[number]
        if kind == "forecast" and self.single_answer is not None:
            return self.single_answer
        if is_p2_prompt(prompt):
            return p2_answer(prompt, shift=(number % 5) * 0.02)
        return SyntheticModels.default_forecast_answer(model, prompt, n)

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [request for request in self.requests if request["kind"] == kind]


class ParityTestCase(OfflineTestCase):
    """A bot with parity on, fake models that know a draw, and a virtual clock."""

    def setUp(self) -> None:
        super().setUp()
        self.fakes = ParityModels(self.models)
        general_llm.acompletion = self.fakes.acompletion  # type: ignore[assignment]
        self.loop = VirtualTimeLoop()

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.loop.time())

    def parity_bot(
        self,
        *,
        publish: bool = False,
        cap: str = "50.00",
        reserve: str = "0",
        max_usd: str | None = None,
        model: str | None = None,
        on: bool = True,
        high_value_max_usd: str | None = None,
        at_once: int = 1,
        run_mode: str = "tournament",
        **meter_kwargs: Any,
    ):
        env = {"GLASS_EARTH_PARITY": "true" if on else "false", "GLASS_EARTH_PARALLEL_QUESTIONS": str(at_once)}
        if max_usd is not None:
            env["GLASS_EARTH_PARITY_MAX_USD"] = max_usd
        if high_value_max_usd is not None:
            env["GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD"] = high_value_max_usd
        if model is not None:
            env["GLASS_EARTH_PARITY_MODEL"] = model
        self.set_env(**env)
        meter = self.make_meter(cap=cap, reserve=reserve, run_mode=run_mode, dry_run=not publish, clock=self.now, **meter_kwargs)
        bot = self.make_bot(publish=publish, skip=False, meter=meter, run_mode=run_mode)
        bot.clock = self.now
        return bot

    def forecast(self, bot: Any, questions: list) -> list:
        self.loop = VirtualTimeLoop()
        return run_virtual(bot.forecast_questions(questions, return_exceptions=True), self.loop)

    def notes(self, publish: bool = False) -> dict[int, dict[str, Any]]:
        """Each question's parity note from the ledger the run wrote (the opened sealed record of a live run)."""
        lines = self.sealed_records() if publish else self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        return {line["question_id"]: line["parity"] for line in lines if "parity" in line}

    def spend(self) -> list[dict[str, Any]]:
        """The spend lines this test's run wrote (not the history a test put there first)."""
        return [line for line in self.read_jsonl("forecasts/spend.jsonl") if not line.get("synthetic_history")]

    def calls_by_purpose(self) -> Counter:
        return Counter(line["purpose"] for line in self.spend() if line["event"] == "model_call")

    @staticmethod
    def total(lines: list[dict[str, Any]], **where: Any) -> Decimal:
        return sum(
            (Decimal(line["cap_basis_usd"]) for line in lines
             if line["event"] == "model_call" and all(line.get(k) == v for k, v in where.items())),
            Decimal("0"),
        )

    def plan(self, **overrides: Any) -> parity.Plan:
        values = dict(room=Decimal("9"), draw_worst=Decimal("0.20"), old_worst=Decimal("0.20"), max_usd=Decimal("5"))
        values.update(overrides)
        return parity.choose_plan(**values)
