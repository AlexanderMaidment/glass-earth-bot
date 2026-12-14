"""
Fakes for the research loop's tests (agent_loop.py and the shadow). Nothing
here touches the network, reads .env or calls a real model: the loop model is
ScriptedModel, the tools are FakeToolBox, and the live parser stays the
SyntheticModels fake that OfflineTestCase installs. Every question, answer,
page and cost is SYNTHETIC.
"""

from __future__ import annotations

# First, before anything imports main.py or litellm: no .env, no network.
import support  # noqa: F401  isort: skip

import asyncio
import contextlib
import copy
import itertools
import json
import re
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest import mock

import forecasting_tools.ai_models.general_llm as general_llm
import httpx
import litellm
import litellm.main as litellm_main
from forecasting_tools import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.timestamped_predictions import BinaryTimestampedPrediction
from litellm import ModelResponse
from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message, Usage

from agent_loop import ToolCall, ToolResult, tool_schema
from alerts import AlertBook
from spend import CACHE_WRITE_SHARE, ZERO, ShadowSpendMeter, price_for
from support import SyntheticModels, _between

# A Monday morning in the MiniBench round the shadow is planned for (SYNTHETIC).
NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
CLOSES = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
RESOLVES = datetime(2027, 1, 31, 12, 0, tzinfo=timezone.utc)
LIVE_PROMPT_MARK = "You are a professional forecaster"
SEARCH_MODEL = "openrouter/openai/gpt-6-luna:online"
BOUNDARY = "0123456789ab"

# What the crowd said, on the question objects only (SYNTHETIC): no prompt may hold any of these.
CROWD_PROBABILITY = 0.8123
CROWD_MARKERS = ("0.8123", "81.23", "4321", "9876", "SYNTHETIC-CROWD")
CROWD_FIELDS = dict(
    num_forecasters=4321,
    num_predictions=9876,
    includes_bots_in_aggregates=True,
    api_json={
        "aggregations": {"recency_weighted": {"latest": {"centers": [0.8123], "means": [0.8123]}}},
        "nr_forecasters": 4321,
        "forecasts_count": 9876,
        "note": "SYNTHETIC-CROWD",
    },
)
COMMON = dict(
    background_info="SYNTHETIC background.",
    resolution_criteria="SYNTHETIC criteria: it resolves by what the SYNTHETIC agency publishes.",
    fine_print="SYNTHETIC fine print.",
    tournament_slugs=["minibench"],
    close_time=CLOSES,
    scheduled_resolution_time=RESOLVES,
)


def _url(post_id: int) -> str:
    return f"https://www.metaculus.com/questions/{post_id}/"


def binary_question(post_id: int = 501, question_id: int = 5001, text: str = "Will the SYNTHETIC event happen?",
                    *, crowd: bool = True) -> BinaryQuestion:
    return BinaryQuestion(
        question_text=text,
        id_of_post=post_id,
        id_of_question=question_id,
        page_url=_url(post_id),
        community_prediction_at_access_time=CROWD_PROBABILITY if crowd else None,
        **(CROWD_FIELDS if crowd else {}),
        **COMMON,
    )


def multiple_choice_question() -> MultipleChoiceQuestion:
    return MultipleChoiceQuestion(
        question_text="Which SYNTHETIC option wins?",
        options=["Red", "Green", "Blue"],
        id_of_post=502,
        id_of_question=5002,
        page_url=_url(502),
        **CROWD_FIELDS,
        **COMMON,
    )


def numeric_question() -> NumericQuestion:
    return NumericQuestion(
        question_text="How large will the SYNTHETIC quantity be?",
        id_of_post=503,
        id_of_question=5003,
        page_url=_url(503),
        lower_bound=10.0,
        upper_bound=90.0,
        open_lower_bound=True,
        open_upper_bound=False,
        unit_of_measure="SYNTHETIC tonnes",
        cdf_size=201,
        **CROWD_FIELDS,
        **COMMON,
    )


def discrete_question() -> DiscreteQuestion:
    return DiscreteQuestion(
        question_text="How many SYNTHETIC launches will there be?",
        id_of_post=504,
        id_of_question=5004,
        page_url=_url(504),
        lower_bound=0.5,
        upper_bound=10.5,
        open_lower_bound=False,
        open_upper_bound=True,
        unit_of_measure="launches",
        cdf_size=11,
        **CROWD_FIELDS,
        **COMMON,
    )


def date_question() -> DateQuestion:
    return DateQuestion(
        question_text="When will the SYNTHETIC event happen?",
        id_of_post=505,
        id_of_question=5005,
        page_url=_url(505),
        lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc),
        upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
        open_lower_bound=True,
        open_upper_bound=False,
        **CROWD_FIELDS,
        **COMMON,
    )


def conditional_question() -> ConditionalQuestion:
    """Four yes/no parts; the parent and child carry an earlier forecast the live path would reaffirm."""
    earlier = [
        BinaryTimestampedPrediction(
            prediction_in_decimal=CROWD_PROBABILITY, timestamp=datetime(2026, 12, 13, tzinfo=timezone.utc),
            timestamp_end=None,
        )
    ]
    parent = binary_question(511, 5011, "Will the SYNTHETIC parent event happen?").model_copy(
        update={"previous_forecasts": earlier}
    )
    child = binary_question(512, 5012, "Will the SYNTHETIC child event happen?").model_copy(
        update={"previous_forecasts": earlier}
    )
    return ConditionalQuestion(
        question_text="SYNTHETIC conditional: the child event, given the parent event",
        id_of_post=510,
        id_of_question=5010,
        page_url=_url(510),
        parent=parent,
        child=child,
        question_yes=binary_question(513, 5013, "SYNTHETIC child, if the parent resolves yes").model_copy(
            update={"conditional_type": "yes"}
        ),
        question_no=binary_question(514, 5014, "SYNTHETIC child, if the parent resolves no").model_copy(
            update={"conditional_type": "no"}
        ),
        **CROWD_FIELDS,
        **COMMON,
    )


ALL_TYPES = {
    "binary": binary_question,
    "multiple_choice": multiple_choice_question,
    "numeric": numeric_question,
    "discrete": discrete_question,
    "date": date_question,
    "conditional": conditional_question,
}


# ---------------------------------------------------------------- answers in the live format


def _dates_in(prompt: str) -> tuple[datetime, datetime] | None:
    lower = re.search(r"(?:likely not lower than|can not be lower than) (\d{4}-\d{2}-\d{2})", prompt)
    upper = re.search(r"(?:likely not higher than|can not be higher than) (\d{4}-\d{2}-\d{2})", prompt)
    if not (lower and upper):
        return None
    return (
        datetime.fromisoformat(lower.group(1)).replace(tzinfo=timezone.utc),
        datetime.fromisoformat(upper.group(1)).replace(tzinfo=timezone.utc),
    )


def live_answer(prompt: str, probability: int = 35) -> str:
    """A SYNTHETIC forecaster's answer to a live prompt, in the format the prompt asks for."""
    head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
    dates = _dates_in(prompt)
    if "Percentile 10" in prompt and dates is not None:
        low, high = dates
        span = high - low
        points = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
        values = [(low + span * p).strftime("%Y-%m-%d") for p in points]
        return head + "\n".join(f"Percentile {pct}: {v}" for pct, v in zip([10, 20, 40, 60, 80, 90], values))
    if "Percentile 10" in prompt:
        return SyntheticModels.default_forecast_answer("SYNTHETIC", prompt, 0)
    if "The options are: [" in prompt:
        options = re.findall(r"'([^']+)'", _between(prompt, "The options are: [", "]"))
        shares = [50, 30, 20][: len(options)]
        return head + "\n".join(f"{o}: {p}%" for o, p in zip(options, shares))
    return head + f"Probability: {probability}%"


def parse_with_dates(prompt: str) -> str:
    """SyntheticModels.parse_answer, which also reads "Percentile N: YYYY-MM-DD" as dates."""
    text = _between(prompt, "START TEXT <><><><><><><><><><><>", "<><><><><><><><><><><> END TEXT")
    found = re.findall(r"Percentile (\d+): (\d{4}-\d{2}-\d{2})", text)
    if found:
        return json.dumps([{"percentile": int(p) / 100, "value": f"{d}T00:00:00Z"} for p, d in found])
    return SyntheticModels.parse_answer(prompt)


# ---------------------------------------------------------------- the scripted loop model


def text_of(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


def live_prompt_in(messages: list[dict[str, Any]]) -> str | None:
    """The live forecast prompt in a request, or None for a research request."""
    for message in reversed(messages):
        if message.get("role") == "user" and LIVE_PROMPT_MARK in text_of(message):
            return text_of(message)
    return None


@dataclass
class Reply:
    """
    One SYNTHETIC reply of the loop model. Without `usage`, the response
    reports no cache fields, 200 completion tokens and a quarter of the
    request's characters as its prompt tokens, at `cost` (US$0.010 when None),
    so a loop call's next bound stays on bytes. With `usage`, it reports those
    counts with the cache fields, at `cost`, or when that is None at the list
    cost (usage_cost) of the counts under `convention`.
    """

    text: str | None = None
    # (tool name, arguments as a dict, or as raw text)
    calls: list[tuple[str, Any]] = field(default_factory=list)
    finish: str | None = None
    # Virtual seconds the call takes.
    seconds: float = 1.0
    # SYNTHETIC cost OpenRouter reports, in US dollars; None: as the docstring says.
    cost: str | None = None
    reasoning_details: list[dict[str, Any]] | None = None
    # Raised instead of an answer, after `seconds`.
    error: BaseException | None = None
    # (prompt, cached, cache-write, completion) tokens as reported (SYNTHETIC); a None cache count leaves its key
    # out of prompt_tokens_details.
    usage: tuple[int, int | None, int | None, int] | None = None
    # Which of the cached and cache-write tokens the prompt count holds: "inclusive" (both, OpenRouter's
    # convention), "exclusive" (neither), "mixed" (the writes only) or "reverse" (the reads only).
    convention: str = "inclusive"


def usage_cost(
    model: str, usage: tuple[int, int | None, int | None, int], convention: str = "inclusive"
) -> Decimal:
    """
    (c) What a call with these reported counts costs at list prices: the
    uncached prompt tokens at the input price, the reads at the cache-read
    price, the writes at CACHE_WRITE_SHARE times the input price and the
    completion at the output price. A None cache count counts as 0.
    """
    prompt, cached, written, completion = usage
    cached, written = cached or 0, written or 0
    held = {"inclusive": cached + written, "exclusive": 0, "mixed": written, "reverse": cached}[convention]
    price = price_for(model)
    input_price, output_price = price.per_token(prompt - held + cached + written)
    return (
        Decimal(prompt - held) * input_price
        + Decimal(cached) * price.cache_read
        + Decimal(written) * input_price * CACHE_WRITE_SHARE
        + Decimal(completion) * output_price
    )


def search(query: str = "SYNTHETIC query") -> tuple[str, dict[str, Any]]:
    return ("search_web", {"query": query})


def fetch(url: str = "https://example.org/synthetic") -> tuple[str, dict[str, Any]]:
    return ("fetch_page", {"url": url})


class ScriptedModel:
    """
    Stands in for litellm.acompletion for the loop model. A research request
    takes the next reply from `research`, then `then(n)`; a final request
    (one that holds the live prompt) takes `final(prompt, n)`. Each request
    is kept, deep copied, in `requests`.
    """

    def __init__(
        self,
        research: list[Reply] | None = None,
        *,
        then: Callable[[int], Reply] | None = None,
        final: Callable[[str, int], Reply] | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.research = list(research or [])
        self.then = then or (lambda n: Reply(text="SYNTHETIC summary of what the research found."))
        self.final = final or (lambda prompt, n: Reply(text=live_answer(prompt)))
        self.research_calls = 0
        self.final_calls = 0
        self._ids = itertools.count(1)

    def is_final(self, request: dict[str, Any]) -> bool:
        return live_prompt_in(request["messages"]) is not None

    @property
    def research_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if not self.is_final(r)]

    @property
    def final_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if self.is_final(r)]

    async def __call__(self, **kwargs: Any) -> ModelResponse:
        self.requests.append(copy.deepcopy(kwargs))
        prompt = live_prompt_in(kwargs["messages"])
        if prompt is None:
            self.research_calls += 1
            reply = self.research.pop(0) if self.research else self.then(self.research_calls)
        else:
            self.final_calls += 1
            reply = self.final(prompt, self.final_calls)
        await asyncio.sleep(reply.seconds)
        if reply.error is not None:
            raise reply.error
        return self.response(reply, kwargs)

    def response(self, reply: Reply, kwargs: dict[str, Any]) -> ModelResponse:
        calls = [
            ChatCompletionMessageToolCall(
                id=f"call_{next(self._ids)}",
                type="function",
                function=Function(name=name, arguments=args if isinstance(args, str) else json.dumps(args)),
            )
            for name, args in reply.calls
        ]
        extra = {"reasoning_details": copy.deepcopy(reply.reasoning_details)} if reply.reasoning_details else None
        message = Message(
            content=reply.text, role="assistant", tool_calls=calls or None, provider_specific_fields=extra
        )
        if reply.usage is None:
            prompt_tokens = max(10, len(json.dumps(kwargs["messages"], default=str)) // 4)
            usage = Usage(prompt_tokens=prompt_tokens, completion_tokens=200, total_tokens=prompt_tokens + 200)
            cost = Decimal(reply.cost if reply.cost is not None else "0.010")
        else:
            prompt_tokens, cached, written, completion = reply.usage
            details = {key: value for key, value in (("cached_tokens", cached), ("cache_write_tokens", written))
                       if value is not None}
            usage = Usage(prompt_tokens=prompt_tokens, completion_tokens=completion,
                          total_tokens=prompt_tokens + completion, prompt_tokens_details=details or None)
            cost = (Decimal(reply.cost) if reply.cost is not None
                    else usage_cost(kwargs["model"], reply.usage, reply.convention))
        response = ModelResponse(
            id="synthetic",
            model=kwargs["model"],
            choices=[Choices(finish_reason=reply.finish or ("tool_calls" if calls else "stop"), index=0, message=message)],
            usage=usage,
        )
        response._hidden_params = {"additional_headers": {"llm_provider-x-litellm-response-cost": float(cost)}}
        return response


# ---------------------------------------------------------------- the tools


class FakeToolBox:
    """
    Stands in for web_tools.WebToolBox. Each call takes `seconds[name]`
    virtual seconds (2 by default) and returns a SYNTHETIC result as marked
    data. A paid tool reserves its worst case on the meter and books its
    SYNTHETIC price, as the real search does.
    """

    def __init__(
        self,
        meter: ShadowSpendMeter,
        *,
        names: tuple[str, ...] = ("search_web", "fetch_page", "read_document"),
        prices: dict[str, Decimal] | None = None,
        spend: dict[str, Decimal] | None = None,
        seconds: dict[str, float] | None = None,
    ) -> None:
        self.meter = meter
        self.names = list(names)
        # (c) the online search's worst case (web_tools.WebSearch.worst_case_usd for luna); SYNTHETIC price booked.
        self.prices = {"search_web": Decimal("0.10096775")} if prices is None else prices
        self.spend = {"search_web": Decimal("0.02")} if spend is None else spend
        self.seconds = seconds or {}
        self.runs: list[ToolCall] = []
        self.running = 0
        self.most_at_once = 0
        self.rate_limited = False

    def schemas(self) -> list[dict[str, Any]]:
        return [
            tool_schema(
                name,
                f"SYNTHETIC {name}",
                {"type": "object", "properties": {"query": {"type": "string"}, "url": {"type": "string"}}},
            )
            for name in self.names
        ]

    def worst_case_usd(self, name: str) -> Decimal:
        return self.prices.get(name, ZERO)

    async def run(self, call: ToolCall, *, deadline: float, keep: Decimal, retry_by: float) -> ToolResult:
        self.runs.append(call)
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        worst = self.worst_case_usd(call.name)
        reservation = self.meter.reserve_call(worst, SEARCH_MODEL, "shadow_search") if worst > ZERO else None
        try:
            await asyncio.sleep(self.seconds.get(call.name, 2.0))
        except BaseException as error:
            if reservation is not None:
                self.meter.settle_failed(reservation, type(error).__name__)
            raise
        finally:
            self.running -= 1
        cost = ZERO
        if reservation is not None:
            cost = self.spend.get(call.name, worst)
            self.meter.settle_fixed(reservation, cost)
        text = f'<data id="{BOUNDARY}" source="{call.name}">\nSYNTHETIC {call.name} result.\n</data id="{BOUNDARY}">'
        return ToolResult(text=text, ok=True, kind=call.name, cost_usd=cost)


# ---------------------------------------------------------------- the meter and alerts


def shadow_meter(run_budget: str = "12.00", *, at_once: int = 1, clock: Callable[[], datetime] | None = None,
                 log_path: str = "out/spend.jsonl") -> ShadowSpendMeter:
    return ShadowSpendMeter(
        run_budget=Decimal(run_budget),
        log_path=Path(log_path),
        at_once=at_once,
        clock=clock or (lambda: NOW),
    )


def shadow_alerts(path: str = "out/alerts.jsonl") -> AlertBook:
    return AlertBook(
        path=Path(path),
        run_mode="shadow",
        dry_run=False,
        github_actions=False,
        enabled=True,
        out=lambda line: None,
        clock=lambda: NOW,
    )


# ---------------------------------------------------------------- the real litellm, offline


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class FakeEncoding:
    """litellm's tokenizer, which it would otherwise download."""

    name = "cl100k_base"

    def encode(self, text: Any, **kwargs: Any) -> list[int]:
        return list(range(max(1, len(str(text)) // 4)))

    def decode(self, tokens: Any, **kwargs: Any) -> str:
        return ""


def openrouter_body(model: str, content: str) -> dict[str, Any]:
    """An OpenRouter chat completion, as the JSON it sends, with the cost it reports (SYNTHETIC)."""
    return {
        "id": "gen-SYNTHETIC", "object": "chat.completion", "created": 1765702800, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cost": 0.0123},
    }


@contextlib.contextmanager
def litellm_offline(
    body: dict[str, Any] | str | Callable[[dict[str, Any]], dict[str, Any]],
    drops: int = 0,
    bodies: list[dict[str, Any]] | None = None,
) -> Iterator[list[str]]:
    """
    The real litellm.acompletion, for forecasting-tools' models too, with nothing leaving the process:
    httpx's send is replaced (the first `drops` requests lose their connection, the rest get `body`, or
    what `body` gives for the request's JSON; a JSON text goes as it is, so a NaN in it reaches litellm
    as a provider could send it; `body` may give an httpx.Response, an error status say), no host is
    looked up and no tokenizer is downloaded.
    Yields the address of each request sent; `bodies`, when given, gets each request's JSON as sent.
    Run the call on a real event loop (asyncio.run), as litellm starts part of each call in a worker
    thread; nothing in it waits on the clock. The caller sets a SYNTHETIC OPENROUTER_API_KEY.
    """
    sent: list[str] = []

    async def send(client: Any, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        sent.append(str(request.url))
        request_json = json.loads(request.content) if bodies is not None or callable(body) else None
        if bodies is not None:
            bodies.append(request_json)
        if len(sent) <= drops:
            raise httpx.RemoteProtocolError("SYNTHETIC: peer closed connection", request=request)
        if isinstance(body, str):
            return httpx.Response(200, content=body.encode(), headers={"content-type": "application/json"},
                                  request=request)
        answer = body(request_json) if callable(body) else body
        if isinstance(answer, httpx.Response):
            answer.request = request
            return answer
        return httpx.Response(200, json=answer, request=request)

    with mock.patch.object(general_llm, "acompletion", litellm.acompletion), \
            mock.patch.object(socket, "getaddrinfo", side_effect=AssertionError("SYNTHETIC: no host lookup")), \
            mock.patch.object(litellm_main, "_encoding_cache", FakeEncoding()), \
            mock.patch.object(httpx.AsyncClient, "send", send):
        yield sent
