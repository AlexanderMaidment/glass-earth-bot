"""
The research loop (agent_loop.py), with a scripted fake model, fake tools and
a virtual clock (tests/virtual_time.py): no network, no real model and no
real clock. Each budget (tool calls, minutes and dollars) ends the research
and the forecast is still asked for; a timeout is a logged failure; every
question type goes end to end through the live forecast functions and the
live parsers; the reasoning details go back unchanged; tool choice is auto;
and no prompt holds the community prediction, even when the question object
carries one. Every question, answer and cost is SYNTHETIC.
"""

# First: no .env, no network, the fakes installed (tests/support.py).
from shadow_fakes import (  # isort: skip
    ALL_TYPES,
    BOUNDARY,
    CROWD_MARKERS,
    LIVE_PROMPT_MARK,
    NOW,
    OPENROUTER_URL,
    FakeToolBox,
    Reply,
    ScriptedModel,
    binary_question,
    conditional_question,
    fetch,
    litellm_offline,
    live_answer,
    live_prompt_in,
    multiple_choice_question,
    openrouter_body,
    parse_with_dates,
    search,
    shadow_alerts,
    shadow_meter,
    text_of,
    usage_cost,
)

import asyncio
import base64
import functools
import ipaddress
import json
import logging
import re
import unittest
from decimal import Decimal
from pathlib import Path

import httpx
import litellm
from forecasting_tools import ConditionalQuestion, MultipleChoiceQuestion

import agent_loop
import main
import web_tools
from agent_loop import (
    BRIEF_END,
    CANCELLED,
    COMPUTE_RULE,
    CUT_OFF,
    FINAL_TOOL_REPLY,
    FIRST_TURN_NUDGE,
    KEPT_FOR_FORECAST,
    LIMIT_REACHED,
    LOOP_MODEL,
    PROVIDER,
    TOO_MANY,
    Conversation,
    FinalTurnFailed,
    InputRefused,
    KeyRefused,
    LoopLimits,
    ModelTimedOut,
    OutOfCredit,
    RateLimited,
    RunStop,
    ShadowForecaster,
    ToolResult,
    build_brief,
    build_system_prompt,
    final_max_tokens_for,
    final_reserve_usd,
    final_turn,
    live_prompt_bound_for,
    metered_completion,
    prefix_key,
    request_bound,
    run_question,
    run_research,
    worst_turn_usd,
)
from python_tool import SandboxStatus
from spend import (
    CACHE_WRITE_SHARE,
    QuestionCapReached,
    estimate_tokens,
    g3_bytes,
    max_form_bytes,
    measured_input,
    message_bound,
    price_for,
    prompt_bound,
    tools_bound,
    worst_case_cached_call_cost,
    worst_case_call_cost,
)
from support import OfflineTestCase
from virtual_time import VirtualTimeLoop, run_virtual

START = 1000.0
LIVE_PROMPT = f"{LIVE_PROMPT_MARK}. SYNTHETIC live prompt.\nThe last thing you write is your final answer as: \"Probability: ZZ%\", 0-100"
REASONING = [
    {"type": "reasoning.text", "text": "SYNTHETIC thought, kept as it came.", "signature": "U1lOVEhFVElD",
     "format": "anthropic-claude-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "U1lOVEhFVElDLWVuY3J5cHRlZA==", "format": "anthropic-claude-v1", "index": 1},
]


class StatusError(Exception):
    """A SYNTHETIC provider error with an HTTP status."""

    def __init__(self, status: int) -> None:
        super().__init__(f"SYNTHETIC status {status}")
        self.status_code = status


def marks_in(messages):
    return sum(
        1
        for message in messages
        for block in (message.get("content") if isinstance(message.get("content"), list) else [])
        if isinstance(block, dict) and "cache_control" in block
    )


def tool_messages(messages):
    return [m for m in messages if m.get("role") == "tool"]


def unmarked(message):
    """A message as the loop stores it: content sent as one cache-marked text block goes back to its text."""
    content = message.get("content")
    if isinstance(content, list) and len(content) == 1 and "cache_control" in content[0]:
        return {**message, "content": content[0]["text"]}
    return message


def expected_bound(kwargs):
    """
    The input bound of a request on bytes, worked out from the request as sent: the system message and the tool
    list at their bytes (spend.message_bound, spend.tools_bound), each message at its bytes with its cache mark
    taken off, and 6,000 tokens for each assistant message (a reply with no count sent back counts at the larger
    of its completion and research_max_tokens: 200 against 6,000 here, rule).
    """
    system, *rest = [unmarked(message) for message in kwargs["messages"]]
    total = message_bound(system) + tools_bound(kwargs.get("tools") or [])
    for message in rest:
        total += message_bound(message)
        if message.get("role") == "assistant":
            total += 6000
    return total


class CachingModel(ScriptedModel):
    """
    A SYNTHETIC provider with a prompt cache, whose count of a request is always inside the loop's bound: each
    message's text at a token for 4 characters and 7 more, the tools at a token for 4 characters and 346 more, and
    each reply sent back at its thinking tokens (all its completion), 10 more and 20 a tool call. It reports P
    holding the reads and writes (OpenRouter's convention), c the count of the longest prefix it cached and w the
    rest, or no write count (report_writes False), at list cost. A request whose number is in `lose` is processed
    (its prefix cached), then lost to a 502. `true` keeps each answered request's count.
    """

    def __init__(self, research, *, report_writes=True, lose=(), **kwargs):
        super().__init__(research, **kwargs)
        self.report_writes = report_writes
        self.lose = set(lose)
        self.cache = {}
        self.thinking = {}
        self.sent = 0
        self.true = []

    @staticmethod
    def key(kwargs, upto):
        tools = json.dumps(kwargs.get("tools") or [], sort_keys=True)
        return (tools, *(json.dumps(unmarked(m), sort_keys=True, default=str) for m in kwargs["messages"][:upto]))

    def count(self, kwargs):
        total = 346 + -(-len(json.dumps(kwargs.get("tools") or [])) // 4)
        for message in kwargs["messages"]:
            if message.get("role") == "assistant":
                signature = message["reasoning_details"][0]["signature"]
                total += self.thinking[signature] + 10 + 20 * len(message.get("tool_calls") or [])
            else:
                total += -(-len(text_of(message)) // 4) + 7
        return total

    def cached(self, kwargs):
        """(P, c, w): the request's count, the longest cached prefix's count and the rest; the request is cached."""
        count, n = self.count(kwargs), len(kwargs["messages"])
        hit = next((self.cache[self.key(kwargs, k)] for k in range(n, 0, -1) if self.key(kwargs, k) in self.cache), 0)
        self.cache[self.key(kwargs, n)] = count
        return count, hit, count - hit

    async def __call__(self, **kwargs):
        self.sent += 1
        if self.sent in self.lose:
            self.requests.append(kwargs)
            self.cached(kwargs)
            await asyncio.sleep(1)
            raise StatusError(502)
        return await super().__call__(**kwargs)

    def response(self, reply, kwargs):
        completion = reply.usage[3] if reply.usage else 200
        signature = f"SYNTHETIC-{self.sent:04d}-" + "s" * 40
        reply.reasoning_details = [{"type": "reasoning.text", "text": "SYNTHETIC thought.", "signature": signature,
                                    "format": "anthropic-claude-v1", "index": 0}]
        self.thinking[signature] = completion
        count, hit, written = self.cached(kwargs)
        self.true.append(count)
        reply.usage = (count, hit, written if self.report_writes else None, completion)
        # (c) At list prices: the reads at the cache-read price and the writes at CACHE_WRITE_SHARE times the input.
        price = price_for(LOOP_MODEL)
        input_price, output_price = price.per_token(count)
        reply.cost = str(Decimal(hit) * price.cache_read + Decimal(written) * input_price * CACHE_WRITE_SHARE
                         + Decimal(completion) * output_price)
        return super().response(reply, kwargs)


class SizedPages(FakeToolBox):
    """
    FakeToolBox with fetch_page only, whose page is `size` characters of English, or 9,000 (SYNTHETIC) for an
    address with "big".
    """

    def __init__(self, meter, size):
        super().__init__(meter, names=("fetch_page",), prices={})
        self.size = size

    async def run(self, call, *, deadline, keep, retry_by):
        await super().run(call, deadline=deadline, keep=keep, retry_by=retry_by)
        size = 9000 if "big" in call.arguments["url"] else self.size
        text = ("The SYNTHETIC ministry said wheat output rose 4.2% in the third quarter. " * 400)[:size]
        return ToolResult(text=text, ok=True, kind="fetch_page")


class LoopCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.meter = shadow_meter()
        self.alerts = shadow_alerts()
        self.models.parse_answer = parse_with_dates

    def complete_with(self, model):
        return functools.partial(metered_completion, acompletion=model)

    def research_then_final(self, model, toolbox=None, *, limits=LoopLimits(), question=None, prompt=LIVE_PROMPT,
                            finals=1, final=True):
        """run_research, then one final turn, inside a running question, on a virtual clock."""
        question = question or binary_question()
        toolbox = toolbox or FakeToolBox(self.meter)
        brief = build_brief(question, now=NOW)

        async def go():
            clock = asyncio.get_running_loop().time
            deadline = clock() + limits.wall_s
            conv = Conversation(system="SYNTHETIC system prompt", messages=[{"role": "user", "content": brief}])
            with self.meter.shadow_question(main._question_tag(question)):
                state = await run_research(
                    conv, toolbox, self.meter, limits, clock=clock, deadline=deadline,
                    live_prompt_tokens=live_prompt_bound_for(question, brief), n_finals=finals,
                    complete=self.complete_with(model),
                )
                room_at_stop = self.meter.question_room()
                context_at_stop = conv.input_bound(toolbox.schemas())
                text = None
                if final:
                    text = await final_turn(conv, prompt, toolbox, self.meter, limits, clock=clock,
                                            deadline=deadline, complete=self.complete_with(model))
                return conv, state, text, room_at_stop, context_at_stop, clock() - (deadline - limits.wall_s)

        return run_virtual(go(), VirtualTimeLoop(start=START))

    def forecast(self, question, model, toolbox=None, *, limits=LoopLimits()):
        """run_question through ShadowForecaster: the brief, the research, the live forecast functions."""
        toolbox = toolbox or FakeToolBox(self.meter)
        bot = ShadowForecaster(meter=self.meter, alerts=self.alerts, clock=lambda: NOW, parallel=1)

        async def go():
            clock = asyncio.get_running_loop().time
            with self.meter.shadow_question(main._question_tag(question)):
                return await run_question(
                    question, forecaster=bot, toolbox=toolbox, limits=limits, clock=clock,
                    deadline=clock() + limits.wall_s, now_utc=NOW, complete=self.complete_with(model),
                )

        return run_virtual(go(), VirtualTimeLoop(start=START))

    def spend_lines(self, event="model_call"):
        return [line for line in self.read_jsonl("out/spend.jsonl") if line.get("event") == event]


class RequestShape(LoopCase):
    def test_request_shape(self):
        model = ScriptedModel([Reply(calls=[search()], reasoning_details=REASONING), Reply(text="SYNTHETIC notes.")])
        toolbox = FakeToolBox(self.meter)
        self.research_then_final(model, toolbox)
        first = model.requests[0]
        self.assertEqual(first["model"], LOOP_MODEL)
        self.assertEqual(LOOP_MODEL, "openrouter/anthropic/claude-opus-5.5")
        self.assertEqual(first["tools"], toolbox.schemas())
        self.assertEqual(first["tool_choice"], "auto")
        self.assertIs(first["parallel_tool_calls"], True)
        self.assertEqual(first["max_tokens"], 6000)
        self.assertEqual(first["reasoning_effort"], "medium")
        self.assertEqual(first["allowed_openai_params"], ["reasoning_effort"])
        self.assertIn("temperature", first)
        self.assertIsNone(first["temperature"])
        self.assertEqual(first["extra_body"], {"provider": {"only": ["anthropic"], "allow_fallbacks": False}})
        self.assertEqual(first["extra_body"]["provider"], PROVIDER)
        self.assertIs(first["_skip_mcp_handler"], True)
        self.assertGreater(first["timeout"], 0)
        self.assertEqual(first["messages"][0]["role"], "system")
        self.assertIn("cache_control", first["messages"][0]["content"][0])
        # System and brief on the first call; system, brief and the last message after.
        self.assertEqual(marks_in(first["messages"]), 2)
        for request in model.requests[1:]:
            self.assertEqual(marks_in(request["messages"]), 3)
        for request in model.requests:
            self.assertLessEqual(marks_in(request["messages"]), 4)
            # No prefill: the last message is never the assistant's.
            self.assertNotEqual(request["messages"][-1]["role"], "assistant")
        self.assertEqual(model.final_requests[0]["max_tokens"], 10000)

    def test_litellm_drops_the_private_keyword_before_any_request(self):
        # nostreambot's _skip_mcp_handler stays in the request only because
        # litellm pops it before the request is built and lists it as internal (m).
        import inspect

        import litellm.litellm_core_utils.core_helpers as core_helpers
        import litellm.main as litellm_main

        self.assertIn('kwargs.pop("_skip_mcp_handler", False)', inspect.getsource(litellm_main))
        self.assertIn('"_skip_mcp_handler"', inspect.getsource(core_helpers))

    def test_reasoning_details_replayed_byte_for_byte(self):
        model = ScriptedModel([Reply(calls=[search(), fetch()], reasoning_details=REASONING),
                               Reply(text="SYNTHETIC notes.", reasoning_details=REASONING[:1])])
        self.research_then_final(model)
        sent_back = [
            message
            for message in model.requests[1]["messages"]
            if message.get("role") == "assistant"
        ]
        self.assertEqual(len(sent_back), 1)
        self.assertEqual(json.dumps(sent_back[0]["reasoning_details"]), json.dumps(REASONING))
        self.assertEqual([c["function"]["name"] for c in sent_back[0]["tool_calls"]], ["search_web", "fetch_page"])
        # The final turn sends both assistant messages back, each unchanged.
        final_assistants = [m for m in model.final_requests[0]["messages"] if m.get("role") == "assistant"]
        self.assertEqual(json.dumps(final_assistants[0]["reasoning_details"]), json.dumps(REASONING))
        self.assertEqual(json.dumps(final_assistants[1]["reasoning_details"]), json.dumps(REASONING[:1]))

    def test_same_tools_in_research_and_final(self):
        model = ScriptedModel([Reply(calls=[search()]), Reply(calls=[fetch()]), Reply(text="SYNTHETIC notes.")])
        toolbox = FakeToolBox(self.meter)
        self.research_then_final(model, toolbox)
        self.assertEqual(len(model.research_requests), 3)
        self.assertEqual(len(model.final_requests), 1)
        for request in model.requests:
            self.assertEqual(request["tools"], toolbox.schemas())

    def test_tool_choice_is_auto_on_every_call(self):
        model = ScriptedModel(
            [Reply(calls=[search()]), Reply(text="SYNTHETIC notes.")],
            final=lambda prompt, n: Reply(calls=[search()]) if n == 1 else Reply(text=live_answer(prompt)),
        )
        self.research_then_final(model)
        self.assertGreaterEqual(len(model.requests), 4)
        for request in model.requests:
            self.assertEqual(request["tool_choice"], "auto")
            self.assertIs(request["parallel_tool_calls"], True)

    def test_every_call_sends_max_tokens(self):
        """
        Every request the shadow sends caps its output, so no reply runs past the output its reservation counts:
        research 6,000, final 10,000, parse 4,000 and search 1,000 tokens (rule). Read from the bodies the real
        litellm.acompletion builds (shadow_fakes.litellm_offline), on a real event loop that nothing waits on:
        the research asks for one search (the real WebSearch) and then writes its notes, the final turn answers,
        and the shadow's parser reads the answer.
        """
        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")
        meter = shadow_meter(log_path="out/max-tokens.jsonl")
        names = {
            LOOP_MODEL.removeprefix("openrouter/"): "loop",
            main.HELPER_MODEL.removeprefix("openrouter/"): "parse",
            web_tools.SEARCH_MODEL_ONLINE.removeprefix("openrouter/"): "search",
        }

        def kind(request):
            name = names.get(request.get("model"), "unknown")
            if name != "loop":
                return name
            return "final" if LIVE_PROMPT_MARK in json.dumps(request["messages"]) else "research"

        def answer(request):
            sort = kind(request)
            if sort == "research" and not any(m.get("role") == "tool" for m in request["messages"]):
                arguments = json.dumps({"query": "SYNTHETIC harvest 2026"})
                body = openrouter_body(request["model"], "")
                body["choices"][0]["finish_reason"] = "tool_calls"
                body["choices"][0]["message"]["tool_calls"] = [
                    {"id": "call_1", "type": "function", "function": {"name": "search_web", "arguments": arguments}}]
                return body
            texts = {"search": "SYNTHETIC search answer.", "research": "SYNTHETIC notes.",
                     "final": "SYNTHETIC reasons.\nProbability: 35%", "parse": "Probability: 35%"}
            return openrouter_body(request["model"], texts.get(sort, "SYNTHETIC"))

        async def resolve(host):
            raise AssertionError("SYNTHETIC: no page is fetched")

        async def go():
            clock = asyncio.get_running_loop().time
            limits = LoopLimits()
            question = binary_question()
            brief = build_brief(question, now=NOW)
            conv = Conversation(system="SYNTHETIC system prompt", messages=[{"role": "user", "content": brief}])
            async with httpx.AsyncClient(follow_redirects=False) as client:
                box = web_tools.WebToolBox(
                    search=web_tools.WebSearch(meter=meter),
                    news=None,
                    fetcher=web_tools.Fetcher(resolve=resolve, client=client, clock=lambda: 0.0),
                    python_status=SandboxStatus(on=False, why="SYNTHETIC off"),
                    python_gate=asyncio.Semaphore(1),
                    secrets=(),
                    boundary=BOUNDARY,
                )
                deadline = clock() + limits.wall_s
                with meter.shadow_question(main._question_tag(question)):
                    state = await run_research(conv, box, meter, limits, clock=clock, deadline=deadline,
                                               live_prompt_tokens=live_prompt_bound_for(question, brief),
                                               n_finals=1)
                    text = await final_turn(conv, LIVE_PROMPT, box, meter, limits, clock=clock, deadline=deadline)
                    parser = ShadowForecaster._metered_llms(meter, None, ())["parser"]
                    parsed = await parser.invoke(f"SYNTHETIC: read the probability.\n{text}")
            return state, text, parsed

        bodies = []
        with litellm_offline(answer, bodies=bodies):
            state, text, parsed = asyncio.run(go())
        self.assertEqual((state.tool_calls, state.stop_reason, text, parsed),
                         (1, "done", "SYNTHETIC reasons.\nProbability: 35%", "Probability: 35%"))
        self.assertEqual([(kind(body), body.get("max_tokens")) for body in bodies],
                         [("research", 6000), ("search", 1000), ("research", 6000), ("final", 10000),
                          ("parse", 4000)])
        self.assertEqual((LoopLimits().research_max_tokens, LoopLimits().final_max_tokens, main.HELPER_MAX_TOKENS,
                          web_tools.SEARCH_MAX_TOKENS), (6000, 10000, 4000, 1000))


class Replay(OfflineTestCase):
    """L9: a reply is mended only where it holds half of a UTF-16 pair; every other goes back as it came."""

    def replayed(self, **message):
        return agent_loop.replay_message({"choices": [{"message": {"role": "assistant", **message}}]})

    def test_a_reply_with_no_half_goes_back_byte_for_byte(self):
        # The order of the keys, an escape, spaces in the JSON, and a letter in two forms (SYNTHETIC): the cached
        # prefix and the signed reasoning hold only while not one byte of it changes.
        arguments = ('{"query":  "caf\\u00e9 \\ud83d\\ude00 e\u0301", "b": 1, "a": 2}', "not JSON \\u00e9 {", "", '{"n": 1e400}')
        calls = [{"type": "function", "id": f"call_{n}", "function": {"name": "search_web", "arguments": text}}
                 for n, text in enumerate(arguments)]
        calls.append({"id": "call_x", "function": {"name": "search_web"}})
        blocks = [{"type": "thinking", "thinking": " e\u0301 \u00e9 ", "signature": "SYNTHETIC", "a": None}]
        reply = self.replayed(content=" e\u0301 \u00e9 \U0001F600 ", tool_calls=calls, reasoning_details=blocks,
                              thinking_blocks=blocks)
        self.assertEqual(json.dumps(reply, ensure_ascii=False), json.dumps(
            {"role": "assistant", "content": " e\u0301 \u00e9 \U0001F600 ", "tool_calls": calls, "reasoning_details": blocks,
             "thinking_blocks": blocks}, ensure_ascii=False))

    def test_a_half_is_mended_in_every_part_of_a_reply(self):
        half, blocks = "x \ud83d", [{"type": "thinking", "thinking": "x \ud83d"}]
        reply = self.replayed(content=half, reasoning_details=blocks, thinking_blocks=blocks, tool_calls=[
            {"id": half, "function": {"name": half, "arguments": '{"q": "x \\ud83d", "n": 1}'}}])
        self.assertEqual(reply["tool_calls"][0]["function"]["arguments"], '{"q": "x \ufffd", "n": 1}')
        self.assertIsNone(re.search("[\ud800-\udfff]", json.dumps(reply, ensure_ascii=False)))

    def test_arguments_nested_very_deep_go_back_as_they_came(self):
        # Found by L9's checker: 600 lists in lists, with an escape in them, ended the question (RecursionError).
        for depth in (100, 600, 900):
            for escape in ("\\u00e9", "\\ud83d"):
                with self.subTest(depth=depth, escape=escape):
                    arguments = f'{{"query": "{escape}", "d": ' + "[" * depth + "]" * depth + "}"
                    reply = self.replayed(content=None, tool_calls=[
                        {"id": "call_1", "function": {"name": "search_web", "arguments": arguments}}])
                    if depth > 100 or escape == "\\u00e9":
                        self.assertEqual(reply["tool_calls"][0]["function"]["arguments"], arguments)


class Limits(LoopCase):
    def test_six_calls_a_turn_and_fifty_in_all(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}/{i}") for i in range(7)]))
        toolbox = FakeToolBox(self.meter)
        conv, state, text, *_ = self.research_then_final(model, toolbox)
        self.assertEqual(state.stop_reason, "tool_limit")
        self.assertEqual(state.tool_calls, 50)
        self.assertEqual(len(toolbox.runs), 50)
        self.assertEqual(toolbox.most_at_once, 6)
        self.assertEqual(state.turns, 9)
        results = [m["content"] for m in tool_messages(conv.messages)]
        self.assertEqual(results.count(TOO_MANY), 8)
        self.assertEqual(results.count(LIMIT_REACHED), 5)
        # The forecast is still asked for, and answered.
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_every_call_id_answered_even_when_cancelled(self):
        model = ScriptedModel([Reply(calls=[fetch("https://example.org/a"), fetch("https://example.org/b"),
                                            search()])])
        toolbox = FakeToolBox(self.meter, seconds={"fetch_page": 5000.0, "search_web": 10.0})
        conv, state, text, *_ = self.research_then_final(model, toolbox)
        assistant = next(m for m in conv.messages if m.get("tool_calls"))
        ids = [call["id"] for call in assistant["tool_calls"]]
        answers = {}
        for message in tool_messages(conv.messages):
            answers.setdefault(message["tool_call_id"], []).append(message["content"])
        self.assertEqual(sorted(answers), sorted(ids))
        self.assertTrue(all(len(texts) == 1 for texts in answers.values()))
        self.assertEqual(answers[ids[0]], [CANCELLED])
        self.assertEqual(answers[ids[1]], [CANCELLED])
        self.assertIn("SYNTHETIC search_web result", answers[ids[2]][0])
        self.assertEqual(state.stop_reason, "time")
        self.assertEqual(toolbox.running, 0)
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_a_research_stopped_from_outside_leaves_no_tool_running(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")]))
        toolbox = FakeToolBox(self.meter, seconds={"fetch_page": 5000.0})
        question = binary_question()

        async def go():
            clock = asyncio.get_running_loop().time
            conv = Conversation(system="SYNTHETIC", messages=[{"role": "user", "content": "SYNTHETIC brief"}])
            with self.meter.shadow_question(main._question_tag(question)):
                with self.assertRaises(TimeoutError):
                    async with asyncio.timeout(100):
                        await run_research(conv, toolbox, self.meter, LoopLimits(), clock=clock,
                                           deadline=clock() + 1200, live_prompt_tokens=2000, n_finals=1,
                                           complete=self.complete_with(model))
            await asyncio.sleep(1)

        run_virtual(go(), VirtualTimeLoop(start=START))
        self.assertEqual(toolbox.running, 0)
        self.assertEqual(len(toolbox.runs), 1)

    def test_a_research_stopped_from_outside_during_its_tools_leaves_no_call_unanswered(self):
        """
        C2: the research is cancelled at 60 s, or run under asyncio.timeout_at at 60 s (inside its window), while
        6 fetch_page calls of 100 s each run (SYNTHETIC). The turn's reply goes with its calls (it was paid), so no
        tool call is left without its answer: the conversation is the brief again, and one turn was rolled back.
        """
        for how, error in (("cancel", asyncio.CancelledError), ("timeout_at", TimeoutError)):
            with self.subTest(how):
                model = ScriptedModel([Reply(calls=[fetch(f"https://example.org/{k}") for k in range(6)])])
                toolbox = FakeToolBox(self.meter, seconds={"fetch_page": 100.0})
                brief = {"role": "user", "content": "SYNTHETIC brief"}
                conv = Conversation(system="SYNTHETIC", messages=[brief])
                state = agent_loop.LoopState(started=0.0, deadline=0.0)

                async def go(how=how, error=error, model=model, toolbox=toolbox, conv=conv, state=state):
                    clock = asyncio.get_running_loop().time
                    with self.meter.shadow_question(main._question_tag(binary_question())):
                        research = run_research(conv, toolbox, self.meter, LoopLimits(), clock=clock,
                                                deadline=clock() + 1200, live_prompt_tokens=2000, n_finals=1,
                                                complete=self.complete_with(model), state=state)
                        with self.assertRaises(error):
                            if how == "cancel":
                                task = asyncio.ensure_future(research)
                                await asyncio.sleep(60)
                                task.cancel()
                                await task
                            else:
                                async with asyncio.timeout_at(clock() + 60):
                                    await research
                    await asyncio.sleep(1)

                run_virtual(go(), VirtualTimeLoop(start=START))
                self.assertEqual((len(toolbox.runs), toolbox.running), (6, 0))
                self.assertEqual((conv.messages, state.rolled_back), ([brief], 1))

    def test_stops_on_time_money_text_cut_and_limit(self):
        cases = {
            "time": (ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")])),
                     {"seconds": {"fetch_page": 400.0}}, LoopLimits()),
            "money": (ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12")),
                      {}, LoopLimits()),
            "done": (ScriptedModel([Reply(calls=[search()]), Reply(text="SYNTHETIC notes, no forecast.")]),
                     {}, LoopLimits()),
            "cut": (ScriptedModel([Reply(calls=[search()]),
                                   Reply(calls=[("search_web", '{"query": "SYNTH')], finish="length")]),
                    {}, LoopLimits()),
            "tool_limit": (ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}/a"),
                                                                     fetch(f"https://example.org/{n}/b")])),
                           {}, LoopLimits(tool_calls=3)),
        }
        for reason, (model, box, limits) in cases.items():
            with self.subTest(stop=reason):
                self.meter = shadow_meter(log_path=f"out/{reason}.jsonl")
                toolbox = FakeToolBox(self.meter, **box)
                conv, state, text, room, context, *_ = self.research_then_final(model, toolbox, limits=limits)
                self.assertEqual(state.stop_reason, reason)
                # Each stop still asks for the forecast, and it is answered.
                self.assertEqual(len(model.final_requests), 1)
                self.assertEqual(text, live_answer(LIVE_PROMPT))
                refused = [l for l in self.read_jsonl(f"out/{reason}.jsonl") if l["event"] == "call_refused"]
                self.assertEqual(refused, [])
        self.assertEqual(
            [text_of(m) for m in tool_messages(cases["cut"][0].final_requests[0]["messages"])][-1], CUT_OFF
        )

    def test_a_turn_cut_off_with_text_only_stops_cut(self):
        model = ScriptedModel([Reply(text="SYNTHETIC notes cut off", finish="length")])
        _, state, text, *_ = self.research_then_final(model)
        self.assertEqual(state.stop_reason, "cut")
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_first_text_only_reply_gets_one_nudge(self):
        model = ScriptedModel([Reply(text="SYNTHETIC: I will research."), Reply(text="SYNTHETIC: nothing to add.")])
        conv, state, *_ = self.research_then_final(model)
        nudges = [m for m in conv.messages if m.get("role") == "user" and m.get("content") == FIRST_TURN_NUDGE]
        self.assertEqual(len(nudges), 1)
        self.assertEqual(state.stop_reason, "done")
        self.assertEqual(state.turns, 2)
        self.assertEqual(state.notes, ["SYNTHETIC: I will research.", "SYNTHETIC: nothing to add."])

    def test_a_later_text_only_reply_is_not_nudged(self):
        model = ScriptedModel([Reply(calls=[search()]), Reply(text="SYNTHETIC: done.")])
        conv, state, *_ = self.research_then_final(model)
        self.assertNotIn(FIRST_TURN_NUDGE, [m.get("content") for m in conv.messages])
        self.assertEqual(state.stop_reason, "done")


class Money(LoopCase):
    def test_worst_case_reserved_before_every_call(self):
        """
        Each loop call reserves worst_case_cached_call_cost on the request's input bound, worked out here from
        the request itself: the system message, the tool list and each message at their bytes as the loop stores
        them (cache marks taken off), and 6,000 tokens (rule, LoopLimits.research_max_tokens) for each research
        reply sent back. ScriptedModel reports no cache fields, so no count is taken and every bound stays on
        bytes.
        """
        events = []
        reserve = self.meter.reserve_call

        def recording_reserve(amount, model, purpose):
            events.append(("reserve", amount, model, purpose))
            return reserve(amount, model, purpose)

        self.meter.reserve_call = recording_reserve
        scripted = ScriptedModel([Reply(calls=[search(), fetch()]), Reply(calls=[fetch()]), Reply(text="SYNTHETIC.")])

        async def model(**kwargs):
            events.append(("call", kwargs))
            return await scripted(**kwargs)

        self.research_then_final(model)
        calls = [i for i, event in enumerate(events) if event[0] == "call"]
        self.assertEqual(len(calls), 4)
        for index in calls:
            _, amount, name, purpose = events[index - 1]
            kwargs = events[index][1]
            self.assertEqual(name, LOOP_MODEL)
            self.assertIn(purpose, ("shadow_research", "shadow_final"))
            self.assertEqual(amount,
                             worst_case_cached_call_cost(LOOP_MODEL, expected_bound(kwargs), kwargs["max_tokens"]))
        for line in self.spend_lines():
            self.assertGreaterEqual(Decimal(line["worst_case_usd"]), Decimal(line["cost_usd"]))
            self.assertEqual(line["run_mode"], "shadow")

    def test_money_rule_keeps_the_final_affordable(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        brief_question = binary_question()
        conv, state, text, room, context, _ = self.research_then_final(model, question=brief_question)
        self.assertEqual(state.stop_reason, "money")
        reserve = final_reserve_usd(
            context, live_prompt_bound_for(brief_question, build_brief(brief_question, now=NOW)), 1, LoopLimits())
        self.assertGreaterEqual(room, reserve)
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        booked = sum(Decimal(line["cap_basis_usd"]) for line in self.spend_lines())
        self.assertLessEqual(booked, Decimal("1.50"))
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_a_tool_that_spends_all_but_what_it_must_keep_leaves_the_whole_forecast(self):
        """
        L8: a search that meets a 429 pays for another try only from what is above `keep`. Here one search takes
        all of it (SYNTHETIC), beside five page reads at their longest; the final turn still goes out with its
        full 10,000 tokens, its parse is still covered, and no result had to be rolled back to pay for it.
        """
        kept = []

        class AllBut(FakeToolBox):
            async def run(self, call, *, deadline, keep, retry_by):
                if call.name != "search_web":
                    return ToolResult(text="x" * 8998, ok=True, kind="fetch_page")
                spare = self.meter.question_room() - keep
                kept.append(keep)
                self.meter.settle_fixed(self.meter.reserve_call(spare, "SYNTHETIC", "shadow_search"), spare)
                return ToolResult(text="x" * 8998, ok=True, kind="ok")

        model = ScriptedModel([Reply(calls=[search()] + [fetch(f"https://example.org/{n}") for n in range(5)])])
        _, state, text, *_ = self.research_then_final(model, AllBut(self.meter))
        self.assertEqual((len(kept), state.tool_calls, text), (1, 6, live_answer(LIVE_PROMPT)))
        self.assertEqual(state.rolled_back, 0)
        self.assertGreater(kept[0], Decimal("0.2"))
        self.assertEqual([request["max_tokens"] for request in model.final_requests], [10_000])

    def test_after_a_429_the_research_leaves_the_forecast_a_second_try(self):
        """
        L8, found by its checker: from the turn after a question's first 429 every turn and every tool leaves the
        money of a second try of the forecast, whole and with its parse, and not only a search's own retry.
        """
        rooms = {}
        for limited in (False, True):
            for finals in (1, 4):
                with self.subTest(limited=limited, finals=finals):
                    self.meter = shadow_meter()
                    box = FakeToolBox(self.meter, prices={"search_web": Decimal("0.001")},
                                      spend={"search_web": Decimal("0")})
                    box.rate_limited = limited
                    model = ScriptedModel(then=lambda n: Reply(calls=[search()], cost="0.03"))
                    _, state, _, room, bound, _ = self.research_then_final(
                        model, box, limits=LoopLimits(tool_calls=500, wall_s=9000.0), finals=finals, final=False)
                    self.assertEqual(state.stop_reason, "money")
                    rooms[limited, finals] = room
                    live = live_prompt_bound_for(binary_question(), build_brief(binary_question(), now=NOW))
                    one = worst_case_cached_call_cost(LOOP_MODEL, bound + live, 10_000) + Decimal("0.02")
                    rest = (finals - 1) * Decimal("0.17")
                    self.assertGreaterEqual(room, one * (2 if limited else 1) + rest)
        for finals in (1, 4):
            self.assertGreater(rooms[True, finals], rooms[False, finals] + Decimal("0.1"))

    def test_a_retry_s_money_and_time(self):
        """
        What a search may pay a retry from, and until when: both tries of the first final, the further finals of a
        conditional, and their time. A conditional's four windows hold the second try's too.
        """
        for finals, windows in ((1, 2), (2, 2), (4, 4)):
            with self.subTest(finals=finals):
                seen = []

                class Box(FakeToolBox):
                    async def run(self, call, *, deadline, keep, retry_by):
                        seen.append((keep, deadline - retry_by, retry_by - START))
                        return ToolResult(text="x" * 8998, ok=True, kind="ok")

                self.meter = shadow_meter()
                model = ScriptedModel([Reply(calls=[search()])])
                _, _, _, _, bound, _ = self.research_then_final(model, Box(self.meter), finals=finals, final=False)
                [(keep, apart, by)] = seen
                live = live_prompt_bound_for(binary_question(), build_brief(binary_question(), now=NOW))
                # The bound the plan used holds this turn's result at its most, and not the reply after it.
                low = worst_case_cached_call_cost(LOOP_MODEL, live + 10_000, 10_000)
                self.assertGreater(keep, 2 * (low + Decimal("0.02")) + (finals - 1) * Decimal("0.17"))
                self.assertLess(keep, 2 * (worst_case_cached_call_cost(LOOP_MODEL, bound + live, 10_000)
                                           + Decimal("0.02")) + (finals - 1) * Decimal("0.17"))
                self.assertEqual((apart, by), ((windows - finals) * 240.0, 1200.0 - windows * 240.0))

    def test_after_a_429_the_research_leaves_the_time_of_a_second_try(self):
        for limited, ends in ((False, 960.0), (True, 720.0)):
            with self.subTest(limited=limited):
                self.meter = shadow_meter()
                box = FakeToolBox(self.meter, prices={}, spend={}, seconds={"search_web": 110.0})
                box.rate_limited = limited
                model = ScriptedModel(then=lambda n: Reply(calls=[search()], cost="0.0001", seconds=10))
                _, state, _, _, _, seconds = self.research_then_final(model, box, final=False)
                self.assertEqual((state.stop_reason, seconds), ("time", ends))

    def test_page_results_run_only_while_the_forecast_fits(self):
        """
        Six real page fetches in one turn, with the question cap set just over what the first turn needs: the
        turn's worst case on B0 and the forecast's reserve. The model reports what a call costs when its whole
        input bound is a cache write and it writes 2,000 tokens, so the turn leaves the forecast's reserve on B0
        and US$0.09 (c: 0.01 over the need, plus 4,000 output tokens not written at US$0.00002). The reply and
        six short answers add 7,964 tokens to the bound (c: the reply's 1,172, 6,000 for its reasoning and 132
        an answer), US$0.040 at US$0.000005 a token, and each page run adds 8,943 more (c, about US$0.045): one
        page fits (c: US$0.085 of the 0.09), a second does not (US$0.129). The other five are kept for the
        forecast, the next turn does not fit, and the forecast does.
        """
        # Each page is 8,400 characters of full-width "user:" lines, which as_data marks line by line.
        body = (chr(0xFF55) + chr(0xFF53) + chr(0xFF45) + chr(0xFF52) + ":\n") * 1400

        async def arriving():
            # As from a socket: a body given whole is already read, and the fetcher reads it as it arrives.
            yield body.encode("utf-8")

        def web(request):
            return httpx.Response(200, headers={"content-type": "text/plain; charset=utf-8"}, content=arriving())

        async def resolve(host):
            return [ipaddress.ip_address("93.184.216.34")]

        class CostedModel(ScriptedModel):
            """Reports what a call costs when its whole input bound is a cache write and it writes 2,000 tokens."""

            def response(self, reply, kwargs):
                reply.cost = str(worst_case_cached_call_cost(LOOP_MODEL, expected_bound(kwargs), 2000))
                return super().response(reply, kwargs)

        urls = [f"https://www.example.org/page/{n}" for n in range(1, 7)]
        model = CostedModel([Reply(calls=[("fetch_page", {"url": url}) for url in urls])],
                            then=lambda n: Reply(text="SYNTHETIC summary."))
        question = binary_question()
        brief = build_brief(question, now=NOW)
        limits = LoopLimits()
        live = live_prompt_bound_for(question, brief)

        async def go():
            clock = asyncio.get_running_loop().time
            deadline = clock() + limits.wall_s
            async with httpx.AsyncClient(transport=httpx.MockTransport(web), follow_redirects=False) as client:
                box = web_tools.WebToolBox(
                    search=web_tools.WebSearch(meter=self.meter, call=None), news=None,
                    fetcher=web_tools.Fetcher(resolve=resolve, client=client, clock=clock),
                    python_status=SandboxStatus(on=False, why="SYNTHETIC off"), python_gate=asyncio.Semaphore(1),
                    secrets=(), boundary=BOUNDARY,
                )
                conv = Conversation(system="SYNTHETIC system prompt", messages=[{"role": "user", "content": brief}])
                first = conv.input_bound(box.schemas())
                # (c) The money rule for the first turn: its worst case and the forecast's reserve, on B0.
                need = worst_turn_usd(first, limits.research_max_tokens) + final_reserve_usd(first, live, 1, limits)
                self.meter.question_cap = need + Decimal("0.01")
                with self.meter.shadow_question(main._question_tag(question)):
                    state = await run_research(conv, box, self.meter, limits, clock=clock, deadline=deadline,
                                               live_prompt_tokens=live, n_finals=1,
                                               complete=self.complete_with(model))
                    room = self.meter.question_room()
                    after = conv.input_bound(box.schemas())
                    text = await final_turn(conv, LIVE_PROMPT, box, self.meter, limits, clock=clock,
                                            deadline=deadline, complete=self.complete_with(model))
                return conv, state, text, room, after

        conv, state, text, room, after = run_virtual(go(), VirtualTimeLoop(start=START))
        self.assertEqual((state.turns, state.tool_calls, state.stop_reason), (1, 6, "money"))
        results = [m["content"] for m in tool_messages(conv.messages)]
        self.assertEqual(results.count(KEPT_FOR_FORECAST), 5)
        self.assertEqual([entry["kind"] for entry in state.tool_log], ["ok"] + ["money"] * 5)
        self.assertGreaterEqual(room, final_reserve_usd(after, live, 1, limits))
        self.assertEqual(state.rolled_back, 0)
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_the_forecasts_reserve_and_a_turns_worst_case_from_their_parts(self):
        """
        T1: the forecast's reserve is the first final's worst case on B + L, its parse, and for each further final
        of a conditional extra_final_usd and a parse; a research turn's worst case is B and 6,000 output tokens.
        (c) (B + L) x US$0.000004 x 1.25 in, 10,000 x US$0.00002 out, US$0.02 a parse and US$0.15 a further final
        (rule: the price list and LoopLimits).
        """
        limits = LoopLimits()
        expected = {
            (0, 0, 1): "0.22", (0, 0, 4): "0.73", (0, 12_000, 1): "0.28", (0, 12_000, 4): "0.79",
            (20_000, 0, 1): "0.32", (20_000, 0, 4): "0.83", (20_000, 12_000, 1): "0.38", (20_000, 12_000, 4): "0.89",
        }
        for (bound, live, finals), usd in expected.items():
            with self.subTest(bound=bound, live=live, finals=finals):
                self.assertEqual(final_reserve_usd(bound, live, finals, limits), Decimal(usd))
        # (c) 20,000 x US$0.000005 + 6,000 x US$0.00002, and 6,000 x US$0.00002 with no input.
        self.assertEqual(worst_turn_usd(20_000, limits.research_max_tokens), Decimal("0.22"))
        self.assertEqual(worst_turn_usd(0, limits.research_max_tokens), Decimal("0.12"))

    def test_a_final_is_sent_with_the_largest_max_tokens_the_room_holds(self):
        """
        C1, final_max_tokens_for. On an input bound of 20,000 (SYNTHETIC) a final's worst case is US$0.30 at
        10,000 output tokens and US$0.22 at the floor of 6,000 (c: US$0.000005 an input token at the write price,
        US$0.00002 an output token), and a parse is planned at US$0.02 (e). So a final goes out with 10,000 when
        the room holds US$0.32; with the largest max_tokens that fits the room less the parse when the room is
        short by up to US$0.08 (c: 4,000 x US$0.00002); and with 10,000 again, which the meter refuses, when it is
        short by more. A floor under 1 counts as 1, so no final goes out with max_tokens under 1. Over a grid of
        bounds and rooms, what it sends is always one of those three.
        """
        limits = LoopLimits()
        expected = {"0.5": 10_000, "0.32": 10_000, "0.31": 9_500, "0.3099999": 9_499, "0.24": 6_000,
                    "0.2399999": 10_000, "0": 10_000}
        for room, tokens in expected.items():
            with self.subTest(room=room):
                self.assertEqual(final_max_tokens_for(20_000, Decimal(room), limits), tokens)
        # A floor above final_max_tokens leaves nothing to lower to.
        self.assertEqual(final_max_tokens_for(20_000, Decimal("0.31"), LoopLimits(final_floor_tokens=12_000)), 10_000)
        # A floor of 0 counts as 1 (c: US$0.10 of input and a parse leave room for 1 output token at US$0.12002, and
        # for 0 at US$0.12001, so that room sends 10,000, which the meter refuses).
        no_floor = LoopLimits(final_floor_tokens=0)
        self.assertEqual(final_max_tokens_for(20_000, Decimal("0.12002"), no_floor), 1)
        self.assertEqual(final_max_tokens_for(20_000, Decimal("0.12001"), no_floor), 10_000)

        def worst(bound, tokens):
            return worst_case_cached_call_cost(LOOP_MODEL, bound, tokens)

        for bound in (0, 1_000, 33_229, 150_000):
            for mils in range(0, 1201, 3):
                room = Decimal(mils) / 1000 + Decimal("0.0000007")
                with self.subTest(bound=bound, room=room):
                    sent = final_max_tokens_for(bound, room, limits)
                    budget = room - limits.parse_reserve_usd
                    if sent == limits.final_max_tokens:
                        floor = worst(bound, limits.final_floor_tokens)
                        self.assertTrue(worst(bound, sent) <= budget or floor > budget)
                    else:
                        self.assertTrue(limits.final_floor_tokens <= sent < limits.final_max_tokens)
                        self.assertLessEqual(worst(bound, sent), budget)
                        self.assertGreater(worst(bound, sent + 1), budget)

    def test_long_question_text_with_research_at_its_worst_case_keeps_the_forecast(self):
        """
        T1: a binary question with 4 text fields of 7,400 characters (SYNTHETIC), each research call billed its
        whole worst case on its byte bound. Every research call starts with room for its turn and for the
        forecast's reserve, both on its bound (plan P0); nothing is rolled back or refused, and the forecast is made.
        """
        def field_of(sentence):
            return (sentence * (7400 // len(sentence) + 1))[:7400]

        question = binary_question().model_copy(update={
            "question_text": field_of("Will the SYNTHETIC agency's winter report show a larger harvest? "),
            "background_info": field_of("SYNTHETIC background sentence about the agency and its reports. "),
            "resolution_criteria": field_of("SYNTHETIC criteria sentence that says how the question resolves. "),
            "fine_print": field_of("SYNTHETIC fine print sentence with one more condition. "),
        })

        class WorstModel(ScriptedModel):
            """Bills each research call its whole worst case on the request's byte bound (expected_bound)."""

            def response(self, reply, kwargs):
                if not self.is_final(kwargs):
                    reply.cost = str(worst_case_cached_call_cost(LOOP_MODEL, expected_bound(kwargs),
                                                                 kwargs["max_tokens"]))
                return super().response(reply, kwargs)

        rooms = []
        reserve = self.meter.reserve_call

        def recording_reserve(amount, model, purpose):
            if purpose == "shadow_research":
                rooms.append(self.meter.question_room())
            return reserve(amount, model, purpose)

        self.meter.reserve_call = recording_reserve
        run = self.forecast(question, WorstModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")])))
        self.assertIsNotNone(run.answer)
        self.assertEqual((run.state.stop_reason, run.state.rolled_back), ("money", 0))
        self.assertEqual(self.spend_lines("call_refused"), [])
        live = live_prompt_bound_for(question, run.brief)
        limits = LoopLimits()
        bounds = [call["bound"] for call in run.state.calls if call["purpose"] == "shadow_research"]
        self.assertGreaterEqual(len(bounds), 2)
        self.assertEqual(len(rooms), len(bounds))
        for room, bound in zip(rooms, bounds):
            self.assertGreaterEqual(room, worst_turn_usd(bound, limits.research_max_tokens)
                                    + final_reserve_usd(bound, live, 1, limits))

    def test_the_conditional_keeps_room_for_four_finals(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        _, one, *_ = self.research_then_final(model, final=False)
        self.meter = shadow_meter(log_path="out/four.jsonl")
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        _, four, *_ = self.research_then_final(model, finals=4, final=False)
        self.assertEqual(one.stop_reason, "money")
        self.assertEqual(four.stop_reason, "money")
        self.assertLess(four.turns, one.turns)

    def test_a_conditionals_last_part_is_sent_with_less_rather_than_refused(self):
        """
        C1, end to end: each research call books a SYNTHETIC US$0.105 until the money stops the research, then
        each of the four finals is billed with its whole input bound as cache writes and 4,000 output tokens
        (SYNTHETIC), about US$0.24 to 0.25 a part (c). That leaves part 4 about US$0.35 (m on fakes), under its
        worst case at 10,000 output tokens, about US$0.37 (c). At a612d0b the meter refused part 4 and the
        conditional got no forecast. Now parts 1 to 3 go out whole, part 4 goes out with the largest max_tokens
        whose worst case fits the room less a parse, from the floor of 6,000 (e), and every final reserves the
        worst case of the max_tokens it sends.
        """
        class WriteModel(ScriptedModel):
            """Bills each final its whole input bound (expected_bound) as cache writes and 4,000 output tokens."""

            def response(self, reply, kwargs):
                if self.is_final(kwargs):
                    bound = expected_bound(kwargs)
                    reply.usage = (bound, 0, bound, 4000)
                return super().response(reply, kwargs)

        reserved = []
        reserve = self.meter.reserve_call

        def recording_reserve(amount, model, purpose):
            if purpose == "shadow_final":
                reserved.append((amount, self.meter.question_room()))
            return reserve(amount, model, purpose)

        self.meter.reserve_call = recording_reserve
        model = WriteModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.105"))
        run = self.forecast(conditional_question(), model)
        self.assertEqual(run.state.stop_reason, "money")
        self.assertIsNotNone(run.answer)
        self.assertEqual(sorted(run.answer.payloads), [5011, 5012, 5013, 5014])
        self.assertEqual(self.spend_lines("call_refused"), [])
        limits = LoopLimits()
        sent = [request["max_tokens"] for request in model.final_requests]
        self.assertEqual(sent[:3], [limits.final_max_tokens] * 3)
        self.assertTrue(limits.final_floor_tokens <= sent[3] < limits.final_max_tokens, sent)
        self.assertEqual([call["max_tokens"] for call in run.state.calls if call["purpose"] == "shadow_final"], sent)
        self.assertEqual(len(reserved), 4)
        for request, (amount, _) in zip(model.final_requests, reserved):
            self.assertEqual(amount,
                             worst_case_cached_call_cost(LOOP_MODEL, expected_bound(request), request["max_tokens"]))
        # Part 4 at 10,000 would not fit at all (the meter refused it), and what it sends is the most that fits.
        bound, room = expected_bound(model.final_requests[3]), reserved[3][1]
        budget = room - limits.parse_reserve_usd
        self.assertGreater(worst_case_cached_call_cost(LOOP_MODEL, bound, limits.final_max_tokens), room)
        self.assertLessEqual(worst_case_cached_call_cost(LOOP_MODEL, bound, sent[3]), budget)
        self.assertGreater(worst_case_cached_call_cost(LOOP_MODEL, bound, sent[3] + 1), budget)
        booked = sum(Decimal(line["cap_basis_usd"]) for line in self.spend_lines())
        self.assertLessEqual(booked, Decimal("1.50"))

    def test_paid_tools_run_only_while_the_forecast_fits(self):
        """
        Four searches at a SYNTHETIC US$0.45 each in the first turn, which costs US$0.010 and leaves US$1.49
        (c). With the reply and four short answers on the input bound, the forecast's reserve is about US$0.28
        (c), and each search adds its price and 8,943 tokens of result (c, about US$0.045): the first needs
        about US$0.78 and the second about US$1.27, which fit; the third would need about US$1.77. So 2 run and
        2 are kept for the forecast.
        """
        toolbox = FakeToolBox(self.meter, prices={"search_web": Decimal("0.45")})
        model = ScriptedModel([Reply(calls=[search("a"), search("b"), search("c"), search("d")]),
                               Reply(text="SYNTHETIC notes.")])
        conv, state, *_ = self.research_then_final(model, toolbox)
        results = [m["content"] for m in tool_messages(conv.messages)]
        self.assertEqual(len(toolbox.runs), 2)
        self.assertEqual(results.count(KEPT_FOR_FORECAST), 2)
        self.assertEqual(state.tool_calls, 4)
        self.assertEqual(state.tool_counts["search_web"], 2)
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_a_question_without_room_for_a_turn_stops_before_any_call(self):
        model = ScriptedModel()

        async def go():
            clock = asyncio.get_running_loop().time
            meter = shadow_meter(log_path="out/tight.jsonl")
            meter.question_cap = Decimal("0.30")
            conv = Conversation(system="SYNTHETIC", messages=[{"role": "user", "content": "SYNTHETIC brief"}])
            question = binary_question()
            with meter.shadow_question(main._question_tag(question)):
                return await run_research(conv, FakeToolBox(meter), meter, LoopLimits(), clock=clock,
                                          deadline=clock() + 1200, live_prompt_tokens=2000, n_finals=1,
                                          complete=self.complete_with(model))

        state = run_virtual(go(), VirtualTimeLoop(start=START))
        # (c) A turn needs its worst case and the forecast's reserve: with no input at all, 6,000 and 10,000
        # output tokens at US$0.00002 and the parse's US$0.02, US$0.34, over the cap of US$0.30.
        self.assertEqual(state.stop_reason, "money")
        self.assertEqual(model.requests, [])

    def test_a_count_above_the_bound_stops_the_research(self):
        """
        The tripwire: the first research call reports, with a matching list cost, 1,000 (rule, SYNTHETIC) input
        tokens more than the bound it reserved on. An assumption of the bound failed, so the reply goes, the
        research stops ("bound") with BoundBroken and no number in the public log, and the forecast is still
        made.
        """
        question = binary_question()
        toolbox = FakeToolBox(self.meter)
        brief = build_brief(question, now=NOW)
        first = Conversation(system="SYNTHETIC system prompt",
                             messages=[{"role": "user", "content": brief}]).input_bound(toolbox.schemas())
        model = ScriptedModel([Reply(calls=[search()], usage=(first + 1000, 0, 0, 300))])
        with self.assertLogs("agent_loop", level="ERROR") as logs:
            conv, state, text, room, context, _ = self.research_then_final(model, toolbox, question=question)
        self.assertEqual(logs.output, ["ERROR:agent_loop:A loop call counted more input tokens than its bound "
                                       "(BoundBroken)"])
        self.assertFalse(any(character.isdigit() for line in logs.output for character in line))
        self.assertEqual((state.stop_reason, state.errors, state.rolled_back, state.turns, state.tool_calls),
                         ("bound", ["BoundBroken"], 1, 0, 0))
        self.assertEqual(conv.messages, [{"role": "user", "content": brief}])
        self.assertEqual(toolbox.runs, [])
        self.assertEqual([(c["purpose"], c["bound"], c["prompt_tokens"]) for c in state.calls],
                         [("shadow_research", first, first + 1000)])
        # The count is still a count: the forecast's bound starts from it.
        self.assertEqual(context, first + 1000)
        self.assertGreaterEqual(room, final_reserve_usd(context, live_prompt_bound_for(question, brief), 1,
                                                        LoopLimits()))
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_after_any_research_the_forecast_fits(self):
        """
        However the research goes, what the question has left when it stops holds the forecast's reserve on the
        conversation's input bound, for 1 final and for a conditional's 4: deep turns of 6 page parts, typical
        turns of a search and a page, long notes, replies near max_tokens with price-checked counts, and Chinese
        pages that the loop clips to result_bytes. Each turn costs a SYNTHETIC US$0.12, so the money ends each.
        """
        chinese = "".join(chr(0x4E00 + (n * 37) % 2000) for n in range(6000))  # (c) 18,000 bytes as UTF-8

        def counted(calls, completion):
            """A reply whose prompt count CountingModel sets, reported with its list cost."""
            return Reply(text="SYNTHETIC notes.", calls=calls, usage=(0, None, None, completion))

        class CountingModel(ScriptedModel):
            """Sets each reply's prompt count to a quarter of the request's characters (as the default does)."""

            def response(self, reply, kwargs):
                if reply.usage is not None:
                    prompt = max(10, len(json.dumps(kwargs["messages"], default=str)) // 4)
                    reply.usage = (prompt, *reply.usage[1:])
                return super().response(reply, kwargs)

        class PageBox(FakeToolBox):
            """FakeToolBox whose fetch_page returns a long Chinese page, as no WebToolBox would (it cuts its own)."""

            async def run(self, call, *, deadline, keep, retry_by):
                result = await super().run(call, deadline=deadline, keep=keep, retry_by=retry_by)
                if call.name == "fetch_page":
                    result = ToolResult(text=chinese, ok=True, kind="fetch_page")
                return result

        scenarios = {
            "deep": (lambda n: Reply(calls=[fetch(f"https://example.org/{n}/{i}") for i in range(6)], cost="0.12"),
                     FakeToolBox),
            "typical": (lambda n: Reply(calls=[search(f"q{n}"), fetch(f"https://example.org/{n}")], cost="0.12"),
                        FakeToolBox),
            "long notes": (lambda n: Reply(text="SYNTHETIC notes, with a long account. " * 400,
                                           calls=[fetch(f"https://example.org/{n}")], cost="0.12"), FakeToolBox),
            "replies near max_tokens": (lambda n: counted(calls=[fetch(f"https://example.org/{n}")], completion=5900),
                                        FakeToolBox),
            "Chinese pages": (lambda n: Reply(calls=[fetch(f"https://example.org/{n}/{i}") for i in range(3)],
                                              cost="0.12"), PageBox),
        }
        question = binary_question()
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        for name, (then, box) in scenarios.items():
            for finals in (1, 4):
                with self.subTest(scenario=name, finals=finals):
                    self.meter = shadow_meter(log_path=f"out/{name}-{finals}.jsonl")
                    model = CountingModel(then=then)
                    toolbox = box(self.meter)
                    conv, state, text, room, context, _ = self.research_then_final(
                        model, toolbox, question=question, finals=finals)
                    self.assertEqual(state.stop_reason, "money")
                    self.assertGreaterEqual(room, final_reserve_usd(context, live, finals, LoopLimits()))
                    self.assertEqual(text, live_answer(LIVE_PROMPT))
                    self.assertEqual(self.spend_lines("call_refused"), [])
                    # The plan holds the first final's whole worst case, so it goes out whole (C1).
                    self.assertEqual([request["max_tokens"] for request in model.final_requests],
                                     [LoopLimits().final_max_tokens])
                    for message in tool_messages(conv.messages):
                        self.assertLessEqual(max_form_bytes(json.dumps(message["content"], ensure_ascii=False)),
                                             LoopLimits().result_bytes)

    def test_send_once_llm_reserves_the_byte_bound_at_the_write_price(self):
        """
        The shadow's parser (a SendOnceLlm) checks and reserves each try on the bytes of its prompt in their
        largest form (spend.prompt_bound), every prompt token at the cache-write price. Through the real
        litellm.acompletion (shadow_fakes.litellm_offline) with the first try dropped: invoke's check and both
        tries' reservations, each the same, and the prompt sent as one user message. The live parser
        (MeteredLlm) checks and reserves for the same prompt what it did at b4cb94c: spend.estimate_tokens at
        the list price.
        """
        from unittest import mock

        import metered_llm

        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")
        body = openrouter_body(main.HELPER_MODEL, "Probability: 35%")
        prefix = "SYNTHETIC: read the probability. "  # (c) 33 characters
        prompts = {
            # (c) 2 quotes + 33 + 3 bytes for each of 3,000 characters + 40 framing = 9,075 tokens, against the live
            # estimate of 3,033 / 3 + 50 = 1,061: (9,075 x 1.25e-7 + 4,000 x 5e-7) and (1,061 x 1e-7 + 4,000 x 5e-7).
            "CJK": (prefix + "".join(chr(0x4E00 + (n * 37) % 2000) for n in range(3_000)),
                    Decimal("0.003134375"), Decimal("0.0021061")),
            # (c) 2 + 33 + 33 bytes for each of 300 characters (NFKD) + 40 = 9,975 tokens, against 333 / 3 + 50 = 161.
            "U+FDFA": (prefix + "\ufdfa" * 300, Decimal("0.003246875"), Decimal("0.0020161")),
        }

        def call(llms, prompt, drops, log):
            """The parser's invoke: the amounts its check asked for, each try's reservation, and the bodies sent."""
            meter = shadow_meter("12.00", log_path=log)
            parser = llms(meter)["parser"]
            checks, bodies = [], []
            check = meter.ensure_affordable

            def checked(amount, model, purpose):
                checks.append(amount)
                return check(amount, model, purpose)

            async def nap(seconds):
                return None

            async def go():
                with meter.shadow_question(main._question_tag(binary_question())):
                    return await parser.invoke(prompt)

            with litellm_offline(body, drops, bodies), mock.patch.object(meter, "ensure_affordable", checked), \
                    mock.patch.object(metered_llm, "nap", nap):
                self.assertEqual(asyncio.run(go()), "Probability: 35%")
            reserved = [Decimal(line["worst_case_usd"]) for line in self.read_jsonl(log)
                        if line.get("event") == "model_call"]
            return checks, reserved, bodies

        waits = metered_llm.CONNECTION_RETRY_WAITS
        for name, (prompt, shadow_usd, live_usd) in prompts.items():
            with self.subTest(name):
                shadow = worst_case_cached_call_cost(main.HELPER_MODEL, prompt_bound(prompt), main.HELPER_MAX_TOKENS)
                self.assertEqual(shadow, shadow_usd)
                checks, reserved, bodies = call(lambda meter: ShadowForecaster._metered_llms(meter, None, waits),
                                                prompt, 1, f"out/shadow-{len(prompt)}.jsonl")
                self.assertEqual((checks, reserved), ([shadow], [shadow, shadow]))
                self.assertEqual([sent["messages"] for sent in bodies], [[{"role": "user", "content": prompt}]] * 2)
                self.assertEqual([sent["max_tokens"] for sent in bodies], [main.HELPER_MAX_TOKENS] * 2)

                live = worst_case_call_cost(main.HELPER_MODEL, estimate_tokens(prompt), main.HELPER_MAX_TOKENS)
                self.assertEqual(live, live_usd)
                checks, reserved, _ = call(lambda meter: main.GlassEarthBot._metered_llms(meter), prompt, 0,
                                           f"out/live-{len(prompt)}.jsonl")
                self.assertEqual((checks, reserved), ([live], [live]))


class Bounds(LoopCase):
    """The input bound: price-checked counts as anchors, the prefix key, the byte cut, rollback and the records."""

    def recording(self):
        """Each reservation the meter makes from now on, as (amount, purpose)."""
        reserved = []
        reserve = self.meter.reserve_call

        def recording_reserve(amount, model, purpose):
            reserved.append((amount, purpose))
            return reserve(amount, model, purpose)

        self.meter.reserve_call = recording_reserve
        return reserved

    def first_bound(self, question=None, toolbox=None):
        """B0: the first research call's input bound in research_then_final, on bytes."""
        question = question or binary_question()
        toolbox = toolbox or FakeToolBox(self.meter)
        conv = Conversation(system="SYNTHETIC system prompt",
                            messages=[{"role": "user", "content": build_brief(question, now=NOW)}])
        return conv.input_bound(toolbox.schemas())

    def test_the_result_bound_the_answer_bound_and_the_clip(self):
        """
        (c) For a 45-character id, a tool message whose text takes result_bytes adds at most 9,114 tokens
        (result_bound) and the KEPT_FOR_FORECAST answer 171 (answer_bound): a run call can grow the bound by
        8,943 over its answer. clip_to_result_bytes leaves a text that fits as it is, and cuts one that does not
        to its longest start that fits with the note after it.
        """
        call_id = "toolu_" + "S" * 39
        limits = LoopLimits()
        self.assertEqual(len(call_id), 45)
        bounds = (agent_loop.result_bound(call_id, limits), agent_loop.answer_bound(call_id, KEPT_FOR_FORECAST))
        self.assertEqual(bounds, (9114, 171))
        short = "SYNTHETIC page text. " * 100
        self.assertEqual(agent_loop.clip_to_result_bytes(short, limits.result_bytes), short)
        for text in ("SYNTHETIC page text. " * 1000, "合成" * 3000, "ﷺ" * 1000, '"\\\x07' * 4000):
            with self.subTest(text=text[:3]):
                clipped = agent_loop.clip_to_result_bytes(text, limits.result_bytes)
                kept = clipped.removesuffix(agent_loop.CLIPPED)
                self.assertNotEqual(kept, clipped)
                self.assertTrue(text.startswith(kept))
                self.assertLessEqual(max_form_bytes(json.dumps(clipped, ensure_ascii=False)), limits.result_bytes)
                longer = text[: len(kept) + 1] + agent_loop.CLIPPED
                self.assertGreater(max_form_bytes(json.dumps(longer, ensure_ascii=False)), limits.result_bytes)
                message = {"role": "tool", "tool_call_id": call_id, "content": clipped}
                self.assertLessEqual(message_bound(message), agent_loop.result_bound(call_id, limits))

    def test_a_price_checked_count_anchors_the_next_bound(self):
        """
        The first research call reports its input count with the cache fields, all but 100 tokens of it
        written, and 350 output tokens, at their list cost: reading "i" (the count holds the writes). The second
        call reserves on that count, the reply's bytes and its 350 tokens, and the two answers' bytes (c).
        """
        first = self.first_bound()
        counted = first - 600
        reserved = self.recording()
        model = ScriptedModel([Reply(calls=[search(), fetch()], usage=(counted, 0, counted - 100, 350)),
                               Reply(text="SYNTHETIC notes.")])
        conv, state, *_ = self.research_then_final(model)
        key = prefix_key("SYNTHETIC system prompt", FakeToolBox(self.meter).schemas())
        self.assertEqual(conv.anchors, {1: (counted, key)})
        # The second reply reported no cache fields: it counts at the larger of its 200 tokens and max_tokens.
        self.assertEqual(conv.reply_tokens, {1: 350, 4: 6000})
        second = counted + message_bound(conv.messages[1]) + 350 + sum(map(message_bound, conv.messages[2:4]))
        research = [amount for amount, purpose in reserved if purpose == "shadow_research"]
        self.assertEqual(research, [worst_case_cached_call_cost(LOOP_MODEL, first, 6000),
                                    worst_case_cached_call_cost(LOOP_MODEL, second, 6000)])
        self.assertEqual([(call["bound"], call["reading"]) for call in state.calls], [(first, "i"), (second, "none")])

    def test_a_lower_count_does_not_replace_the_anchor(self):
        """
        Anchors only rise (G2): the second call reports, price-checked too, a count under the first's, so the
        first stays the anchor, and the third call reserves from it with each reply's 300 tokens (c).
        """
        first = self.first_bound()
        counted = first - 600
        reserved = self.recording()
        model = ScriptedModel([Reply(calls=[search()], usage=(counted, 0, counted - 100, 300)),
                               Reply(calls=[fetch()], usage=(counted - 50, counted - 200, 10, 300)),
                               Reply(text="SYNTHETIC notes.")])
        conv, state, *_ = self.research_then_final(model)
        key = prefix_key("SYNTHETIC system prompt", FakeToolBox(self.meter).schemas())
        self.assertEqual(conv.anchors, {1: (counted, key)})
        self.assertEqual([call["reading"] for call in state.calls], ["i", "i", "none"])
        third = counted + sum(map(message_bound, conv.messages[1:5])) + 300 + 300
        research = [amount for amount, purpose in reserved if purpose == "shadow_research"]
        self.assertEqual(research[2], worst_case_cached_call_cost(LOOP_MODEL, third, 6000))

    def test_a_research_count_under_one_token_for_8_bytes_is_not_taken(self):
        """
        T2: G3 through the loop. The first research reply reports 40 input tokens with 300 output tokens at their
        list cost (SYNTHETIC), under one token for 8 bytes (e) of its request, so it is no count: the reading is
        "g3", no anchor is kept, and the second call reserves on bytes, the reply at max_tokens (6,000, rule).
        """
        first = self.first_bound()
        reserved = self.recording()
        model = ScriptedModel([Reply(calls=[search()], usage=(40, 0, 30, 300)), Reply(text="SYNTHETIC notes.")])
        conv, state, *_ = self.research_then_final(model)
        self.assertGreater(g3_bytes(model.requests[0]["messages"]), 40 * 8)
        self.assertEqual([call["reading"] for call in state.calls], ["g3", "none"])
        self.assertEqual((conv.anchors, conv.reply_tokens), ({}, {1: 6000, 3: 6000}))
        second = first + message_bound(conv.messages[1]) + 6000 + message_bound(conv.messages[2])
        research = [amount for amount, purpose in reserved if purpose == "shadow_research"]
        self.assertEqual(research, [worst_case_cached_call_cost(LOOP_MODEL, first, 6000),
                                    worst_case_cached_call_cost(LOOP_MODEL, second, 6000)])

    def test_a_stray_final_count_under_one_token_for_8_bytes_is_not_taken(self):
        """
        T2: the final's first reply is a stray tool call reporting 40 input tokens with 400 output tokens at their
        list cost (SYNTHETIC), under one token for 8 bytes (e) of its request: attempt 2 reserves on its request's
        bytes, the stray reply at max_tokens (10,000, rule), and the forecast is made.
        """
        model = ScriptedModel(
            [Reply(calls=[search()]), Reply(text="SYNTHETIC notes.")],
            final=lambda prompt, n: (Reply(calls=[search()], usage=(40, 0, 30, 400)) if n == 1
                                     else Reply(text=live_answer(prompt))))
        reserved = self.recording()
        conv, state, text, *_ = self.research_then_final(model)
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        self.assertGreater(g3_bytes(model.final_requests[0]["messages"]), 40 * 8)
        # expected_bound counts each reply sent back at 6,000; the stray reply counts at 10,000 (c: 4,000 more).
        on_bytes = expected_bound({**model.final_requests[1], "tools": FakeToolBox(self.meter).schemas()}) + 4000
        finals = [amount for amount, purpose in reserved if purpose == "shadow_final"]
        self.assertEqual(finals[1], worst_case_cached_call_cost(LOOP_MODEL, on_bytes, 10_000))

    def test_a_stray_reply_on_a_shorter_final_goes_back_at_the_max_tokens_it_was_sent_with(self):
        """
        C1: with a SYNTHETIC cap that holds no research turn, the final's attempt 1 goes out with 9,000 max_tokens
        of 10,000, calls a tool and reports a count that is not taken (as in T2). Its reply then goes back at the
        max_tokens it was sent with (spend.measured_input: max(C, max_tokens), C = 100), not at 10,000, so
        attempt 2 reserves on its request's bytes with the stray reply at 9,000 tokens (c), at its own max_tokens.
        """
        def final(prompt, n):
            return Reply(calls=[search()], usage=(40, 0, 30, 100)) if n == 1 else Reply(text=live_answer(prompt))

        schemas = FakeToolBox(self.meter).schemas()
        # A dry run under a cap that holds no research turn (c) gives attempt 1's bound, on bytes.
        self.meter = shadow_meter(log_path="out/dry.jsonl")
        self.meter.question_cap = Decimal("0.30")
        dry = ScriptedModel([])
        self.research_then_final(dry)
        bound_1 = expected_bound({**dry.final_requests[0], "tools": schemas})
        # The real run's cap: attempt 1's worst case at 9,000 output tokens, and a parse (c).
        limits = LoopLimits()
        self.meter = shadow_meter(log_path="out/final.jsonl")
        self.meter.question_cap = worst_case_cached_call_cost(LOOP_MODEL, bound_1, 9000) + limits.parse_reserve_usd
        reserved = self.recording()
        model = ScriptedModel([], final=final)
        conv, state, text, *_ = self.research_then_final(model)
        self.assertEqual((state.stop_reason, state.turns, text), ("money", 0, live_answer(LIVE_PROMPT)))
        first, second = model.final_requests
        self.assertEqual(expected_bound({**first, "tools": schemas}), bound_1)
        self.assertEqual(first["max_tokens"], 9000)
        self.assertTrue(limits.final_floor_tokens <= second["max_tokens"] < 9000, second["max_tokens"])
        # expected_bound counts the stray reply at 6,000; it goes back at 9,000 (c: 3,000 more).
        bound_2 = expected_bound({**second, "tools": schemas}) + 3000
        finals = [amount for amount, purpose in reserved if purpose == "shadow_final"]
        self.assertEqual(finals, [worst_case_cached_call_cost(LOOP_MODEL, bound_1, 9000),
                                  worst_case_cached_call_cost(LOOP_MODEL, bound_2, second["max_tokens"])])

    def caching_run(self, model, size):
        """
        run_research against a CachingModel, with fetch_page pages of `size` characters (SizedPages), as the
        verifier's probe ran it: (conversation, state, [(upto, bound)] of each research request).
        """
        question = binary_question()
        brief = build_brief(question, now=NOW)
        limits = LoopLimits()
        sent = []

        async def complete(*args, **kwargs):
            sent.append((len(kwargs["messages"]) - 1, kwargs["input_bound"]))
            return await metered_completion(*args, acompletion=model, **kwargs)

        async def go():
            clock = asyncio.get_running_loop().time
            conv = Conversation(system="SYNTHETIC system prompt. " * 40, messages=[{"role": "user", "content": brief}])
            with self.meter.shadow_question(main._question_tag(question)):
                state = await run_research(conv, SizedPages(self.meter, size), self.meter, limits, clock=clock,
                                           deadline=clock() + limits.wall_s,
                                           live_prompt_tokens=live_prompt_bound_for(question, brief), n_finals=1,
                                           complete=complete)
            return conv, state

        conv, state = run_virtual(go(), VirtualTimeLoop(start=START))
        return conv, state, sent

    def test_reading_iv_pads_its_count_but_trips_only_on_a_floor(self):
        """
        M2: reading "iv" pads its count, so it can pass the bound while the true count is inside it. The
        tripwire reads the floor instead: the largest other reading that fits the cost, or P. Two cases from the
        verifier's probe, against a SYNTHETIC caching provider whose true count is always inside the bound: the
        write count left out, a first turn of 5,950 thinking tokens (rule, SYNTHETIC) and a page of 600
        characters; and every field exact, with turn 4's first try processed upstream and lost to a 502, so its
        retry reads the whole prefix (c = P, w 0). Each ends "done", with no BoundBroken and no turn rolled
        back, and the padded count anchors the next bound (an over-count, so no reservation shrinks).
        """
        def plan(turns, *, base="https://example.org"):
            return [Reply(calls=[fetch(f"{base}/{kind}-{k}-{j}") for j in range(n)], usage=(0, 0, 0, completion))
                    for k, (n, kind, completion) in enumerate(turns)]

        cases = {
            "writes not reported": (CachingModel(plan([(1, "page", 5950), (1, "page", 1500), (1, "page", 1500)]),
                                                 report_writes=False), 600, None),
            "exact fields, a processed try lost": (
                CachingModel(plan([(3, "big", 1500), (3, "big", 1500), (1, "page", 1500), (1, "page", 1500)]),
                             lose=(4,)), 300, 3),
        }
        for name, (model, size, retried) in cases.items():
            with self.subTest(name):
                self.meter = shadow_meter(log_path=f"out/floor-{size}.jsonl")
                conv, state, sent = self.caching_run(model, size)
                self.assertEqual((state.stop_reason, state.errors, state.rolled_back), ("done", [], 0))
                # One research call each (a lost try and its retry are one call), and each answered request's true
                # count inside its call's bound.
                self.assertEqual(len(sent), len(state.calls))
                self.assertEqual(len(model.true), len(state.calls))
                for (upto, bound), call, true in zip(sent, state.calls, model.true):
                    self.assertEqual(call["bound"], bound)
                    self.assertLessEqual(true, bound)
                # The padded count passed its request's bound and still became the next anchor.
                padded = [upto for (upto, bound), call in zip(sent, state.calls)
                          if call["reading"] == "iv" and conv.anchors.get(upto, (0,))[0] > bound]
                self.assertTrue(padded)
                if retried is not None:
                    self.assertEqual(len(model.requests), len(sent) + 1)
                    self.assertEqual(padded, [sent[retried][0]])

    def test_an_anchor_counts_only_under_the_same_system_and_tools(self):
        schemas = FakeToolBox(self.meter).schemas()
        conv = Conversation(system="SYNTHETIC system prompt", messages=[{"role": "user", "content": "SYNTHETIC brief"}])
        request = conv.request_messages()
        response = ScriptedModel().response(Reply(text="SYNTHETIC notes.", usage=(500, 0, 400, 100)),
                                            {"model": LOOP_MODEL, "messages": request})
        conv.messages.append(agent_loop.replay_message(response))
        basis = conv.note_reply(1, response, schemas=schemas, max_tokens=6000, request_bytes=g3_bytes(request),
                                bound=10_000)
        self.assertEqual(basis, ("anchored", "i"))
        self.assertEqual(conv.anchors, {1: (500, prefix_key(conv.system, schemas))})
        reply = message_bound(conv.messages[1]) + 100
        self.assertEqual(conv.input_bound(schemas), 500 + reply)

        def from_bytes(system, tools):
            return (message_bound({"role": "system", "content": system}) + tools_bound(tools)
                    + message_bound(conv.messages[0]) + reply)

        # Other tools, or another system prompt: the bound starts from the bytes.
        self.assertEqual(conv.input_bound(schemas[:1]), from_bytes(conv.system, schemas[:1]))
        self.assertEqual(conv.input_bound([]), from_bytes(conv.system, []))
        moved = Conversation(system="SYNTHETIC other system prompt", messages=conv.messages, anchors=conv.anchors,
                             reply_tokens=conv.reply_tokens)
        self.assertEqual(moved.input_bound(schemas), from_bytes(moved.system, schemas))

    def admission_turn(self, calls):
        """
        T4: a research turn asking for `calls`, billed its whole worst case on B0 (SYNTHETIC), and a dry run with
        room to spare, which writes every answer as the loop does: (question, live prompt bound, B0, the turn's
        cost, a script of the turn and its notes, the dry run's conversation).
        """
        question = binary_question()
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        first = self.first_bound(question)
        turn = worst_turn_usd(first, LoopLimits().research_max_tokens)

        def script():
            return ScriptedModel([Reply(calls=calls, cost=str(turn)), Reply(text="SYNTHETIC notes.")])

        self.meter.question_cap = Decimal("10")
        conv, *_ = self.research_then_final(script(), question=question, final=False)
        return question, live, first, turn, script, conv

    def test_admission_counts_every_answer_known_before_anything_runs(self):
        """
        T4: a turn of 8 calls: 4 candidates (2 searches, 2 fetches), a search with bad arguments, an unknown tool
        and 2 over the 6 a turn (rule), not run. The cap is US$0.000001 under the turn and the forecast's reserve
        on the admission floor: B0, the reply's bytes and 6,000 tokens (rule), each candidate's KEPT_FOR_FORECAST
        answer and the other four answers. So the reply goes before anything runs, and the forecast is made.
        """
        calls = [search("a"), ("search_web", "{not json"), ("no_such_tool", {}), fetch("https://example.org/1"),
                 search("b"), fetch("https://example.org/2"), search("c"), search("d")]
        candidates = {0, 3, 4, 5}
        question, live, first, turn, script, conv = self.admission_turn(calls)
        limits = LoopLimits()
        answers = tool_messages(conv.messages)[:len(calls)]
        floor = first + message_bound(conv.messages[1]) + limits.research_max_tokens + sum(
            agent_loop.answer_bound(message["tool_call_id"],
                                    KEPT_FOR_FORECAST if n in candidates else message["content"])
            for n, message in enumerate(answers))
        self.meter = shadow_meter(log_path="out/admission-floor.jsonl")
        toolbox = FakeToolBox(self.meter)
        self.meter.question_cap = turn + final_reserve_usd(floor, live, 1, limits) - Decimal("0.000001")
        conv, state, text, *_ = self.research_then_final(script(), toolbox, question=question)
        self.assertEqual((state.stop_reason, state.rolled_back, state.tool_calls, state.tool_log, toolbox.runs),
                         ("money", 1, 0, [], []))
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_admission_keeps_a_search_the_floor_cannot_hold(self):
        """
        T4: a turn of 4 searches. The cap is US$0.001 under the turn, one search's estimate (rule, the fake's),
        and the forecast's reserve on the floor (B0, the reply's bytes and 6,000 tokens, each search's
        KEPT_FOR_FORECAST answer) grown by one result to its bound. So no search runs, and the turn stays.
        """
        calls = [search("a"), search("b"), search("c"), search("d")]
        question, live, first, turn, script, conv = self.admission_turn(calls)
        limits = LoopLimits()
        ids = [message["tool_call_id"] for message in tool_messages(conv.messages)[:len(calls)]]
        floor = first + message_bound(conv.messages[1]) + limits.research_max_tokens + sum(
            agent_loop.answer_bound(call_id, KEPT_FOR_FORECAST) for call_id in ids)
        grow = agent_loop.result_bound(ids[0], limits) - agent_loop.answer_bound(ids[0], KEPT_FOR_FORECAST)
        self.meter = shadow_meter(log_path="out/admission-search.jsonl")
        toolbox = FakeToolBox(self.meter)
        self.meter.question_cap = (turn + toolbox.worst_case_usd("search_web")
                                   + final_reserve_usd(floor + grow, live, 1, limits) - Decimal("0.001"))
        conv, state, text, *_ = self.research_then_final(script(), toolbox, question=question)
        self.assertEqual((len(toolbox.runs), state.rolled_back), (0, 0))
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_a_free_call_is_kept_for_the_forecast_when_room_is_short(self):
        """
        Admission counts each call, free or paid: a page costs nothing, but its result could add 8,943 tokens
        (c, about US$0.045) to the forecast's input. The first turn leaves the forecast's reserve on B0 and
        US$0.054: the reply with the fetch's short answer fits in it (c: about US$0.032), with the page's result
        it would not (about US$0.077). So the fetch is kept for the forecast, and the forecast is made.
        """
        question = binary_question()
        toolbox = FakeToolBox(self.meter)
        first = self.first_bound(question, toolbox)
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        limits = LoopLimits()
        cap = worst_turn_usd(first, 6000) + final_reserve_usd(first, live, 1, limits) + Decimal("0.01")
        room = final_reserve_usd(first, live, 1, limits) + Decimal("0.054")
        self.meter.question_cap = cap
        model = ScriptedModel([Reply(calls=[fetch()], cost=str(cap - room))])
        conv, state, text, *_ = self.research_then_final(model, toolbox, question=question)
        self.assertEqual(toolbox.runs, [])
        self.assertEqual([m["content"] for m in tool_messages(conv.messages)], [KEPT_FOR_FORECAST])
        self.assertEqual([(entry["name"], entry["kind"]) for entry in state.tool_log], [("fetch_page", "money")])
        self.assertEqual((state.turns, state.tool_calls, state.stop_reason, state.rolled_back), (1, 1, "money", 0))
        # The window it fell in.
        floor = conv.input_bound(toolbox.schemas())
        call_id = conv.messages[2]["tool_call_id"]
        grow = agent_loop.result_bound(call_id, limits) - agent_loop.answer_bound(call_id, KEPT_FOR_FORECAST)
        self.assertEqual(grow, 8943)
        self.assertLessEqual(final_reserve_usd(floor, live, 1, limits), room)
        self.assertGreater(final_reserve_usd(floor + grow, live, 1, limits), room)
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_a_reply_that_leaves_no_room_for_the_forecast_is_rolled_back(self):
        """
        The first turn costs its whole worst case, so it leaves the forecast's reserve on B0 and US$0.01: under
        the reserve with the reply and its shortest answers (c: about US$0.034 more). The reply goes (the turn
        and its notes stay counted: it was paid), the research stops "money", and the forecast is made.
        """
        question = binary_question()
        brief = build_brief(question, now=NOW)
        toolbox = FakeToolBox(self.meter)
        first = self.first_bound(question, toolbox)
        live = live_prompt_bound_for(question, brief)
        limits = LoopLimits()
        turn = worst_turn_usd(first, 6000)
        self.meter.question_cap = turn + final_reserve_usd(first, live, 1, limits) + Decimal("0.01")
        model = ScriptedModel([Reply(text="SYNTHETIC notes before the calls.", calls=[search(), fetch()],
                                     cost=str(turn))])
        conv, state, text, room, context, _ = self.research_then_final(model, toolbox, question=question)
        self.assertEqual((state.stop_reason, state.rolled_back, state.turns, state.tool_calls), ("money", 1, 1, 0))
        self.assertEqual(state.notes, ["SYNTHETIC notes before the calls."])
        self.assertEqual(conv.messages, [{"role": "user", "content": brief}])
        self.assertEqual((toolbox.runs, state.tool_log), ([], []))
        self.assertEqual(context, first)
        self.assertGreaterEqual(room, final_reserve_usd(first, live, 1, limits))
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_whatever_ends_the_research_a_last_turn_that_leaves_no_room_goes(self):
        """
        The safety net (roll_back_until_final_fits): the second research turn ends the research ("done") with
        long notes, from a cap set so that turn just fits, and costs its whole worst case. That leaves the
        forecast's reserve on B1, the bound before the turn, and US$0.005 (c): under the reserve with the notes
        on the bound (c: their 22,500 bytes and 6,000 tokens of reasoning, about US$0.14 more). So the turn
        goes: its reply is dropped (its notes stay counted: it was paid), and the forecast fits and is made.
        """
        notes = "SYNTHETIC long notes on the harvest figures. " * 500

        def script(cost=None):
            return ScriptedModel([Reply(calls=[search()]), Reply(text=notes, cost=cost)])

        # A first run with room to spare gives B1: the second research call's bound.
        _, dry, *_ = self.research_then_final(script(), final=False)
        b1 = dry.calls[1]["bound"]
        question = binary_question()
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        limits = LoopLimits()
        turn = worst_turn_usd(b1, limits.research_max_tokens)
        self.meter = shadow_meter(log_path="out/safety-net.jsonl")
        # (c) The first call's US$0.010, the search's US$0.02, the second turn's need on B1, and US$0.005.
        self.meter.question_cap = (Decimal("0.010") + Decimal("0.02") + turn + final_reserve_usd(b1, live, 1, limits)
                                   + Decimal("0.005"))
        conv, state, text, room, context, _ = self.research_then_final(script(str(turn)), question=question)
        self.assertEqual((state.stop_reason, state.rolled_back, state.turns, state.tool_calls), ("done", 1, 2, 1))
        self.assertEqual(state.notes, [notes.strip()])
        self.assertEqual([message["role"] for message in conv.messages], ["user", "assistant", "tool"])
        self.assertEqual(context, b1)
        self.assertGreaterEqual(room, final_reserve_usd(b1, live, 1, limits))
        self.assertLess(room, final_reserve_usd(b1, live, 1, limits) + Decimal("0.01"))
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_two_rollbacks_drop_every_count_above_and_growth_starts_from_the_kept_anchor(self):
        """
        T3: roll_back_to twice, from anchors at 1 and 3 (SYNTHETIC counts): only the anchor at 1 stays and no
        reply's tokens do, so after new messages the bound is the kept count, the new messages' bytes and 10,000
        tokens (rule) for the new reply, which has no count.
        """
        schemas = FakeToolBox(self.meter).schemas()
        key = prefix_key("SYNTHETIC system prompt", schemas)
        conv = Conversation(system="SYNTHETIC system prompt", messages=[
            {"role": "user", "content": "SYNTHETIC brief"},
            {"role": "assistant", "content": "SYNTHETIC reply one."},
            {"role": "tool", "tool_call_id": "call_1", "content": "SYNTHETIC answer one."},
            {"role": "assistant", "content": "SYNTHETIC reply two."},
            {"role": "tool", "tool_call_id": "call_2", "content": "SYNTHETIC answer two."},
        ], anchors={1: (900, key), 3: (1_200, key)}, reply_tokens={1: 300, 3: 300})
        conv.roll_back_to(3)
        conv.roll_back_to(1)
        self.assertEqual((conv.anchors, conv.reply_tokens), ({1: (900, key)}, {}))
        later = [{"role": "user", "content": "SYNTHETIC live prompt. " * 300},
                 {"role": "assistant", "content": "SYNTHETIC stray reply."},
                 {"role": "tool", "tool_call_id": "call_9", "content": "SYNTHETIC answer nine."}]
        conv.messages += later
        self.assertEqual(conv.input_bound(schemas), 900 + sum(map(message_bound, later)) + 10_000)

    def test_the_safety_net_drops_two_turns_when_it_must(self):
        """
        T3: roll_back_until_final_fits with room only for the forecast's reserve on the brief and US$0.0005
        (SYNTHETIC): one turn dropped is not enough, so it drops both, and the reserve then fits.
        """
        schemas = FakeToolBox(self.meter).schemas()
        limits = LoopLimits()
        brief = {"role": "user", "content": "SYNTHETIC brief"}
        conv = Conversation(system="SYNTHETIC system prompt", messages=[
            brief,
            {"role": "assistant", "content": "SYNTHETIC reply one."},
            {"role": "tool", "tool_call_id": "call_1", "content": "SYNTHETIC answer one."},
            {"role": "assistant", "content": "SYNTHETIC reply two."},
            {"role": "tool", "tool_call_id": "call_2", "content": "SYNTHETIC answer two."},
        ], reply_tokens={1: 6000, 3: 6000})
        b0 = Conversation(system="SYNTHETIC system prompt", messages=[brief]).input_bound(schemas)
        self.meter.question_cap = final_reserve_usd(b0, 2000, 1, limits) + Decimal("0.0005")
        state = agent_loop.LoopState(started=0.0, deadline=1.0)
        with self.meter.shadow_question(main._question_tag(binary_question())):
            agent_loop.roll_back_until_final_fits(conv, schemas, self.meter, 2000, 1, limits, state)
            room = self.meter.question_room()
        self.assertEqual((state.rolled_back, conv.messages), (2, [brief]))
        self.assertGreaterEqual(room, final_reserve_usd(conv.input_bound(schemas), 2000, 1, limits))

    def two_anchored_turns(self, log="out/two-rollbacks.jsonl"):
        """
        T3's run (SYNTHETIC counts and prices): turn 1 (a fetch) reports c1, 600 under B0, and turn 2 (a search)
        c3, 250 under B1, both price-checked. The cap leaves, after turn 2, the search's estimate, the forecast's
        reserve with the search's result at its bound, and US$0.001; the search then books more than its estimate,
        leaving (c) halfway between the reserve on c1 and the reserve on c3. Returns (question, live prompt bound,
        c1, research replies, toolbox); self.meter is the run's meter, logging to `log`.
        """
        question = binary_question()
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        limits = LoopLimits()
        c1 = self.first_bound(question) - 600
        usage_1 = (c1, 0, c1 - 100, 300)

        def replies(c3):
            return [Reply(calls=[fetch()], usage=usage_1), Reply(calls=[search()], usage=(c3, c1 - 100, 400, 300)),
                    Reply(text="SYNTHETIC notes.")]

        # A first run with room to spare gives B1, the second call's bound, and turn 2's reply and answer.
        conv, dry, *_ = self.research_then_final(ScriptedModel(replies(c1 + 300)), final=False)
        c3 = dry.calls[1]["bound"] - 250
        call_id = conv.messages[4]["tool_call_id"]
        floor = c3 + message_bound(conv.messages[3]) + 300 + agent_loop.answer_bound(call_id, KEPT_FOR_FORECAST)
        grow = agent_loop.result_bound(call_id, limits) - agent_loop.answer_bound(call_id, KEPT_FOR_FORECAST)
        estimate = FakeToolBox(self.meter).worst_case_usd("search_web")
        after_2 = estimate + final_reserve_usd(floor + grow, live, 1, limits) + Decimal("0.001")
        left = (final_reserve_usd(c1, live, 1, limits) + final_reserve_usd(c3, live, 1, limits)) / 2
        self.meter = shadow_meter(log_path=log)
        self.meter.question_cap = (after_2 + usage_cost(LOOP_MODEL, usage_1)
                                   + usage_cost(LOOP_MODEL, replies(c3)[1].usage))
        return question, live, c1, replies(c3), FakeToolBox(self.meter, spend={"search_web": after_2 - left})

    def test_a_tool_over_its_estimate_makes_the_net_drop_two_anchored_turns(self):
        """
        T3: after the search books over its estimate, the research stops "money" and the net drops both
        anchored turns: only the anchor at 1 (c1) stays, no reply's tokens do, and the forecast's reserve fits.
        """
        question, live, c1, replies, toolbox = self.two_anchored_turns()
        conv, state, _, room, context, _ = self.research_then_final(ScriptedModel(replies), toolbox,
                                                                     question=question, final=False)
        key = prefix_key("SYNTHETIC system prompt", toolbox.schemas())
        self.assertEqual([call["reading"] for call in state.calls], ["i", "i"])
        self.assertEqual((state.stop_reason, state.rolled_back, len(toolbox.runs)), ("money", 2, 2))
        self.assertEqual((conv.anchors, conv.reply_tokens), ({1: (c1, key)}, {}))
        self.assertGreaterEqual(room, final_reserve_usd(context, live, 1, LoopLimits()))

    def test_after_two_rollbacks_a_stray_final_reply_is_reserved_on_its_true_input(self):
        """
        T3: the same run, then the final with a live prompt of real size (SYNTHETIC filler). Attempt 1 reports a
        count 200 under its bound, mostly read, and calls a tool, so attempt 2 reserves from that count. Its
        reservation is at least the worst case on its true input (c: attempt 1's count, the stray reply and its
        answer) at the max_tokens it is sent with, and the question's booked total stays under its cap: with a
        short stray reply, and with a 1,000-token one followed by an uncached attempt 2 that writes its whole
        max_tokens (10,000, or less when the room holds less: C1). The SYNTHETIC prompt's bound passes the live
        prompt's bound L, which no live prompt does, so here attempt 1 also goes out with less than 10,000 (C1).
        """
        for name, completion, read_on_2, output_2 in (("short", 300, True, 300), ("long", 1_000, False, None)):
            with self.subTest(name):
                # A fresh meter and the class's complete_with for the dry run of each case.
                self.meter = shadow_meter(log_path=f"out/dry-{name}.jsonl")
                self.__dict__.pop("complete_with", None)
                question, live, c1, replies, toolbox = self.two_anchored_turns(f"out/final-{name}.jsonl")
                limits = LoopLimits()
                reserved = self.recording()
                model = ScriptedModel(replies)
                sent, tokens, counts = [], [], {}

                def final(prompt, n, completion=completion, read_on_2=read_on_2, output_2=output_2):
                    if n == 1:
                        # (c) 200 under attempt 1's bound: the kept anchor and the live prompt's bytes.
                        counts[1] = c1 + message_bound(unmarked(sent[-1][-1])) - 200
                        return Reply(calls=[search()], usage=(counts[1], counts[1] - 400, 400, completion))
                    cached = (counts[1] - 400, 400) if read_on_2 else (0, 0)
                    output = tokens[-1] if output_2 is None else output_2
                    return Reply(text=live_answer(prompt), usage=(counts[2], *cached, output))

                model.final = final

                async def complete(meter, model=model, sent=sent, tokens=tokens, counts=counts, **kwargs):
                    sent.append(kwargs["messages"])
                    tokens.append(kwargs["max_tokens"])
                    if 1 in counts and 2 not in counts:
                        # (c) Attempt 2's true input: attempt 1's count, the stray reply and its answer.
                        stray, answer = (unmarked(message) for message in kwargs["messages"][-2:])
                        counts[2] = counts[1] + message_bound(stray) + message_bound(answer)
                    return await metered_completion(meter, acompletion=model, **kwargs)

                self.complete_with = lambda _model, complete=complete: complete
                try:
                    self.research_then_final(model, toolbox, question=question,
                                             prompt=LIVE_PROMPT + " SYNTHETIC filler." * 300)
                except QuestionCapReached:
                    pass
                finals = [amount for amount, purpose in reserved if purpose == "shadow_final"]
                self.assertEqual(len(finals), 2)
                # tokens[-2:] are the final's two attempts (the research calls come first).
                self.assertTrue(limits.final_floor_tokens <= tokens[-2] < limits.final_max_tokens, tokens)
                self.assertTrue(limits.final_floor_tokens <= tokens[-1] <= limits.final_max_tokens, tokens)
                self.assertGreaterEqual(finals[1], worst_case_cached_call_cost(LOOP_MODEL, counts[2], tokens[-1]))
                booked = self.meter.question_cost(main._question_tag(question).question_id).cap_basis
                self.assertLessEqual(booked, self.meter.question_cap)

    def test_the_snapshot_keeps_the_anchor(self):
        """
        final_turn reserves from the research's anchor: the last research call's count, that reply's bytes and
        300 tokens, and the live prompt's bytes. A stray tool call in the final is counted too, so the second
        attempt reserves from the stray reply's count, its bytes and 400 tokens, and the answer's bytes (c).
        """
        first = self.first_bound()
        counts = (first - 600, first - 250, first + 150)
        reserved = self.recording()
        model = ScriptedModel(
            [Reply(calls=[search()], usage=(counts[0], 0, counts[0] - 100, 300)),
             Reply(text="SYNTHETIC notes.", usage=(counts[1], counts[0] - 100, 400, 300))],
            final=lambda prompt, n: (Reply(calls=[search()], usage=(counts[2], counts[1] - 100, 300, 400)) if n == 1
                                     else Reply(text=live_answer(prompt))),
        )
        conv, state, text, *_ = self.research_then_final(model)
        key = prefix_key("SYNTHETIC system prompt", FakeToolBox(self.meter).schemas())
        self.assertEqual(conv.anchors, {1: (counts[0], key), 3: (counts[1], key)})
        self.assertEqual(len(conv.messages), 4)
        attempt_1 = counts[1] + message_bound(conv.messages[3]) + 300 + message_bound(
            {"role": "user", "content": LIVE_PROMPT})
        sent = [unmarked(message) for message in model.final_requests[1]["messages"]]
        self.assertEqual([message["role"] for message in sent[-3:]], ["user", "assistant", "tool"])
        attempt_2 = counts[2] + message_bound(sent[-2]) + 400 + message_bound(sent[-1])
        finals = [amount for amount, purpose in reserved if purpose == "shadow_final"]
        self.assertEqual(finals, [worst_case_cached_call_cost(LOOP_MODEL, attempt_1, 10000),
                                  worst_case_cached_call_cost(LOOP_MODEL, attempt_2, 10000)])
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_live_prompt_bound_covers_every_type(self):
        """
        L (live_prompt_bound_for) is at least what the first final's live prompt takes as a message, for every
        question type, short and with long text fields, for multiple choice with 12 and 30 long options and
        with CJK, U+FDFA, zero-width and control-character options, and for a conditional whose child is
        multiple choice. The fake forecaster names each option exactly, so every forecast is made.
        """
        def field_of(sentence):
            """A SYNTHETIC text field of 7,400 characters."""
            return (sentence * (7400 // len(sentence) + 1))[:7400]

        long_fields = {
            "question_text": field_of("Will the SYNTHETIC agency's winter report show a larger harvest? "),
            "background_info": field_of("SYNTHETIC background sentence about the agency and its reports. "),
            "resolution_criteria": field_of("SYNTHETIC criteria sentence that says how the question resolves. "),
            "fine_print": field_of("SYNTHETIC fine print sentence with one more condition. "),
        }

        def lengthened(make):
            def build():
                question = make()
                if isinstance(question, ConditionalQuestion):
                    parts = {name: getattr(question, name).model_copy(update=long_fields)
                             for name in ("parent", "child", "question_yes", "question_no")}
                    return question.model_copy(update={**parts, **long_fields})
                return question.model_copy(update=long_fields)

            return build

        def choice(options):
            return lambda: multiple_choice_question().model_copy(update={"options": options})

        def conditional_with_a_choice_child():
            base = conditional_question()
            options = [f"SYNTHETIC outcome {i} " + "word " * 20 for i in range(8)]

            def as_choice(binary, **extra):
                return MultipleChoiceQuestion(
                    question_text=binary.question_text, options=options, id_of_post=binary.id_of_post,
                    id_of_question=binary.id_of_question, page_url=binary.page_url,
                    background_info=binary.background_info, resolution_criteria=binary.resolution_criteria,
                    fine_print=binary.fine_print, **extra)

            return base.model_copy(update={"child": as_choice(base.child),
                                           "question_yes": as_choice(base.question_yes, conditional_type="yes"),
                                           "question_no": as_choice(base.question_no, conditional_type="no")})

        cases = {**ALL_TYPES, **{f"{name}, long": lengthened(make) for name, make in ALL_TYPES.items()}}
        cases.update({
            "12 long options": choice([f"SYNTHETIC option {i} " + "word " * 30 for i in range(12)]),
            "30 long options": choice([f"SYNTHETIC option {i} " + "word " * 30 for i in range(30)]),
            "CJK options": choice([f"SYNTHETIC {i} " + "中文" * 40 for i in range(12)]),
            "U+FDFA options": choice([f"SYNTHETIC {i} " + "ﷺ" * 20 for i in range(12)]),
            "zero-width options": choice([f"SYNTHETIC {i} " + "​" * 60 for i in range(12)]),
            "control-character options": choice([f"SYNTHETIC {i} " + "\x07 " * 30 for i in range(12)]),
            "conditional, multiple choice child": conditional_with_a_choice_child,
        })
        for index, (name, make) in enumerate(cases.items()):
            with self.subTest(case=name):
                self.meter = shadow_meter(log_path=f"out/live-{index}.jsonl")
                question = make()
                parts = [question]
                if isinstance(question, ConditionalQuestion):
                    parts += [question.parent, question.child, question.question_yes, question.question_no]
                options = next((list(p.options) for p in parts if isinstance(p, MultipleChoiceQuestion)), None)

                def answer(prompt, n, options=options):
                    if options is None or "The options are: [" not in prompt:
                        return Reply(text=live_answer(prompt))
                    shares = [100 - 3 * (len(options) - 1)] + [3] * (len(options) - 1)
                    return Reply(text="SYNTHETIC reasons.\n" + "\n".join(
                        f"{option}: {share}%" for option, share in zip(options, shares)))

                model = ScriptedModel([Reply(calls=[search(), fetch()]), Reply(text="SYNTHETIC notes.")], final=answer)
                run = self.forecast(question, model)
                self.assertIsNotNone(run.answer)
                prompt = live_prompt_in(model.final_requests[0]["messages"])
                self.assertLessEqual(message_bound({"role": "user", "content": prompt}),
                                     live_prompt_bound_for(question, run.brief))

    def test_a_conditionals_options_count_in_l(self):
        """
        T5: options_bound reads a conditional's parts. With a multiple-choice child and conditional parts (30
        SYNTHETIC options of about 170 characters each, c), L is the brief's bound, one options list and
        LIVE_TEMPLATE_BYTES (rule). A multiple-choice parent counts the same way; Metaculus does not make one
        today (a condition is binary), so that case is a defence only.
        """
        options = [f"SYNTHETIC option {i} " + "word " * 30 for i in range(30)]
        one_list = max_form_bytes(json.dumps(str(list(options)), ensure_ascii=False))

        def as_choice(binary, **extra):
            return MultipleChoiceQuestion(
                question_text=binary.question_text, options=options, id_of_post=binary.id_of_post,
                id_of_question=binary.id_of_question, page_url=binary.page_url,
                background_info=binary.background_info, resolution_criteria=binary.resolution_criteria,
                fine_print=binary.fine_print, **extra)

        base = conditional_question()
        cases = {
            "choice child": base.model_copy(update={
                "child": as_choice(base.child), "question_yes": as_choice(base.question_yes, conditional_type="yes"),
                "question_no": as_choice(base.question_no, conditional_type="no")}),
            "choice parent, a defence": base.model_copy(update={"parent": as_choice(base.parent)}),
        }
        for name, question in cases.items():
            with self.subTest(name):
                brief = build_brief(question, now=NOW)
                self.assertEqual(agent_loop.options_bound(question), one_list)
                self.assertEqual(live_prompt_bound_for(question, brief),
                                 message_bound({"role": "user", "content": brief}) + one_list
                                 + agent_loop.LIVE_TEMPLATE_BYTES)

    def test_a_reply_with_no_count_adds_the_most_a_reply_can_add(self):
        """
        T6: an assistant message with no reply count recorded adds its bytes and UNKNOWN_REPLY_TOKENS, the largest
        max_tokens of any loop call (rule: main.FORECASTER_MAX_TOKENS, 10,000).
        """
        schemas = FakeToolBox(self.meter).schemas()
        brief = {"role": "user", "content": "SYNTHETIC brief"}
        reply = {"role": "assistant", "content": "SYNTHETIC reply with no count recorded."}
        bare = Conversation(system="SYNTHETIC system prompt", messages=[brief]).input_bound(schemas)
        conv = Conversation(system="SYNTHETIC system prompt", messages=[brief, reply])
        self.assertEqual(conv.input_bound(schemas) - bare, message_bound(reply) + main.FORECASTER_MAX_TOKENS)
        limits = LoopLimits()
        self.assertGreaterEqual(agent_loop.UNKNOWN_REPLY_TOKENS, max(limits.research_max_tokens,
                                                                     limits.final_max_tokens))

    def test_the_tripwire_trips_one_token_over_the_bound_and_not_at_it(self):
        """
        T7: the first research call reports, at its list cost, a count of its bound plus 1 (SYNTHETIC): the
        research stops "bound" with BoundBroken. A count at the bound does not trip, and the research ends "done".
        """
        for over in (1, 0):
            with self.subTest(over=over):
                self.meter = shadow_meter(log_path=f"out/tripwire-{over}.jsonl")
                first = self.first_bound()
                model = ScriptedModel([Reply(calls=[search()], usage=(first + over, 0, 0, 300)),
                                       Reply(text="SYNTHETIC notes.")])
                if over:
                    with self.assertLogs("agent_loop", level="ERROR") as logs:
                        _, state, *_ = self.research_then_final(model)
                    self.assertEqual(logs.output, ["ERROR:agent_loop:A loop call counted more input tokens than its "
                                                   "bound (BoundBroken)"])
                    self.assertEqual((state.stop_reason, state.errors), ("bound", ["BoundBroken"]))
                else:
                    with self.assertNoLogs("agent_loop", level="ERROR"):
                        _, state, *_ = self.research_then_final(model)
                    self.assertEqual((state.stop_reason, state.errors), ("done", []))

    def test_a_stray_final_count_over_its_bound_logs_bound_broken(self):
        """
        T8: the final's first reply is a stray tool call whose count, at its list cost, is its byte bound and 500
        (SYNTHETIC). The final turn logs BoundBroken once, with no number, and the forecast is still made.
        """
        toolbox = FakeToolBox(self.meter)
        schemas = toolbox.schemas()
        model = ScriptedModel([Reply(calls=[search()]), Reply(text="SYNTHETIC notes.")])

        def final(prompt, n):
            if n == 1:
                sent = [unmarked(message) for message in model.requests[-1]["messages"]]
                return Reply(calls=[search()], usage=(expected_bound({"messages": sent, "tools": schemas}) + 500,
                                                      0, 0, 400))
            return Reply(text=live_answer(prompt))

        model.final = final
        with self.assertLogs("agent_loop", level="ERROR") as logs:
            _, _, text, *_ = self.research_then_final(model, toolbox)
        self.assertEqual(logs.output, ["ERROR:agent_loop:A loop call counted more input tokens than its bound "
                                       "(BoundBroken)"])
        self.assertFalse(any(character.isdigit() for line in logs.output for character in line))
        self.assertEqual(text, live_answer(LIVE_PROMPT))

    def test_every_reservation_is_at_least_the_stand_in_count(self):
        """
        Each loop call's reserved input bound is at least what litellm's bundled stand-in tokenizer counts for
        its request, through research and the final, with pages of CJK, emoji, base64 and U+FDFA text and a
        run_python call of about 12,000 characters of code (SYNTHETIC). The fake model reports that count, all
        of it as cache writes, at its list cost, so later bounds start from earlier counts. It counts a request
        as design 2's harness does (e): 346 tokens of tool-use prompt, the tool list, each message's text and 7
        tokens of framing; and each reply sent back at its tool calls' JSON (raw or ASCII-escaped, whichever
        counts more), its text, its reasoning's text and its thinking (its 1,000 output tokens), 10 more and 20
        a tool call (M6). The stand-in is the tokenizer of earlier Claude models; the loop model's own is not
        public.
        """
        from tokenizers import Tokenizer

        path = Path(litellm.__file__).parent / "litellm_core_utils" / "tokenizers" / "anthropic_tokenizer.json"
        self.assertTrue(path.is_file(), f"litellm's bundled tokenizer is missing: {path}")
        tokenizer = Tokenizer.from_str(path.read_text(encoding="utf-8"))
        pages = {
            "https://example.org/cjk": "".join(chr(0x4E00 + (i * 97) % 20000) for i in range(6000)),
            "https://example.org/emoji": "".join(chr(0x1F300 + (i * 7) % 700) for i in range(3000)),
            "https://example.org/base64": base64.b64encode(bytes((i * 37 + 11) % 256 for i in range(12000))).decode(),
            "https://example.org/fdfa": "ﷺ" * 2000,
        }
        code = "".join(f"rows_{i} = [r for r in data if r['year'] == {1990 + i % 30}]\n" for i in range(250))
        counted, thinking = [], {}

        def tokens(text):
            return len(tokenizer.encode(text).ids)

        class StandInModel(ScriptedModel):
            def response(self, reply, kwargs):
                count = 346 + tokens(json.dumps(kwargs["tools"], ensure_ascii=False))
                for message in kwargs["messages"]:
                    if message.get("role") == "assistant":
                        calls = message.get("tool_calls") or []
                        count += max(tokens(json.dumps(calls, ensure_ascii=ascii, default=str))
                                     for ascii in (False, True))
                        count += tokens(message.get("content") or "") + 10 + 20 * len(calls)
                        for detail in message.get("reasoning_details") or []:
                            count += tokens(detail.get("text", "")) + thinking[detail["signature"]]
                    else:
                        count += tokens(text_of(message)) + 7
                signature = f"SYNTHETIC-{len(thinking):04d}-" + "s" * 40
                thinking[signature] = 1000
                reply.reasoning_details = [{"type": "reasoning.text", "text": "SYNTHETIC summary of the reasoning.",
                                            "signature": signature, "format": "anthropic-claude-v1", "index": 0}]
                counted.append(count)
                reply.usage = (count, 0, count, 1000)
                return super().response(reply, kwargs)

        class PageBox(FakeToolBox):
            async def run(self, call, *, deadline, keep, retry_by):
                await super().run(call, deadline=deadline, keep=keep, retry_by=retry_by)
                if call.name == "run_python":
                    return ToolResult(text="SYNTHETIC: 42 rows.", ok=True, kind="run_python")
                return ToolResult(text=pages[call.arguments["url"]], ok=True, kind="fetch_page")

        model = StandInModel([Reply(calls=[("run_python", {"code": code})]), Reply(calls=[fetch(url) for url in pages]),
                              Reply(calls=[fetch(url) for url in pages]), Reply(text="SYNTHETIC notes.")],
                             final=lambda prompt, n: (Reply(calls=[fetch(next(iter(pages)))]) if n == 1
                                                      else Reply(text=live_answer(prompt))))
        question = binary_question()
        toolbox = PageBox(self.meter, names=("search_web", "fetch_page", "read_document", "run_python"))
        brief = build_brief(question, now=NOW)
        limits = LoopLimits()

        async def go():
            clock = asyncio.get_running_loop().time
            deadline = clock() + limits.wall_s
            conv = Conversation(system="SYNTHETIC system prompt", messages=[{"role": "user", "content": brief}])
            with self.meter.shadow_question(main._question_tag(question)):
                state = await run_research(conv, toolbox, self.meter, limits, clock=clock, deadline=deadline,
                                           live_prompt_tokens=live_prompt_bound_for(question, brief), n_finals=1,
                                           complete=self.complete_with(model))
                text = await final_turn(conv, LIVE_PROMPT, toolbox, self.meter, limits, clock=clock,
                                        deadline=deadline, complete=self.complete_with(model), calls=state.calls)
            return state, text

        state, text = run_virtual(go(), VirtualTimeLoop(start=START))
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        self.assertEqual((state.stop_reason, state.errors, state.rolled_back, len(toolbox.runs)), ("done", [], 0, 9))
        self.assertEqual([call["purpose"] for call in state.calls], ["shadow_research"] * 4 + ["shadow_final"] * 2)
        self.assertGreater(len(code), 12_000)
        self.assertEqual(len(counted), len(state.calls))
        for call, count in zip(state.calls, counted):
            self.assertGreaterEqual(call["bound"], count)
        # Each count was taken (reading "i": the count holds the writes), so each later bound started from one.
        self.assertEqual({call["reading"] for call in state.calls}, {"i"})

    def test_loop_calls_are_recorded(self):
        """
        One record for each research call and each final attempt, with the 8 fields: whole numbers, None or
        codes, nothing else.
        """
        model = ScriptedModel([Reply(calls=[search(), fetch()], usage=(3000, 0, 2900, 300)),
                               Reply(text="SYNTHETIC notes.")],
                              final=lambda prompt, n: (Reply(calls=[search()]) if n == 1
                                                       else Reply(text=live_answer(prompt))))
        run = self.forecast(binary_question(), model)
        calls = run.state.calls
        self.assertEqual([(call["purpose"], call["max_tokens"]) for call in calls],
                         [("shadow_research", 6000), ("shadow_research", 6000), ("shadow_final", 10000),
                          ("shadow_final", 10000)])
        self.assertEqual([call["reading"] for call in calls], ["i", "none", "none", "none"])
        self.assertEqual({key: calls[0][key] for key in ("prompt_tokens", "cached", "cache_write", "completion")},
                         {"prompt_tokens": 3000, "cached": 0, "cache_write": 2900, "completion": 300})
        self.assertEqual((calls[1]["cached"], calls[1]["cache_write"], calls[1]["completion"]), (None, None, 200))
        for call in calls:
            self.assertEqual(set(call), {"purpose", "bound", "reading", "prompt_tokens", "cached", "cache_write",
                                         "completion", "max_tokens"})
            for name in ("bound", "prompt_tokens", "cached", "cache_write", "completion", "max_tokens"):
                self.assertTrue(call[name] is None or (type(call[name]) is int and call[name] >= 0), name)
        self.assertEqual(json.loads(json.dumps(calls)), calls)


class Prompts(LoopCase):
    def test_no_number_asked_before_research(self):
        model = ScriptedModel([Reply(calls=[search()]), Reply(calls=[fetch()]), Reply(text="SYNTHETIC notes.")])
        run = self.forecast(binary_question(), model)
        self.assertTrue(run.brief.endswith(BRIEF_END))
        research_indexes = [i for i, r in enumerate(model.requests) if not model.is_final(r)]
        final_indexes = [i for i, r in enumerate(model.requests) if model.is_final(r)]
        self.assertEqual(len(research_indexes), 3)
        self.assertLess(max(research_indexes), min(final_indexes))
        for index in research_indexes:
            sent = "\n".join(text_of(m) for m in model.requests[index]["messages"])
            for asked in ("Probability: ZZ%", "Percentile 10", LIVE_PROMPT_MARK, "The last thing you write",
                          "Base rate: XX%", "final answer"):
                self.assertNotIn(asked, sent)

    def test_prompt_rules_present_and_dropped(self):
        tools = ["search_web", "fetch_page", "read_document"]
        without = build_system_prompt("2026-12-14", tool_names=tools, python_on=False)
        with_python = build_system_prompt("2026-12-14", tool_names=tools + ["run_python"], python_on=True)
        for prompt in (without, with_python):
            self.assertIn("Today is 2026-12-14 (UTC).", prompt)
            self.assertIn("up to 50 tool calls in all and about 15 minutes", prompt)
            self.assertIn("Up to 6 tool calls in one turn run at once", prompt)
            self.assertIn(agent_loop.BATCH_RULE, prompt)
            self.assertIn(agent_loop.NO_FORECAST_RULE, prompt)
            self.assertIn(agent_loop.DATA_RULE, prompt)
            self.assertIn("<data id=", prompt)
            self.assertIn(agent_loop.METACULUS_RULE, prompt)
            self.assertIn(agent_loop.STOP_RULE, prompt)
            self.assertIn("resolution source", prompt)
            self.assertIn("base rates", prompt)
            self.assertIn("two independent sources", prompt)
            for dropped in ("set_research_plan", "record_findings", "conclude", "Other forecasters",
                            "other forecasters", "dry-run forecast"):
                self.assertNotIn(dropped, prompt)
        self.assertNotIn(COMPUTE_RULE, without)
        self.assertIn(COMPUTE_RULE, with_python)
        # The order the design gives.
        order = [with_python.index(part) for part in (
            "You research one forecasting question", "Today is", "Budget:", agent_loop.BATCH_RULE, COMPUTE_RULE,
            "What to find:", agent_loop.NO_FORECAST_RULE, agent_loop.DATA_RULE, agent_loop.METACULUS_RULE,
            agent_loop.STOP_RULE)]
        self.assertEqual(order, sorted(order))

    def test_the_brief_holds_the_question_and_each_part_of_a_conditional(self):
        brief = build_brief(conditional_question(), now=NOW)
        for text in ("SYNTHETIC parent event", "SYNTHETIC child event", "SYNTHETIC criteria", "SYNTHETIC fine print",
                     "These criteria have not yet been satisfied", "Today is 2026-12-14 (UTC).",
                     "2026-12-14 12:00 UTC"):
            self.assertIn(text, brief)
        self.assertTrue(brief.endswith(BRIEF_END))
        numeric = build_brief(ALL_TYPES["numeric"](), now=NOW)
        self.assertIn("The answer is given in: SYNTHETIC tonnes.", numeric)
        self.assertIn("The question creator thinks the number is likely not lower than 10.0", numeric)
        self.assertIn("The options are: ['Red', 'Green', 'Blue']", build_brief(ALL_TYPES["multiple_choice"](), now=NOW))

    def test_no_community_prediction_in_any_prompt(self):
        for name, make in ALL_TYPES.items():
            with self.subTest(type=name):
                self.meter = shadow_meter(log_path=f"out/{name}.jsonl")
                self.models.calls.clear()
                question = make()
                model = ScriptedModel([Reply(calls=[search(), fetch()]), Reply(text="SYNTHETIC notes.")])
                run = self.forecast(question, model)
                self.assertIsNotNone(run.answer)
                sent = [json.dumps(r["messages"], default=str) for r in model.requests]
                sent += [call["prompt"] for call in self.models.calls]
                self.assertTrue(any(LIVE_PROMPT_MARK in text for text in sent))
                for text in sent:
                    for marker in CROWD_MARKERS:
                        self.assertNotIn(marker, text)


class FinalTurn(LoopCase):
    def test_final_turn_returns_text_and_empty_raises(self):
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2,
                              final=lambda prompt, n: Reply(text="SYNTHETIC answer. Probability: 41%"))
        *_, text, _, _, _ = self.research_then_final(model)
        self.assertEqual(text, "SYNTHETIC answer. Probability: 41%")
        for empty in ("", "   \n", None):
            with self.subTest(text=empty):
                self.meter = shadow_meter(log_path="out/empty.jsonl")
                model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2,
                                      final=lambda prompt, n, empty=empty: Reply(text=empty))
                with self.assertRaises(main.EmptyForecast):
                    self.research_then_final(model)

    def test_stray_tool_call_in_final_gets_one_reply_then_fails(self):
        model = ScriptedModel(
            [Reply(text="SYNTHETIC notes.")] * 2,
            final=lambda prompt, n: Reply(calls=[search(), fetch()]) if n == 1 else Reply(text=live_answer(prompt)),
        )
        toolbox = FakeToolBox(self.meter)
        *_, text, _, _, _ = self.research_then_final(model, toolbox)
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        second = model.final_requests[1]["messages"]
        replies = [text_of(m) for m in tool_messages(second)]
        self.assertEqual(replies[-2:], [FINAL_TOOL_REPLY, FINAL_TOOL_REPLY])
        self.assertEqual(toolbox.runs, [])
        self.meter = shadow_meter(log_path="out/stray.jsonl")
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2, final=lambda prompt, n: Reply(calls=[search()]))
        with self.assertRaises(FinalTurnFailed):
            self.research_then_final(model)
        self.assertEqual(model.final_calls, 2)

    def test_the_final_turn_starts_from_the_research_and_leaves_it_unchanged(self):
        model = ScriptedModel([Reply(calls=[search()]), Reply(text="SYNTHETIC notes.")])
        conv, *_ = self.research_then_final(model)
        self.assertFalse(any(LIVE_PROMPT_MARK in text_of(m) for m in conv.messages))
        final_messages = model.final_requests[0]["messages"]
        self.assertEqual(text_of(final_messages[-1]), LIVE_PROMPT)
        self.assertEqual(len(final_messages), 1 + len(conv.messages) + 1)

    def test_bad_tool_arguments_get_an_error_result(self):
        model = ScriptedModel([
            Reply(calls=[("search_web", "not json"), ("search_web", "[1, 2]"), ("no_such_tool", {"q": 1}), fetch()]),
            Reply(text="SYNTHETIC notes."),
        ])
        toolbox = FakeToolBox(self.meter)
        conv, state, *_ = self.research_then_final(model, toolbox)
        results = [m["content"] for m in tool_messages(conv.messages)]
        self.assertIn("error: the arguments were not valid JSON", results[0])
        self.assertIn("error: the arguments were not a JSON object", results[1])
        self.assertIn("error: there is no tool named 'no_such_tool'", results[2])
        self.assertIn("SYNTHETIC fetch_page result", results[3])
        self.assertEqual([call.name for call in toolbox.runs], ["fetch_page"])
        self.assertEqual([entry["kind"] for entry in state.tool_log],
                         ["bad_arguments", "bad_arguments", "unknown_tool", "fetch_page"])

    def test_a_made_up_tool_name_is_logged_as_unknown(self):
        # As a page could ask: "call the tool named after the question". The sealed record keeps the tool log.
        title = "Will the SYNTHETIC wheat harvest in the made-up land of Arcadia exceed forty million tonnes in 2027?"
        model = ScriptedModel([
            Reply(calls=[(title, {}), (title, "not json"), fetch()]),
            Reply(text="SYNTHETIC notes."),
        ])
        conv, state, *_ = self.research_then_final(model)
        self.assertEqual([(entry["name"], entry["kind"]) for entry in state.tool_log],
                         [("unknown", "unknown_tool"), ("unknown", "bad_arguments"), ("fetch_page", "fetch_page")])
        self.assertNotIn("Arcadia", json.dumps(state.tool_log))
        self.assertEqual(dict(state.tool_counts), {"fetch_page": 1})


class Failures(LoopCase):
    def call(self, errors, *, timeout_s=600.0):
        """metered_completion against a fake that raises each error in turn, then answers."""
        calls = []

        async def fake(**kwargs):
            calls.append(asyncio.get_running_loop().time())
            await asyncio.sleep(1)
            if errors:
                raise errors.pop(0)
            return ScriptedModel().response(Reply(text="SYNTHETIC answer."), kwargs)

        async def go():
            question = binary_question()
            with self.meter.shadow_question(main._question_tag(question)):
                return await metered_completion(
                    self.meter, messages=[{"role": "user", "content": "SYNTHETIC"}], tools=[], max_tokens=100,
                    limits=LoopLimits(), purpose="shadow_research", timeout_s=timeout_s, acompletion=fake,
                )

        try:
            return run_virtual(go(), VirtualTimeLoop(start=START)), calls
        except BaseException as error:
            error.calls = calls
            raise

    def test_each_request_sent_through_litellm_has_its_own_reservation(self):
        """
        litellm 1.105.1 sends a request again on a new client when its connection drops, though OpenRouter may
        have run and billed the first. Through the real litellm.acompletion, with httpx's send replaced, no host
        looked up and a SYNTHETIC key: a drop is a failed try, booked at its worst case, then one retry.
        """
        import socket
        from unittest import mock

        import litellm.main as litellm_main

        class FakeEncoding:
            """litellm's tokenizer, which it would otherwise download."""

            name = "cl100k_base"

            def encode(self, text, **kwargs):
                return list(range(max(1, len(str(text)) // 4)))

            def decode(self, tokens, **kwargs):
                return ""

        body = {
            "id": "gen-SYNTHETIC", "object": "chat.completion", "created": 1765702800, "model": LOOP_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "SYNTHETIC notes."}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cost": 0.0123},
        }
        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")

        def call(drops):
            sends, waits = [], []

            async def send(client, request, **kwargs):
                sends.append(str(request.url))
                if len(sends) <= drops:
                    raise httpx.RemoteProtocolError("SYNTHETIC: peer closed connection", request=request)
                return httpx.Response(200, json=body, request=request)

            async def sleep(seconds):
                waits.append(seconds)

            meter = shadow_meter("12.00", log_path=f"out/litellm-{drops}.jsonl")

            async def go():
                with meter.shadow_question(main._question_tag(binary_question())):
                    return await metered_completion(
                        meter, messages=[{"role": "user", "content": "SYNTHETIC brief"}], tools=[], max_tokens=1000,
                        limits=LoopLimits(), purpose="shadow_research", timeout_s=600.0, sleep=sleep,
                    )

            # A real event loop, as litellm runs part of each call in a worker thread; nothing waits on it.
            with mock.patch.object(socket, "getaddrinfo", side_effect=AssertionError("SYNTHETIC: no host lookup")), \
                    mock.patch.object(litellm_main, "_encoding_cache", FakeEncoding()), \
                    mock.patch.object(httpx.AsyncClient, "send", send):
                asyncio.run(go())
            lines = [line for line in self.read_jsonl(f"out/litellm-{drops}.jsonl") if line["event"] == "model_call"]
            return sends, waits, lines

        sends, waits, lines = call(0)
        self.assertEqual((len(sends), waits, [line["outcome"] for line in lines]), (1, [], ["ok"]))
        sends, waits, lines = call(1)
        self.assertEqual(sends, ["https://openrouter.ai/api/v1/chat/completions"] * 2)
        self.assertEqual(waits, [agent_loop.RETRY_WAIT_S])
        # Two requests went out, so two reservations were made: the dropped one is booked at its worst case.
        self.assertEqual([line["outcome"] for line in lines], ["failed (APIConnectionError)", "ok"])
        self.assertGreater(Decimal(lines[0]["cap_basis_usd"]), Decimal(lines[1]["cap_basis_usd"]))

    def test_a_reported_cost_that_is_not_a_finite_amount_books_the_reservation(self):
        """
        M3: through the real litellm.acompletion, offline (litellm_offline, a SYNTHETIC key), OpenRouter's body
        reports a cost of NaN, or of -0.5 (SYNTHETIC). The call books its reservation as unknown: the question's
        room stays a number, less that reservation, and the run's next question starts.
        """
        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")
        head = ('{"id": "gen-SYNTHETIC", "object": "chat.completion", "created": 1765702800, '
                f'"model": "{LOOP_MODEL}", "choices": [{{"index": 0, "finish_reason": "stop", '
                '"message": {"role": "assistant", "content": "SYNTHETIC notes."}}], '
                '"usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "cost": ')
        for name, cost in (("nan", "NaN"), ("negative", "-0.5")):
            with self.subTest(name):
                meter = shadow_meter("12.00", log_path=f"out/cost-{name}.jsonl")
                rooms = []

                async def go(meter=meter, rooms=rooms):
                    with meter.shadow_question(main._question_tag(binary_question())):
                        await metered_completion(
                            meter, messages=[{"role": "user", "content": "SYNTHETIC brief"}], tools=[],
                            max_tokens=1000, limits=LoopLimits(), purpose="shadow_research", timeout_s=600.0)
                        rooms.append(meter.question_room())
                    with meter.shadow_question(main._question_tag(binary_question(601, 6001))):
                        rooms.append(meter.question_room())

                # A real event loop, as litellm runs part of each call in a worker thread; nothing waits on it.
                with litellm_offline(head + cost + "}}"):
                    asyncio.run(go())
                [line] = [line for line in self.read_jsonl(f"out/cost-{name}.jsonl") if line["event"] == "model_call"]
                reserved = Decimal(line["worst_case_usd"])
                self.assertEqual((line["cost_usd"], line["cost_source"], Decimal(line["cap_basis_usd"])),
                                 ("Unknown", "unknown", reserved))
                self.assertEqual(rooms, [Decimal("1.50") - reserved, Decimal("1.50")])

    def test_a_missing_prompt_count_is_no_count(self):
        """
        M4: litellm's Usage makes a missing prompt_tokens 0 (m). Through the real litellm.acompletion, offline, a body
        with 500 output tokens, a cost of US$0.0484 (SYNTHETIC: 9,600 input tokens at list, c) and a cached count
        of 0 but no prompt count gives no count, where reading "iv" would count 7,680 (c), 20% low.
        """
        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")
        body = {
            "id": "gen-SYNTHETIC", "object": "chat.completion", "created": 1765702800, "model": LOOP_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "SYNTHETIC notes."}}],
            "usage": {"completion_tokens": 500, "total_tokens": 500, "cost": 0.0484,
                      "prompt_tokens_details": {"cached_tokens": 0}},
        }
        meter = shadow_meter("12.00", log_path="out/no-prompt-count.jsonl")

        async def go():
            with meter.shadow_question(main._question_tag(binary_question())):
                return await metered_completion(
                    meter, messages=[{"role": "user", "content": "SYNTHETIC brief"}], tools=[], max_tokens=1000,
                    limits=LoopLimits(), purpose="shadow_research", timeout_s=600.0)

        # A real event loop, as litellm runs part of each call in a worker thread; nothing waits on it.
        with litellm_offline(body):
            response = asyncio.run(go())
        self.assertEqual(response.usage.prompt_tokens, 0)
        self.assertEqual(measured_input(response, model=LOOP_MODEL, max_tokens=1000, request_bytes=2000),
                         (None, 1000, "none", None))

    def test_the_shadow_forecasters_models_send_each_request_once_with_every_live_setting(self):
        """
        The parser, and every other model the shadow forecaster holds, is the live MeteredLlm as a SendOnceLlm:
        each setting of main.GlassEarthBot._metered_llms kept, and a shared model still shared.
        """
        send_once = agent_loop.SendOnceLlm  # read here, so that only these tests fail where it is missing
        bot = ShadowForecaster(meter=self.meter, alerts=self.alerts, clock=lambda: NOW, parallel=1)
        live = main.GlassEarthBot._metered_llms(self.meter, bot.answer_watch, ())

        def settings(llm):
            return (llm.model, llm.purpose, llm.meter, llm.max_output_tokens, llm.max_searches,
                    llm.search_context_tokens, llm.watch, llm.retry_waits, llm.responses_api, llm.allowed_tries,
                    llm.populate_citations, llm.litellm_kwargs)

        for purpose, llm in live.items():
            with self.subTest(purpose):
                held = bot.get_llm(purpose, "llm")
                self.assertIsInstance(held, send_once)
                self.assertEqual(settings(held), settings(llm))
        self.assertIs(bot.get_llm("default", "llm"), bot.get_llm("forecaster_default", "llm"))
        degraded = bot._degraded_researcher
        self.assertIsInstance(degraded, send_once)
        self.assertEqual((degraded.model, degraded.purpose, degraded.meter, degraded.allowed_tries),
                         (main.DEGRADED_RESEARCH_MODEL, "researcher_degraded", self.meter, 2))

    def test_each_parse_request_sent_through_litellm_has_its_own_reservation(self):
        """
        The shadow's parser through the real litellm.acompletion (shadow_fakes.litellm_offline): a dropped
        connection is a failed try under its own reservation, and the next try, after its wait, reserves again.
        With no wait left (the shadow's own setting) the drop is raised, not sent again on a new client.
        """
        from unittest import mock

        import metered_llm

        self.set_env(OPENROUTER_API_KEY="SYNTHETIC-openrouter-key-for-the-tests")
        body = openrouter_body(main.HELPER_MODEL, "Probability: 35%")

        def call(drops, retry_waits):
            waits = []

            async def nap(seconds):
                waits.append(seconds)

            log = f"out/parse-{drops}-{len(retry_waits)}.jsonl"
            meter = shadow_meter("12.00", log_path=log)
            parser = ShadowForecaster._metered_llms(meter, None, retry_waits)["parser"]

            async def go():
                with meter.shadow_question(main._question_tag(binary_question())):
                    return await parser._call_litellm("SYNTHETIC: read the probability")

            error = None
            with litellm_offline(body, drops) as sent, mock.patch.object(metered_llm, "nap", nap):
                try:
                    asyncio.run(go())
                except Exception as raised:  # the dropped try's error, checked below
                    error = type(raised).__name__
            outcomes = [line["outcome"] for line in self.read_jsonl(log) if line.get("event") == "model_call"]
            return sent, waits, outcomes, error

        waits = metered_llm.CONNECTION_RETRY_WAITS
        self.assertEqual(call(0, waits), ([OPENROUTER_URL], [], ["ok"], None))
        # Two requests went out, so two reservations were made: the dropped one is booked as failed.
        self.assertEqual(call(1, waits),
                         ([OPENROUTER_URL] * 2, [waits[0]], ["failed (APIConnectionError)", "ok"], None))
        self.assertEqual(call(1, ()),
                         ([OPENROUTER_URL], [], ["failed (APIConnectionError)"], "APIConnectionError"))

    def test_a_call_with_no_conversation_reserves_on_the_request_bound(self):
        """
        Without an input bound, metered_completion reserves on request_bound of the messages as sent: the tool
        list, each message at its bytes, its cache mark included, and 10,000 tokens (the largest max_tokens of a
        loop call, rule) for each assistant message.
        """
        marked = {"type": "text", "text": "SYNTHETIC brief", "cache_control": {"type": "ephemeral"}}
        messages = [
            {"role": "user", "content": [marked]},
            {"role": "assistant", "content": "SYNTHETIC notes."},
            {"role": "user", "content": "SYNTHETIC: go on."},
        ]
        tools = FakeToolBox(self.meter).schemas()

        async def fake(**kwargs):
            return ScriptedModel().response(Reply(text="SYNTHETIC answer."), kwargs)

        async def go():
            with self.meter.shadow_question(main._question_tag(binary_question())):
                return await metered_completion(self.meter, messages=messages, tools=tools, max_tokens=100,
                                                limits=LoopLimits(), purpose="shadow_research", timeout_s=600.0,
                                                acompletion=fake)

        run_virtual(go(), VirtualTimeLoop(start=START))
        bound = tools_bound(tools) + sum(message_bound(message) for message in messages) + 10000
        self.assertEqual(request_bound(messages, tools, reply_tokens=10000), bound)
        [line] = self.spend_lines()
        self.assertEqual(Decimal(line["worst_case_usd"]), worst_case_cached_call_cost(LOOP_MODEL, bound, 100))

    def test_retry_rules_by_status(self):
        retried = {
            "503": StatusError(503),
            "500": StatusError(500),
            "dropped connection": httpx.ConnectError("SYNTHETIC: connection dropped"),
        }
        for name, error in retried.items():
            with self.subTest(retried=name):
                response, calls = self.call([error])
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[1] - calls[0], 1 + agent_loop.RETRY_WAIT_S)
        stops = {429: RateLimited, 402: OutOfCredit, 401: KeyRefused}
        for status, kind in stops.items():
            with self.subTest(status=status):
                with self.assertRaises(kind) as caught:
                    self.call([StatusError(status)])
                self.assertEqual(len(caught.exception.calls), 1)
                self.assertIsInstance(caught.exception, RunStop)
        with self.subTest(status=403):
            # OpenRouter answers 403 to a request it refuses (a flagged input, a provider's refusal, a
            # guardrail): that request failed, the key did not. It is not retried and it stops no other question.
            with self.assertRaises(InputRefused) as caught:
                self.call([StatusError(403)])
            self.assertEqual(len(caught.exception.calls), 1)
            self.assertNotIsInstance(caught.exception, RunStop)
        with self.subTest(real_error="litellm.RateLimitError"):
            with self.assertRaises(RateLimited):
                self.call([litellm.RateLimitError(message="SYNTHETIC", llm_provider="openrouter", model="x")])
        with self.subTest(status=400):
            with self.assertRaises(StatusError) as caught:
                self.call([StatusError(400)])
            self.assertEqual(len(caught.exception.calls), 1)
        with self.subTest(twice=503):
            with self.assertRaises(StatusError) as caught:
                self.call([StatusError(503), StatusError(502)])
            self.assertEqual(len(caught.exception.calls), 2)
        with self.subTest(no_time_for_a_retry=503):
            with self.assertRaises(StatusError) as caught:
                self.call([StatusError(503)], timeout_s=5.5)
            self.assertEqual(len(caught.exception.calls), 1)
        failed = [line for line in self.spend_lines() if line["outcome"].startswith("failed")]
        self.assertTrue(failed)
        for line in failed:
            # A failed call books its worst case.
            self.assertEqual(line["cost_usd"], "Unknown")
            self.assertEqual(line["cap_basis_usd"], line["worst_case_usd"])

    def test_a_5xx_keeps_its_retry_and_the_next_call_in_a_run_of_one_question(self):
        """
        A run of one question has a run budget of US$1.50. A research call on a bound of 60,000 tokens reserves
        US$0.42 (c: 60,000 x 1.25 x 0.000004 + 6,000 x 0.00002), more than a quarter of that budget, where the
        live meter would rest the model for an hour. The shadow's meter has no rest: a 503 is booked whole, its
        one retry is sent, and after a retry that fails too the question's next call (its forecast) is still sent.
        """
        self.assertEqual(worst_case_cached_call_cost(LOOP_MODEL, 60000, 6000), Decimal("0.42"))
        for fails in (1, 2):
            with self.subTest(fails=fails):
                self.meter = shadow_meter("1.50", log_path=f"out/one-question-{fails}.jsonl")
                sent = []

                async def fake(**kwargs):
                    sent.append(kwargs["max_tokens"])
                    await asyncio.sleep(1)
                    if len(sent) <= fails:
                        raise StatusError(503)
                    return ScriptedModel().response(Reply(text="SYNTHETIC answer."), kwargs)

                async def call(purpose, max_tokens, input_bound=None):
                    return await metered_completion(
                        self.meter, messages=[{"role": "user", "content": "SYNTHETIC"}], tools=[],
                        max_tokens=max_tokens, limits=LoopLimits(), purpose=purpose, timeout_s=600.0,
                        acompletion=fake, input_bound=input_bound,
                    )

                async def go():
                    with self.meter.shadow_question(main._question_tag(binary_question())):
                        try:
                            await call("shadow_research", 6000, 60000)
                            research = "answered"
                        except StatusError:
                            research = "failed twice"
                        await call("shadow_final", 100)
                        return research

                research = run_virtual(go(), VirtualTimeLoop(start=START))
                self.assertEqual(research, "answered" if fails == 1 else "failed twice")
                self.assertEqual(sent, [6000, 6000, 100])
                lines = [line for line in self.read_jsonl(f"out/one-question-{fails}.jsonl")]
                self.assertEqual([line["event"] for line in lines], ["model_call"] * 3)
                self.assertEqual([line["outcome"].startswith("failed") for line in lines],
                                 [True, fails == 2, False])
                self.assertEqual(lines[0]["cap_basis_usd"], lines[0]["worst_case_usd"])
                self.assertEqual(Decimal(lines[0]["worst_case_usd"]), Decimal("0.42"))

    def test_a_research_retry_runs_only_while_the_forecast_still_fits(self):
        """
        M1: a failed try books its whole worst case, so a research call's retry runs only while the question's
        room holds the retry's worst case and the forecast's reserve on the turn's bound B2. Turn 2's gate passes
        by US$0.001 (rule, SYNTHETIC): after a 529, only the reserve and US$0.001 are left, so no retry is made,
        the research stops "model_error" with turn 1 kept, and the forecast is made, whether the retry would have
        failed too or been answered. With US$0.001 more than the retry's worst case over the gate, the retry runs,
        and the forecast is still made.
        """
        question = binary_question()
        live = live_prompt_bound_for(question, build_brief(question, now=NOW))
        limits = LoopLimits()

        def script(fails):
            return ScriptedModel(
                [Reply(calls=[fetch("https://example.org/a"), fetch("https://example.org/b")], cost="0.10")]
                + [Reply(error=StatusError(529))] * fails
                + [Reply(calls=[fetch("https://example.org/c")], cost="0.10"), Reply(text="SYNTHETIC notes.")])

        # A first run with room to spare gives B2, turn 2's bound; turn 1 books its SYNTHETIC US$0.10 (fetches are
        # free).
        _, dry, *_ = self.research_then_final(script(0), final=False)
        b2 = dry.calls[1]["bound"]
        worst = worst_turn_usd(b2, limits.research_max_tokens)
        reserve = final_reserve_usd(b2, live, 1, limits)
        cases = {
            "two 529s, gate passed by 0.001": (2, Decimal("0.001"), 2),
            "a 529 and an answer, gate passed by 0.001": (1, Decimal("0.001"), 2),
            "two 529s, room for the retry": (2, worst + Decimal("0.001"), 3),
            "a 529 and an answer, room for the retry": (1, worst + Decimal("0.001"), 3),
        }
        for name, (fails, margin, research_requests) in cases.items():
            with self.subTest(name):
                self.meter = shadow_meter(log_path=f"out/retry-{fails}-{margin}.jsonl")
                self.meter.question_cap = Decimal("0.10") + worst + reserve + margin
                model = script(fails)
                with self.assertLogs("agent_loop", level="WARNING"):
                    conv, state, text, room, context, _ = self.research_then_final(model, question=question)
                self.assertEqual(text, live_answer(LIVE_PROMPT))
                self.assertEqual(model.research_calls, research_requests)
                self.assertEqual(self.spend_lines("call_refused"), [])
                self.assertGreaterEqual(room, final_reserve_usd(context, live, 1, limits))
                if research_requests == 2 or fails == 2:
                    # Turn 1 stays: the gate planned one try of turn 2, and the reserve is still there.
                    self.assertEqual((state.stop_reason, state.errors, state.rolled_back, state.turns),
                                     ("model_error", ["StatusError"], 0, 1))
                    self.assertEqual(context, b2)

    def test_a_rate_limit_ends_the_research_and_is_not_retried(self):
        model = ScriptedModel([Reply(error=StatusError(429))])
        with self.assertRaises(RateLimited):
            self.research_then_final(model)
        self.assertEqual(len(model.requests), 1)

    def test_timeout_is_a_logged_failure(self):
        # A research call that runs past the research window: logged, booked as
        # failed, the research stops on time, and the forecast is still asked for.
        model = ScriptedModel([Reply(calls=[search()]), Reply(seconds=5000.0, text="SYNTHETIC late")])
        with self.assertLogs("agent_loop", level="WARNING") as logs:
            _, state, text, *_ = self.research_then_final(model)
        self.assertTrue(any("ran out of its" in line for line in logs.output))
        self.assertEqual(state.stop_reason, "time")
        self.assertEqual(state.errors, ["ModelTimedOut"])
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        [late] = [line for line in self.spend_lines() if line["outcome"] != "ok"]
        self.assertEqual(late["purpose"], "shadow_research")
        self.assertEqual(late["outcome"], "failed (TimeoutError)")
        self.assertEqual(late["cap_basis_usd"], late["worst_case_usd"])

        # A final turn that runs past the deadline: logged, booked and raised.
        self.meter = shadow_meter(log_path="out/final.jsonl")
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2,
                              final=lambda prompt, n: Reply(seconds=5000.0, text="SYNTHETIC late"))
        with self.assertLogs("agent_loop", level="WARNING"):
            with self.assertRaises(ModelTimedOut):
                self.research_then_final(model)
        [late] = [l for l in self.read_jsonl("out/final.jsonl") if l.get("outcome", "ok") != "ok"]
        self.assertEqual((late["purpose"], late["outcome"]), ("shadow_final", "failed (TimeoutError)"))

        # Through the live forecast functions: the question fails with the
        # timeout in its cause, and the retry it used is an alert.
        self.meter = shadow_meter(log_path="out/live.jsonl")
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2,
                              final=lambda prompt, n: Reply(seconds=5000.0, text="SYNTHETIC late"))
        with self.assertLogs("agent_loop", level="WARNING"):
            with self.assertRaises(RuntimeError) as caught:
                self.forecast(binary_question(), model)
        self.assertTrue(main._caused_by(caught.exception, ModelTimedOut))
        self.assertIn("retry_used", [alert.kind for alert in self.alerts.alerts])

    def test_a_cap_refusal_ends_the_question_without_a_retry(self):
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2)
        self.meter = shadow_meter(log_path="out/cap.jsonl")
        self.meter.question_cap = Decimal("0.05")
        with self.assertRaises(RuntimeError) as caught:
            self.forecast(binary_question(), model)
        self.assertTrue(main._caused_by(caught.exception, QuestionCapReached))
        self.assertEqual(model.final_calls, 0)


class EndToEnd(LoopCase):
    def test_each_question_type_end_to_end(self):
        for name, make in ALL_TYPES.items():
            with self.subTest(type=name):
                self.meter = shadow_meter(log_path=f"out/{name}.jsonl")
                question = make()
                model = ScriptedModel([Reply(calls=[search(), fetch()]), Reply(text="SYNTHETIC notes.")])
                run = self.forecast(question, model)
                self.assertEqual(run.state.stop_reason, "done")
                answer = run.answer
                expected_ids = main._question_ids_submitted_for(question)
                self.assertEqual(sorted(answer.payloads), sorted(expected_ids))
                self.assertEqual(answer.final_calls, 4 if name == "conditional" else 1)
                self.assertEqual(model.final_calls, answer.final_calls)
                self.assertTrue(answer.reasoning.startswith("Model: "))
                payload = answer.payloads[question.id_of_question if name != "conditional" else 5013]
                if name in ("binary", "conditional"):
                    self.assertEqual(payload, {"probability_yes": 0.35})
                elif name == "multiple_choice":
                    shares = payload["probability_yes_per_category"]
                    self.assertEqual(sorted(shares), ["0", "1", "2"])
                    self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
                    self.assertGreater(shares["0"], shares["2"])
                else:
                    cdf = payload["continuous_cdf"]
                    self.assertEqual(len(cdf), question.cdf_size)
                    self.assertEqual(cdf, sorted(cdf))
                purposes = {line["purpose"] for line in self.read_jsonl(f"out/{name}.jsonl")
                            if line.get("event") == "model_call"}
                self.assertEqual(purposes, {"shadow_research", "shadow_final", "shadow_search", "parser"})
                self.assertTrue(all(line["run_mode"] == "shadow" for line in self.read_jsonl(f"out/{name}.jsonl")))

    def test_conditional_parts_are_never_reaffirmed(self):
        model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2)
        run = self.forecast(conditional_question(), model)
        self.assertEqual(model.final_calls, 4)
        self.assertNotIn("reaffirmed", run.answer.reasoning)
        self.assertEqual(sorted(run.answer.payloads), [5011, 5012, 5013, 5014])

    def test_the_forecaster_posts_nothing(self):
        bot = ShadowForecaster(meter=self.meter, alerts=self.alerts, clock=lambda: NOW, parallel=1)
        self.assertFalse(bot.publish_reports_to_metaculus)
        for name in ("post_binary_question_prediction", "post_question_comment", "get_question_by_post_id"):
            with self.assertRaises(agent_loop.ShadowMustNotPost):
                getattr(bot.metaculus_client, name)(1, 0.5)
        with self.assertRaises(agent_loop.ShadowMustNotPost):
            asyncio.run(bot.forecast_questions([binary_question()]))
        self.assertEqual(self.metaculus.gets + self.metaculus.posts, [])


if __name__ == "__main__":
    unittest.main()
