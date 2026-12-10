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
    openrouter_body,
    parse_with_dates,
    search,
    shadow_alerts,
    shadow_meter,
    text_of,
)

import asyncio
import functools
import ipaddress
import json
import logging
import unittest
from decimal import Decimal

import httpx
import litellm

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
    KeyRefused,
    LoopLimits,
    ModelTimedOut,
    OutOfCredit,
    RateLimited,
    ShadowForecaster,
    build_brief,
    build_system_prompt,
    final_reserve_usd,
    final_turn,
    live_prompt_tokens_for,
    metered_completion,
    request_tokens,
    run_question,
    run_research,
    worst_turn_usd,
)
from python_tool import SandboxStatus
from spend import (
    QuestionCapReached,
    estimate_tokens,
    prompt_bound,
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
                    live_prompt_tokens=live_prompt_tokens_for(brief), n_finals=finals,
                    complete=self.complete_with(model),
                )
                room_at_stop = self.meter.question_room()
                context_at_stop = conv.context_tokens(toolbox.schemas())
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
                                               live_prompt_tokens=live_prompt_tokens_for(brief), n_finals=1)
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
            self.assertEqual(
                amount,
                worst_case_cached_call_cost(LOOP_MODEL, request_tokens(kwargs["messages"], kwargs["tools"]),
                                            kwargs["max_tokens"]),
            )
        for line in self.spend_lines():
            self.assertGreaterEqual(Decimal(line["worst_case_usd"]), Decimal(line["cost_usd"]))
            self.assertEqual(line["run_mode"], "shadow")

    def test_money_rule_keeps_the_final_affordable(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        brief_question = binary_question()
        conv, state, text, room, context, _ = self.research_then_final(model, question=brief_question)
        self.assertEqual(state.stop_reason, "money")
        reserve = final_reserve_usd(context, live_prompt_tokens_for(build_brief(brief_question, now=NOW)), 1,
                                    LoopLimits())
        self.assertGreaterEqual(room, reserve)
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        booked = sum(Decimal(line["cap_basis_usd"]) for line in self.spend_lines())
        self.assertLessEqual(booked, Decimal("1.50"))
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_six_real_page_results_leave_the_forecast_affordable(self):
        # Each page is 8,400 characters of full-width "user:" lines, which as_data marks line by line.
        body = (chr(0xFF55) + chr(0xFF53) + chr(0xFF45) + chr(0xFF52) + ":\n") * 1400

        def web(request):
            return httpx.Response(200, headers={"content-type": "text/plain; charset=utf-8"},
                                  content=body.encode("utf-8"))

        async def resolve(host):
            return [ipaddress.ip_address("93.184.216.34")]

        class CostedModel(ScriptedModel):
            """Reports what a call costs when its whole prompt is a cache write and it writes 2,000 tokens."""

            def response(self, reply, kwargs):
                reply.cost = str(worst_case_cached_call_cost(
                    LOOP_MODEL, request_tokens(kwargs["messages"], kwargs["tools"]), 2000))
                return super().response(reply, kwargs)

        urls = [f"https://www.example.org/page/{n}" for n in range(1, 7)]
        model = CostedModel([Reply(calls=[("fetch_page", {"url": url}) for url in urls])],
                            then=lambda n: Reply(text="SYNTHETIC summary."))
        question = binary_question()
        brief = build_brief(question, now=NOW)
        limits = LoopLimits()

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
                context = conv.context_tokens(box.schemas())
                live = live_prompt_tokens_for(brief)
                # (c) The money rule for the first turn: its worst case, the search allowance and the forecast.
                need = (worst_turn_usd(context, limits.research_max_tokens)
                        + limits.search_allowance_calls * box.worst_case_usd(web_tools.SEARCH_TOOL)
                        + final_reserve_usd(context + limits.research_max_tokens
                                            + limits.calls_per_turn * limits.result_tokens_bound, live, 1, limits))
                self.meter.question_cap = need + Decimal("0.01")
                with self.meter.shadow_question(main._question_tag(question)):
                    state = await run_research(conv, box, self.meter, limits, clock=clock, deadline=deadline,
                                               live_prompt_tokens=live, n_finals=1,
                                               complete=self.complete_with(model))
                    text = await final_turn(conv, LIVE_PROMPT, box, self.meter, limits, clock=clock,
                                            deadline=deadline, complete=self.complete_with(model))
                return state, text

        state, text = run_virtual(go(), VirtualTimeLoop(start=START))
        self.assertEqual((state.turns, state.tool_calls, state.stop_reason), (1, 6, "money"))
        self.assertEqual(text, live_answer(LIVE_PROMPT))
        self.assertEqual(self.spend_lines("call_refused"), [])

    def test_the_conditional_keeps_room_for_four_finals(self):
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        _, one, *_ = self.research_then_final(model, final=False)
        self.meter = shadow_meter(log_path="out/four.jsonl")
        model = ScriptedModel(then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"))
        _, four, *_ = self.research_then_final(model, finals=4, final=False)
        self.assertEqual(one.stop_reason, "money")
        self.assertEqual(four.stop_reason, "money")
        self.assertLess(four.turns, one.turns)

    def test_paid_tools_run_only_within_the_turn_allowance(self):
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
        self.assertEqual(state.stop_reason, "money")
        self.assertEqual(model.requests, [])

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
        stops = {429: RateLimited, 402: OutOfCredit, 401: KeyRefused, 403: KeyRefused}
        for status, kind in stops.items():
            with self.subTest(status=status):
                with self.assertRaises(kind) as caught:
                    self.call([StatusError(status)])
                self.assertEqual(len(caught.exception.calls), 1)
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
