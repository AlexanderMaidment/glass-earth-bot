"""
Shadow mode (shadow.py): the cards job, the loop job and the record job, on
fakes only. The posts are SYNTHETIC fixtures (tests/fixtures/shadow), the
loop model is ScriptedModel, the tools are FakeToolBox, Metaculus, GitHub
and OpenRouter's key check are fakes, and every loop runs on a virtual
clock (tests/virtual_time.py). No test reaches the network, a real model or
the real clock.

Each guard has a test: the switch and the settings; the crowd stripped from
every card; one read a post, 3.5 s apart, stopped by a 403 or 429; the yield
to a live run; the halt on an unrecorded run; the caps, the run budget and
the credit floor; the deadline; the 402 and 429 rules; the sealed records;
the record gate; the quiet log; and the live code importing none of it.
Every amount is SYNTHETIC unless labelled.
"""

# First: no .env, no network, the fakes installed (tests/support.py).
from shadow_fakes import (  # isort: skip
    CROWD_MARKERS,
    LIVE_PROMPT_MARK,
    NOW,
    FakeToolBox,
    Reply,
    ScriptedModel,
    binary_question,
    fetch,
    live_answer,
    parse_with_dates,
    search,
    shadow_alerts,
    shadow_meter,
    text_of,
)

import ast
import asyncio
import base64
import copy
import functools
import inspect
import io
import itertools
import json
import re
import shutil
import unittest
import urllib.error
import urllib.parse
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

import forecasting_tools.ai_models.general_llm as general_llm
import requests
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from forecasting_tools import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import QuestionState

import agent_loop
import comments
import credit
import main
import numeric
import p2_numeric
import routing
import run_budget
import run_log
import sealed_ledger
import shadow
import shadow_seal
import spend
import web_tools
from agent_loop import LoopLimits, NoPostClient, ShadowForecaster, ShadowMustNotPost, metered_completion
from asknews_source import PURPOSE as ASKNEWS_PURPOSE
from asknews_source import AskNewsSettingError
from parity import FORECASTER_PURPOSE, OLD_FORECAST_PURPOSE, ParitySettingError, ParitySettings
from python_tool import SandboxStatus
from season import season_from_env
from sealed_ledger import SEALED_LINE_FIELDS, append_json_line
from support import FAKE_LEDGER_KEY_TEXT, FAKE_TOKEN, FIXTURES, REPO, OfflineTestCase
from virtual_time import VirtualTimeLoop, run_virtual

START = 1000.0
DAY = "2026-12-14"
ZERO = spend.ZERO
RUN_ID = "777"
# SYNTHETIC keys: 32 readable bytes each, never real keys.
HANDOFF_KEY = b"SYNTHETIC-handoff-key-for-tests!"
OTHER_HANDOFF_KEY = b"SYNTHETIC-other-handoff-key-tst!"
SEAL_KEY = X25519PrivateKey.from_private_bytes(b"SYNTHETIC-shadow-seal-key-tests!")
SEAL_PUBLIC_TEXT = base64.b64encode(shadow_seal.raw_public(SEAL_KEY.public_key())).decode("ascii")
OPENROUTER_KEY = "SYNTHETIC-openrouter-key-for-the-tests"
# The fixture posts and the question ids the live path posts to on each.
POSTS = {
    "binary": 601,
    "multiple_choice": 602,
    "numeric": 603,
    "discrete": 604,
    "date": 605,
    "conditional": 610,
    "group": 620,
}
IDS = {
    "binary": [6001],
    "multiple_choice": [6002],
    "numeric": [6003],
    "discrete": [6004],
    "date": [6005],
    "conditional": [6011, 6012, 6013, 6014],
    "group": [6021, 6022, 6023],
}
RECORD_FIELDS = {
    "ledger_version", "recorded_at_utc", "question_id", "post_id", "url", "type", "run_mode", "final_forecast",
    "option_count", "loop_status", "stop_reason", "started_at_utc", "finished_at_utc", "seconds", "close_time_utc",
    "turns", "tool_calls", "tool_counts", "tool_log", "cost_usd", "cost_by_purpose_usd", "model", "effort",
    "search_route", "python_on", "python_why", "prompt_fingerprint", "code_commit", "run_url", "reasoning",
    "research_notes", "salt", "loop_calls", "rolled_back",
}
# The fields of one loop call in a record (agent_loop.call_record).
LOOP_CALL_FIELDS = {"purpose", "bound", "reading", "prompt_tokens", "cached", "cache_write", "completion", "max_tokens"}
EM_DASH = chr(0x2014)


def on_env(**extra):
    """Every shadow setting on (SYNTHETIC amounts). A value of None leaves that setting out."""
    env = {
        shadow.SWITCH_ENV: "true",
        spend.SHADOW_DAILY_CAP_ENV: "12.00",
        spend.SHADOW_TOTAL_CAP_ENV: "40.00",
        spend.SHADOW_UNTIL_ENV: "2026-12-20",
        shadow.CREDIT_FLOOR_ENV: "10.00",
        shadow_seal.PUBLIC_KEY_ENV: SEAL_PUBLIC_TEXT,
        shadow.HANDOFF_KEY_ENV: base64.b64encode(HANDOFF_KEY).decode("ascii"),
        "GITHUB_RUN_ID": RUN_ID,
        "METACULUS_TOKEN": FAKE_TOKEN,
        "OPENROUTER_API_KEY": OPENROUTER_KEY,
    }
    env.update(extra)
    return {name: value for name, value in env.items() if value is not None}


def load_post(name):
    return json.loads((FIXTURES / "shadow" / f"post_{name}.json").read_text(encoding="utf-8"))


def parsed(name, *, strip=True):
    post = load_post(name)
    return shadow.questions_from_post(shadow.strip_crowd_json(post) if strip else post)


def card_of(name, question_id=None):
    """A fixture question's card (a group's sub-question by id), through JSON as the handoff carries it."""
    for question in parsed(name):
        if question_id is None or question.id_of_question == question_id:
            return json.loads(json.dumps(shadow.shadow_card(question)))
    raise KeyError(question_id)


def binary_card(n, close):
    question = binary_question(700 + n, 7000 + n, f"Will SYNTHETIC event number {n} happen?")
    return json.loads(json.dumps(shadow.shadow_card(question.model_copy(update={"close_time": close}))))


def sealed_line(question_id, post_id, at="2026-12-14T08:40:00Z", **extra):
    """A live ledger line for a posted question (SYNTHETIC hash)."""
    line = {
        "ledger_version": 2,
        "sealed": True,
        "question_id": question_id,
        "url": f"https://www.metaculus.com/questions/{post_id}",
        "recorded_at_utc": at,
        "seal_sha256": "ab" * 32,
    }
    line.update(extra)
    return line


def lines_for(*names):
    return [sealed_line(question_id, POSTS[name]) for name in names for question_id in IDS[name]]


def crowd_markers_in(text):
    """The crowd markers in a text as whole numbers or words: a Unix time such as 1798761600 holds 9876."""
    return [marker for marker in CROWD_MARKERS if re.search(rf"(?<![\w.]){re.escape(marker)}(?!\w)", text)]


def card_texts(card):
    """A card's own words: its text fields and option labels (long enough not to turn up by chance)."""
    texts = shadow.card_text_fields(card) + shadow.card_options(card)
    return [text for text in texts if len(text) >= 9]


def virtual_now():
    """NOW, moved on by the virtual loop's time since START; NOW outside a loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return NOW
    return NOW + timedelta(seconds=loop.time() - START)


class StatusError(Exception):
    """A SYNTHETIC provider error with an HTTP status."""

    def __init__(self, status):
        super().__init__(f"SYNTHETIC status {status}")
        self.status_code = status


class ResearchingModel(ScriptedModel):
    """Each research conversation makes one turn of tool calls, then stops with notes."""

    def __init__(self, *, seconds=1.0, **kwargs):
        self.seconds = seconds
        super().__init__(then=self._next, **kwargs)

    def _next(self, n):
        if any(message.get("role") == "tool" for message in self.requests[-1]["messages"]):
            return Reply(text="SYNTHETIC notes on what the pages said.", seconds=self.seconds)
        return Reply(calls=[search(), fetch()], seconds=self.seconds)


class StrictModel(ScriptedModel):
    """Answers 400, as a provider may, to a request with half of a UTF-16 pair in it, or in a tool call's arguments."""

    async def __call__(self, **kwargs):
        refuse_halves(kwargs)
        return await super().__call__(**kwargs)


def refuse_halves(request):
    arguments = [call["function"]["arguments"] for message in request["messages"]
                 for call in message.get("tool_calls") or []]
    texts = [json.dumps(request, ensure_ascii=False, default=str), *arguments]
    for text in arguments:
        try:
            texts.append(json.dumps(json.loads(text), ensure_ascii=False))
        except json.JSONDecodeError:
            pass
    if any(re.search("[\ud800-\udfff]", text) for text in texts):
        raise StatusError(400)


class RealSearchBox(FakeToolBox):
    """FakeToolBox whose search_web and fetch_page go through the real tools first, on fakes of their own."""

    async def run(self, call, *, deadline, keep, retry_by):
        async def no_search(model, prompt, *, route, meter, purpose, max_tokens):
            return web_tools.SearchAnswer(text=f"SYNTHETIC answer \ud83d to {prompt[-80:]}", hits=[], cost_usd=Decimal("0"))

        async def no_host(host):
            raise OSError("SYNTHETIC: no host is looked up")

        box = web_tools.WebToolBox(
            search=web_tools.WebSearch(meter=self.meter, call=no_search), news=None,
            fetcher=web_tools.Fetcher(resolve=no_host, client=None, clock=asyncio.get_running_loop().time),
            python_status=SandboxStatus(on=False, why="SYNTHETIC off"), python_gate=asyncio.Semaphore(1), secrets=(),
            boundary="0123456789ab",
        )
        return await box.run(call, deadline=deadline, keep=keep, retry_by=retry_by)


class PromptCatcher(ShadowForecaster):
    """The shadow forecaster with its final turn replaced: it keeps each live prompt and answers it."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prompts = []

    async def _invoke_forecaster(self, prompt):
        self.prompts.append(prompt)
        return live_answer(prompt)


class FakePosts:
    """Stands in for requests.get in MetaculusReader, on a clock the test moves (each read takes 0.5 s)."""

    def __init__(self, posts=(), *, statuses=None, errors=None):
        self.by_id = {post["id"]: post for post in posts}
        self.statuses = dict(statuses or {})
        self.errors = dict(errors or {})
        self.calls = []
        self.sleeps = []
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def get(self, url, *, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": dict(headers or {}), "timeout": timeout, "at": self.now})
        self.now += 0.5
        post_id = int(re.search(r"/posts/(\d+)/$", url).group(1))
        if post_id in self.errors:
            raise self.errors[post_id]
        response = requests.Response()
        response.status_code = self.statuses.get(post_id, 200 if post_id in self.by_id else 404)
        response._content = json.dumps(self.by_id.get(post_id, {"detail": "SYNTHETIC not found"})).encode("utf-8")
        return response

    def reader(self):
        return shadow.MetaculusReader(token=FAKE_TOKEN, get=self.get, clock=self.clock, sleep=self.sleep)

    def read_ids(self):
        return [int(re.search(r"/posts/(\d+)/$", call["url"]).group(1)) for call in self.calls]


class FakeGitHub:
    """
    Stands in for GitHubApi: the live workflows' runs, this workflow's runs and jobs, and its branches. The
    shadow-log branch exists once a record job has succeeded (it pushed), or when branches names it.
    """

    def __init__(self, *, live=None, runs=None, jobs=None, branches=(), branch_error=None):
        self.live = live or {}
        self.runs = runs or []
        self.job_lists = jobs or {}
        self.branches = set(branches)
        self.branch_error = branch_error
        self.calls = []

    def branch_exists(self, branch):
        self.calls.append(("branch", branch))
        if self.branch_error is not None:
            raise self.branch_error
        pushed = any(job.get("name") == "record" and job.get("conclusion") == "success"
                     for jobs in self.job_lists.values() for job in jobs)
        return branch in self.branches or (branch == shadow.LOG_BRANCH and pushed)

    def workflow_runs(self, workflow, *, created_since=None, per_page=100, max_pages=6):
        self.calls.append(("runs", workflow, created_since))
        if workflow == shadow.SHADOW_WORKFLOW:
            return copy.deepcopy(self.runs)
        return copy.deepcopy(self.live.get(workflow, []))

    def jobs(self, run_id):
        self.calls.append(("jobs", run_id))
        return copy.deepcopy(self.job_lists.get(run_id, []))


class ShadowCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.models.parse_answer = parse_with_dates
        self.shown = []
        patcher = mock.patch.object(run_log, "show", self.shown.append)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.counter = itertools.count(1)
        self.ledger = Path("code/forecasts/ledger.jsonl")
        self.log_dir = Path("log/shadow")
        self.handoff = Path("handoff")
        self.out = Path("out")
        self.output_file = Path("github_output.txt")
        self.credit_checks = []

    # ---------------------------------------------------------------- the three jobs

    def env(self, **extra):
        return on_env(GITHUB_OUTPUT=str(self.output_file), **extra)

    def post(self, *lines):
        for line in lines:
            append_json_line(self.ledger, line)

    def fresh(self):
        for folder in ("code", "log", "handoff", "out"):
            shutil.rmtree(folder, ignore_errors=True)
        if self.output_file.exists():
            self.output_file.unlink()
        self.shown.clear()

    def outputs(self):
        values = {}
        if self.output_file.exists():
            for text in self.output_file.read_text(encoding="utf-8").splitlines():
                name, _, value = text.partition("=")
                values[name] = value
        return values

    def cards(self, posts=(), *, env=None, github=None, now=NOW, statuses=None, errors=None):
        fake = posts if isinstance(posts, FakePosts) else FakePosts(posts, statuses=statuses, errors=errors)
        github = github if github is not None else FakeGitHub()
        code = shadow.cards_command(
            env if env is not None else self.env(),
            now=now,
            paths=shadow.CardsPaths(self.ledger, self.log_dir, self.handoff),
            reader=fake.reader(),
            api=github,
        )
        return code, fake, github

    def plan(self):
        return json.loads((self.handoff / shadow.PLAN_FILE).read_text(encoding="utf-8"))

    def handed_cards(self, run_id=RUN_ID):
        blob = (self.handoff / shadow.CARDS_FILE).read_bytes()
        return shadow.open_handoff(blob, HANDOFF_KEY, run_id)["cards"]

    def loop(self, model, *, env=None, remaining="100.00", toolbox=None, now_utc=virtual_now):
        def credit_fetch(api_key):
            self.credit_checks.append(api_key)
            if remaining is None:
                raise ConnectionRefusedError("SYNTHETIC: the key check is unreachable")
            return {"data": {"limit": "200.00", "limit_remaining": remaining}}

        def factory(meter):
            return (lambda: toolbox(meter)) if toolbox is not None else (lambda: FakeToolBox(meter))

        return shadow.loop_command(
            env if env is not None else self.env(),
            plan_path=self.handoff / shadow.PLAN_FILE,
            cards_path=self.handoff / shadow.CARDS_FILE,
            out_dir=self.out,
            now_utc=now_utc,
            complete=functools.partial(metered_completion, acompletion=model),
            # False: the toolbox the loop job makes itself.
            toolbox_factory=None if toolbox is False else factory,
            credit_fetch=credit_fetch,
            python_status=SandboxStatus(on=False, why="SYNTHETIC: off in the tests"),
            runner_loop=lambda coroutine: run_virtual(coroutine, VirtualTimeLoop(start=START)),
        )

    def record(self, loop_result="success", *, env=None, now=NOW + timedelta(hours=1)):
        return shadow.record_command(
            env if env is not None else self.env(),
            plan_path=self.handoff / shadow.PLAN_FILE,
            out_dir=self.out,
            log_dir=self.log_dir,
            loop_result=loop_result,
            now=now,
        )

    def full_run(self, names, model=None, **loop_kwargs):
        """The cards job and the loop job on the fixture posts named."""
        self.post(*lines_for(*names))
        code, _, _ = self.cards([load_post(name) for name in names])
        self.assertEqual(code, 0)
        model = model or ResearchingModel()
        self.assertEqual(self.loop(model, **loop_kwargs), 0)
        return model

    def log(self, name):
        return self.read_jsonl(self.log_dir / name)

    def out_lines(self, name):
        return self.read_jsonl(self.out / name)

    def statuses(self, lines):
        return [(line["question_id"], line["status"], line["stop_reason"]) for line in lines]

    # ---------------------------------------------------------------- one question, or a runner

    def forecast(self, question, model, *, limits=LoopLimits()):
        """run_question through ShadowForecaster, inside the meter's shadow_question, on a virtual clock."""
        meter = shadow_meter(log_path=f"out/forecast-{next(self.counter)}.jsonl")
        bot = ShadowForecaster(meter=meter, alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
        toolbox = FakeToolBox(meter)

        async def go():
            clock = asyncio.get_running_loop().time
            with meter.shadow_question(main._question_tag(question)):
                return await agent_loop.run_question(
                    question, forecaster=bot, toolbox=toolbox, limits=limits, clock=clock,
                    deadline=clock() + limits.wall_s, now_utc=NOW,
                    complete=functools.partial(metered_completion, acompletion=model),
                )

        return run_virtual(go(), VirtualTimeLoop(start=START))

    def run_cards(self, cards, model, *, at_once=8, budget="40.00", credit_ok=None, factory=None, write=None,
                  stop_after=shadow.STOP_STARTING_S):
        """ShadowRunner on the cards, on a virtual clock: (runner, outcomes, meter)."""
        meter = shadow_meter(budget, at_once=at_once, clock=virtual_now, log_path=f"out/run-{next(self.counter)}.jsonl")
        bot = ShadowForecaster(meter=meter, alerts=shadow_alerts(), clock=virtual_now, parallel=at_once)
        written = []

        async def go():
            loop = asyncio.get_running_loop()
            runner = shadow.ShadowRunner(
                forecaster=bot,
                toolbox_factory=(factory or (lambda m: lambda: FakeToolBox(m)))(meter),
                meter=meter,
                limits=LoopLimits(),
                at_once=at_once,
                clock=loop.time,
                sleep=asyncio.sleep,
                credit_ok=credit_ok or (lambda: None),
                now_utc=virtual_now,
                write_outcome=write or written.append,
                complete=functools.partial(metered_completion, acompletion=model),
            )
            return runner, await runner.run(cards, stop_starting_at=loop.time() + stop_after)

        runner, outcomes = run_virtual(go(), VirtualTimeLoop(start=START))
        return runner, outcomes, meter


# ==================================================================== the cards job


class Cards(ShadowCase):
    def test_posted_lines_reads_only_sealed_public_fields(self):
        self.post(
            sealed_line(6001, 601, extra_field="SYNTHETIC extra"),
            # More than 3 h (e) before NOW, after NOW, and not a time: not posted lately.
            sealed_line(6002, 602, at="2026-12-14T05:59:59Z"),
            sealed_line(6003, 603, at="2026-12-14T09:00:01Z"),
            sealed_line(6004, 604, at="SYNTHETIC: not a time"),
            # A reveal line, an old unsealed line and a line whose id is not a number.
            {"revealed": True, "seal_sha256": "cd" * 32, "revealed_at_utc": "2026-12-14T08:50:00Z", "salt": "00",
             "record": {"question_id": 6005}},
            {"question_id": 6006, "url": "https://www.metaculus.com/questions/606", "probability": 0.35,
             "recorded_at_utc": "2026-12-14T08:50:00Z"},
            sealed_line(True, 607),
            # Exactly 3 h before NOW: still in the window.
            sealed_line(6008, 608, at="2026-12-14T06:00:00Z"),
        )
        lines = shadow.posted_lines(self.ledger, now=NOW)
        self.assertEqual([line["question_id"] for line in lines], [6001, 6008])
        for line in lines:
            self.assertEqual(tuple(line), SEALED_LINE_FIELDS)
        self.assertEqual(shadow.posted_lines(Path("code/forecasts/missing.jsonl"), now=NOW), [])

    def test_post_id_from_url_accepts_both_url_forms(self):
        self.assertEqual(shadow.post_id_from_url("https://www.metaculus.com/questions/601"), 601)
        self.assertEqual(shadow.post_id_from_url("https://www.metaculus.com/questions/601/"), 601)
        for other in (
            "https://www.metaculus.com/questions/601/synthetic-title/",
            "https://www.metaculus.com/questions/601/?sub-question=6022",
            "http://www.metaculus.com/questions/601/",
            "https://metaculus.com/questions/601/",
            "https://www.metaculus.com/questions/",
            " https://www.metaculus.com/questions/601/",
            None,
            601,
        ):
            with self.subTest(url=other):
                self.assertIsNone(shadow.post_id_from_url(other))

    def test_strip_crowd_json_removes_every_crowd_field_at_any_depth(self):
        def keys(value):
            found = set()
            if isinstance(value, dict):
                for key, item in value.items():
                    found.add(key)
                    found |= keys(item)
            elif isinstance(value, list):
                for item in value:
                    found |= keys(item)
            return found

        for name in POSTS:
            with self.subTest(post=name):
                post = load_post(name)
                before = json.dumps(post, sort_keys=True)
                self.assertTrue(crowd_markers_in(before))
                stripped = shadow.strip_crowd_json(post)
                text = json.dumps(stripped)
                self.assertEqual(crowd_markers_in(text), [])
                self.assertEqual(keys(stripped) & set(shadow.CROWD_KEYS), set())
                # The post itself is unchanged, and what is not the crowd's stays.
                self.assertEqual(json.dumps(post, sort_keys=True), before)
                self.assertEqual((stripped["id"], stripped["title"]), (post["id"], post["title"]))
                for question in shadow.questions_from_post(stripped):
                    self.assertIsNone(question.num_forecasters)
                    self.assertIsNone(question.num_predictions)
                    self.assertIsNone(getattr(question, "community_prediction_at_access_time", None))
        # The unstripped post does carry the crowd's view into the library's question.
        [live] = parsed("binary", strip=False)
        self.assertEqual((live.num_forecasters, live.community_prediction_at_access_time), (4321, 0.8123))

    def test_my_forecasts_replaced_not_deleted_so_conditionals_parse(self):
        post = load_post("conditional")
        found = []

        def walk(value, keep):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == shadow.MY_FORECASTS:
                        keep.append(item)
                    else:
                        walk(item, keep)
            elif isinstance(value, list):
                for item in value:
                    walk(item, keep)

        walk(shadow.strip_crowd_json(post), found)
        self.assertEqual(found, [{"history": [], "latest": None}] * 4)
        [conditional] = parsed("conditional")
        self.assertIsInstance(conditional, ConditionalQuestion)
        for part in (conditional.parent, conditional.child, conditional.question_yes, conditional.question_no):
            self.assertFalse(part.already_forecasted)
            self.assertFalse(part.previous_forecasts)
        # The live path's earlier forecast is on the unstripped post.
        [live] = parsed("conditional", strip=False)
        self.assertTrue(live.parent.previous_forecasts)

        # Deleting my_forecasts instead breaks the library's conditional parser.
        def deleted(value):
            if isinstance(value, dict):
                return {key: deleted(item) for key, item in value.items() if key != shadow.MY_FORECASTS}
            if isinstance(value, list):
                return [deleted(item) for item in value]
            return value

        with self.assertRaises(Exception):
            shadow.questions_from_post(deleted(post))

    def test_every_question_field_is_classified(self):
        self.assertEqual(shadow.KEPT_FIELDS & shadow.DROPPED_FIELDS, frozenset())
        classes = (
            MetaculusQuestion, BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DiscreteQuestion,
            DateQuestion, ConditionalQuestion,
        )
        for cls in classes:
            with self.subTest(cls=cls.__name__):
                self.assertEqual(set(cls.model_fields) - shadow.KEPT_FIELDS - shadow.DROPPED_FIELDS, set())
        for name in POSTS:
            for question in parsed(name):
                with self.subTest(post=name, question=question.id_of_question):
                    card = shadow.shadow_card(question)
                    for part in [card] + [card[field] for field in shadow.PART_FIELDS if field in card]:
                        self.assertLessEqual(set(part) - {"class"}, shadow.KEPT_FIELDS)
                    text = json.dumps(card)
                    self.assertEqual([marker for marker in CROWD_MARKERS if marker in text], [])
                    back = shadow.question_from_card(json.loads(text))
                    self.assertIs(type(back), type(question))
                    self.assertEqual(back.api_json, {})
                    self.assertEqual(back.close_time, question.close_time)
        # A card with any other field, or of another class, is refused.
        card = card_of("binary")
        with self.assertRaises(ValueError):
            shadow.question_from_card({**card, "num_forecasters": 4321})
        with self.assertRaises(ValueError):
            shadow.question_from_card({**card, "class": "GroupOfQuestions"})

    def test_live_prompt_from_card_matches_live_prompt_from_question(self):
        async def prompts_for(question):
            meter = shadow_meter(log_path=f"out/prompts-{next(self.counter)}.jsonl")
            bot = PromptCatcher(meter=meter, alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
            with meter.shadow_question(main._question_tag(question)):
                notepad = await bot._initialize_notepad(question)
                async with bot._note_pad_lock:
                    bot._note_pads.append(notepad)
                try:
                    await bot._make_prediction_with(1, question, agent_loop.RESEARCH_POINTER)
                finally:
                    await bot._remove_notepad(question)
            return bot.prompts

        for name in POSTS:
            live_questions = {q.id_of_question: q for q in parsed(name, strip=False)}
            for question in parsed(name):
                with self.subTest(post=name, question=question.id_of_question):
                    card = json.loads(json.dumps(shadow.shadow_card(question)))
                    from_card = run_virtual(prompts_for(shadow.question_from_card(card)), VirtualTimeLoop(START))
                    from_live = run_virtual(
                        prompts_for(live_questions[question.id_of_question]), VirtualTimeLoop(START)
                    )
                    self.assertEqual(len(from_card), 4 if name == "conditional" else 1)
                    self.assertEqual(from_card, from_live)
                    for prompt in from_card:
                        self.assertIn(LIVE_PROMPT_MARK, prompt)
                        self.assertEqual([marker for marker in CROWD_MARKERS if marker in prompt], [])

    def test_group_card_is_the_posted_sub_question(self):
        # Two of the group's three sub-questions were posted: one read, a card each.
        self.post(sealed_line(6021, 620), sealed_line(6023, 620))
        code, fake, _ = self.cards([load_post("group")])
        self.assertEqual(code, 0)
        self.assertEqual(fake.read_ids(), [620])
        cards = self.handed_cards()
        self.assertEqual([shadow.card_ids(card) for card in cards], [[6021], [6023]])
        self.assertEqual([card["class"] for card in cards], ["NumericQuestion"] * 2)
        self.assertEqual([card["upper_bound"] for card in cards], [200.0, 250.0])
        self.assertEqual([card["group_question_option"] for card in cards], ["SYNTHETIC Northtown", "SYNTHETIC Easttown"])
        plan = self.plan()
        self.assertEqual(
            plan["due"],
            [
                {"question_ids": [6021], "post_id": 620, "close_time_utc": "2026-12-14T11:00:00Z"},
                {"question_ids": [6023], "post_id": 620, "close_time_utc": "2026-12-14T11:00:00Z"},
            ],
        )
        self.assertEqual(plan["skipped"], [])
        # A posted id the post no longer holds is skipped as not found.
        self.fresh()
        self.post(sealed_line(6029, 620))
        self.cards([load_post("group")])
        self.assertEqual(self.plan()["skipped"], [{"question_id": 6029, "post_id": 620, "reason": "not_found"}])
        self.assertEqual(self.outputs(), {"loop": "no", "record": "yes"})

    def test_conditional_card_covers_its_four_ids(self):
        self.post(*lines_for("conditional"))
        code, fake, _ = self.cards([load_post("conditional")])
        self.assertEqual(code, 0)
        self.assertEqual(fake.read_ids(), [610])
        [card] = self.handed_cards()
        self.assertEqual(card["class"], "ConditionalQuestion")
        self.assertEqual(shadow.card_ids(card), [6011, 6012, 6013, 6014])
        self.assertEqual([card[part]["class"] for part in shadow.PART_FIELDS], ["BinaryQuestion"] * 4)
        self.assertEqual(
            self.plan()["due"],
            [{"question_ids": [6011, 6012, 6013, 6014], "post_id": 610, "close_time_utc": "2026-12-14T11:00:00Z"}],
        )
        # One budget share for the card, not four (rule: US$1.50 a question).
        self.assertEqual(self.plan()["run_budget_usd"], "1.50")

    def test_conditional_never_reaffirms(self):
        card_question = shadow.question_from_card(card_of("conditional"))
        self.assertFalse(card_question.parent.previous_forecasts)
        [live_question] = parsed("conditional", strip=False)
        self.assertTrue(live_question.parent.previous_forecasts)
        bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
        self.assertEqual(bot.force_reforecast_in_conditional, frozenset({"parent", "child"}))
        # Even given the live path's earlier forecasts, every part gets its own final turn.
        for question in (card_question, live_question):
            with self.subTest(earlier_forecasts=bool(question.parent.previous_forecasts)):
                model = ScriptedModel([Reply(text="SYNTHETIC notes.")] * 2)
                run = self.forecast(question, model)
                self.assertEqual(model.final_calls, 4)
                self.assertEqual(sorted(run.answer.payloads), [6011, 6012, 6013, 6014])
                self.assertNotIn("reaffirm", run.answer.reasoning.lower())

    def test_due_rules(self):
        season = season_from_env({})
        [question] = parsed("binary")

        def reason(**update):
            return shadow.due_reason(question.model_copy(update=update), now=NOW, season=season)

        self.assertIsNone(reason())
        self.assertEqual(reason(tournament_slugs=["synthetic-fall-cup"]), "not_minibench")
        self.assertIsNone(reason(tournament_slugs=["synthetic-fall-cup", "minibench-2026-12-14"]))
        self.assertEqual(reason(close_time=NOW), "closed")
        self.assertEqual(reason(close_time=None), "closed")
        self.assertEqual(reason(state=QuestionState.CLOSED), "closed")
        self.assertEqual(reason(state=QuestionState.RESOLVED), "closed")
        self.assertEqual(reason(state=QuestionState.UPCOMING), "not_open")
        self.assertEqual(reason(open_time=NOW + timedelta(minutes=1)), "not_open")
        # (rule) 20 minutes for the question and 5 of slack: under 25 minutes left is too late.
        self.assertEqual(reason(close_time=NOW + timedelta(minutes=24, seconds=59)), "closing_soon")
        self.assertIsNone(reason(close_time=NOW + timedelta(minutes=25)))

        # Through the cards job: each is skipped with its code, and nothing goes to the loop.
        posts = {name: load_post(name) for name in ("binary", "numeric", "discrete", "date")}
        posts["binary"]["projects"]["tournament"][0]["slug"] = "synthetic-fall-cup"
        for holder in (posts["numeric"], posts["numeric"]["question"]):
            holder["scheduled_close_time"] = "2026-12-14T09:10:00Z"
        for holder in (posts["discrete"], posts["discrete"]["question"]):
            holder["open_time"] = "2026-12-14T10:00:00Z"
        for holder in (posts["date"], posts["date"]["question"]):
            holder["scheduled_close_time"] = "2026-12-14T08:59:00Z"
        self.post(*lines_for("binary", "numeric", "discrete", "date"))
        code, fake, _ = self.cards(list(posts.values()))
        self.assertEqual(code, 0)
        self.assertEqual(
            self.plan()["skipped"],
            [
                {"question_id": 6001, "post_id": 601, "reason": "not_minibench"},
                {"question_id": 6003, "post_id": 603, "reason": "closing_soon"},
                {"question_id": 6004, "post_id": 604, "reason": "not_open"},
                {"question_id": 6005, "post_id": 605, "reason": "closed"},
            ],
        )
        self.assertEqual((self.plan()["due"], self.plan()["run_budget_usd"]), ([], "0"))
        self.assertFalse((self.handoff / shadow.CARDS_FILE).exists())
        self.assertEqual(self.outputs(), {"loop": "no", "record": "yes"})

    def test_skipped_posts_get_a_not_due_line_and_are_not_fetched_again(self):
        post = load_post("binary")
        post["projects"]["tournament"][0]["slug"] = "synthetic-fall-cup"
        self.post(sealed_line(6001, 601))
        self.cards([post])
        self.assertEqual(self.outputs(), {"loop": "no", "record": "yes"})
        # The loop job was skipped; the record job writes the skip.
        self.assertEqual(self.record("skipped"), 0)
        [line] = self.log(shadow.STATUS_FILE)
        self.assertEqual(tuple(line), shadow.STATUS_FIELDS)
        self.assertEqual(
            (line["question_id"], line["status"], line["stop_reason"], line["url"], line["run_id"]),
            (6001, "not_due", "not_minibench", "https://www.metaculus.com/questions/601/", RUN_ID),
        )
        [run] = self.log(shadow.RUNS_FILE)
        self.assertEqual(
            (run["run_id"], run["outcome"], run["due_ids"], run["skipped_ids"], run["run_lost_usd"]),
            (777, "recorded", [], [6001], "0"),
        )
        self.assertFalse((self.log_dir / shadow.SPEND_FILE).exists())
        # Recording the same run again adds nothing.
        self.assertEqual(self.record("skipped"), 0)
        self.assertEqual(len(self.log(shadow.STATUS_FILE)), 1)
        # Twenty minutes later the post is not read again.
        code, fake, _ = self.cards([post], now=NOW + timedelta(minutes=20))
        self.assertEqual((code, fake.calls), (0, []))
        self.assertEqual(self.shown[-1], "Shadow: no posted question is due.")
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})


# ==================================================================== reading Metaculus


class MetaculusReads(ShadowCase):
    def test_one_get_a_post_no_retry_and_gap(self):
        self.post(*lines_for("binary", "numeric", "group"))
        code, fake, _ = self.cards([load_post(name) for name in ("binary", "numeric", "group")])
        self.assertEqual(code, 0)
        # One read a post, the group's three ids included.
        self.assertEqual([call["url"] for call in fake.calls],
                         [f"{shadow.METACULUS_API}/posts/{post_id}/" for post_id in (601, 603, 620)])
        for call in fake.calls:
            self.assertEqual(call["headers"], {"Authorization": f"Token {FAKE_TOKEN}", "Accept-Language": "en"})
            # (rule) forecasting-tools' 30 s a request and 3.5 s between requests.
            self.assertEqual(call["timeout"], 30.0)
        self.assertEqual(fake.sleeps, [3.5, 3.5])
        self.assertEqual([call["at"] for call in fake.calls], [0.0, 4.0, 8.0])
        self.assertEqual(len(self.handed_cards()), 5)
        self.assertIn("3 post(s) read", self.shown[-1])

        # A read that fails is made once, not retried, and its questions stay due for a later run.
        self.fresh()
        self.post(*lines_for("binary", "date", "discrete"))
        failing = FakePosts(
            [load_post(name) for name in ("binary", "date", "discrete")],
            statuses={605: 500},
            errors={601: requests.ConnectionError("SYNTHETIC: the connection dropped")},
        )
        failing.by_id[604] = "SYNTHETIC: not an object"
        self.cards(failing)
        self.assertEqual(failing.read_ids(), [601, 605, 604])
        self.assertEqual((self.plan()["due"], self.plan()["skipped"]), ([], []))
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
        code, again, _ = self.cards([load_post(name) for name in ("binary", "date", "discrete")])
        self.assertEqual(again.read_ids(), [601, 605, 604])
        self.assertEqual(len(self.plan()["due"]), 3)

    def test_403_or_429_stops_every_metaculus_request(self):
        for status in (403, 429):
            with self.subTest(status=status):
                self.fresh()
                names = ("binary", "multiple_choice", "numeric")
                self.post(*lines_for(*names))
                code, fake, _ = self.cards([load_post(name) for name in names], statuses={602: status})
                self.assertEqual(code, 0)
                self.assertEqual(fake.read_ids(), [601, 602])
                # The question read before the refusal goes ahead; the rest stay due.
                self.assertEqual([entry["question_ids"] for entry in self.plan()["due"]], [[6001]])
                self.assertEqual(self.plan()["skipped"], [])
                self.assertTrue(self.shown[-1].endswith(f"Metaculus reads stopped: Metaculus answered {status}."))
        reader = FakePosts([load_post("binary")], statuses={601: 429}).reader()
        self.assertIsNone(reader.post(601))
        self.assertEqual(reader.stopped, "Metaculus answered 429")
        self.assertIsNone(reader.post(601))
        self.assertEqual(reader.requests, 1)
        with self.assertRaises(shadow.ShadowSettingError):
            shadow.MetaculusReader(token=" ")


# ==================================================================== giving way


class Yielding(ShadowCase):
    def test_yields_while_a_live_run_is_queued_or_running(self):
        self.post(*lines_for("binary"))
        for workflow in shadow.LIVE_WORKFLOWS:
            for status in ("queued", "in_progress", "waiting", "requested", "pending"):
                with self.subTest(workflow=workflow, status=status):
                    github = FakeGitHub(live={workflow: [{"id": 1, "status": status}]})
                    code, fake, _ = self.cards([load_post("binary")], github=github)
                    self.assertEqual((code, fake.calls), (0, []))
                    self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
                    self.assertEqual(self.shown[-1], "Shadow: a live run is queued or running, so nothing is planned.")
        done = {workflow: [{"id": 1, "status": "completed", "conclusion": "success"}] for workflow in shadow.LIVE_WORKFLOWS}
        code, fake, _ = self.cards([load_post("binary")], github=FakeGitHub(live=done))
        self.assertEqual(fake.read_ids(), [601])
        self.assertEqual(self.outputs(), {"loop": "yes", "record": "yes"})

        # The real client asks GitHub's API with the job's read-only token, and nothing else.
        asked = []

        def opener(request, timeout):
            asked.append((request.full_url, request.get_header("Authorization"), timeout))
            return io.BytesIO(json.dumps({"workflow_runs": [{"id": 9, "status": "queued"}]}).encode("utf-8"))

        api = shadow.GitHubApi(token="SYNTHETIC-github-token", repository="synthetic/bot", opener=opener)
        self.assertTrue(shadow.live_runs_busy(api))
        self.assertEqual(
            asked,
            [("https://api.github.com/repos/synthetic/bot/actions/workflows/run_bot_on_tournament.yaml/runs"
              "?per_page=20&page=1", "Bearer SYNTHETIC-github-token", shadow.GITHUB_TIMEOUT_S)],
        )
        with self.assertRaises(shadow.ShadowSettingError):
            shadow.GitHubApi.from_env({})

    def test_no_read_once_a_live_run_is_queued_between_reads(self):
        names = ("binary", "numeric", "date")
        queued = {"run_bot_on_tournament.yaml": [{"id": 2, "status": "queued"}]}
        for when in ("after the first read", "in the gap before the second read"):
            with self.subTest(when):
                self.fresh()
                self.post(*lines_for(*names))
                github = FakeGitHub()
                fake = FakePosts([load_post(name) for name in names])
                get, sleep = fake.get, fake.sleep

                def queued_get(url, **kwargs):
                    response = get(url, **kwargs)
                    if when == "after the first read":
                        github.live = queued
                    return response

                def queued_sleep(seconds):
                    sleep(seconds)
                    github.live = queued

                fake.get = queued_get
                if when != "after the first read":
                    fake.sleep = queued_sleep
                code, fake, _ = self.cards(fake, github=github)
                self.assertEqual((code, fake.read_ids()), (0, [601]))
                self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
                self.assertEqual(self.shown[-1], "Shadow: a live run was queued while the posts were read, "
                                                 "so nothing is planned (1 post(s) read).")
                self.assertFalse((self.handoff / shadow.PLAN_FILE).exists())

    def test_a_log_that_was_not_read_halts_unless_its_branch_is_absent(self):
        """A failed checkout of shadow-log must not read as "no log yet": the caps and the shadowed ids are there."""
        halted = "Shadow halted: shadow-log exists but its log was not read (checkout: {}). " \
                 "Nothing is planned until the log can be read."
        cases = {
            # name: (log folder there, checkout outcome, GitHub fake, halts)
            "the first run: no branch yet": (False, "failure", FakeGitHub(), False),
            "checkout failed, branch there": (False, "failure", FakeGitHub(branches={"shadow-log"}), True),
            "no folder, outcome not known": (False, "", FakeGitHub(branches={"shadow-log"}), True),
            "a record job pushed the branch": (
                False, "", FakeGitHub(jobs={555: [{"name": "record", "conclusion": "success"}]}), True),
            "GitHub cannot say": (False, "failure", FakeGitHub(branch_error=ConnectionRefusedError("SYNTHETIC")), True),
            "folder there, checkout failed": (True, "failure", FakeGitHub(branches={"shadow-log"}), True),
            "folder there, checkout succeeded": (True, "success", FakeGitHub(branches={"shadow-log"}), False),
        }
        for name, (folder, outcome, github, halts) in cases.items():
            with self.subTest(name):
                self.fresh()
                self.post(*lines_for("binary"))
                if folder:
                    self.log_dir.mkdir(parents=True)
                env = self.env(**{shadow.LOG_CHECKOUT_ENV: outcome})
                code, fake, _ = self.cards([load_post("binary")], env=env, github=github)
                if halts:
                    self.assertEqual((code, fake.calls), (1, []))
                    self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
                    self.assertTrue(self.shown[-1].startswith("Shadow halted: "), self.shown[-1])
                    self.assertFalse((self.handoff / shadow.PLAN_FILE).exists())
                else:
                    self.assertEqual((code, fake.read_ids()), (0, [601]))
                    self.assertEqual(self.outputs(), {"loop": "yes", "record": "yes"})
                self.assertEqual(("branch", "shadow-log") in github.calls, not (folder and outcome == "success"))
        self.assertEqual(self.shown[-1], "Shadow plan: 1 due, 0 left for a later run, 0 skipped, 1 post(s) read, "
                                         "run budget US$1.50.")
        self.fresh()
        self.post(*lines_for("binary"))
        self.cards([load_post("binary")], env=self.env(**{shadow.LOG_CHECKOUT_ENV: "failure"}),
                   github=FakeGitHub(branches={"shadow-log"}))
        self.assertEqual(self.shown[-1], halted.format("failure"))

        # The real client asks for the branch; 404 means it does not exist, and any other failure raises.
        answers = []

        def opener(request, timeout):
            answers.append(request.full_url)
            status = statuses.pop(0)
            if status != 200:
                raise urllib.error.HTTPError(request.full_url, status, "SYNTHETIC", {}, None)
            return io.BytesIO(json.dumps({"name": "shadow-log"}).encode("utf-8"))

        api = shadow.GitHubApi(token="SYNTHETIC-github-token", repository="synthetic/bot", opener=opener)
        statuses = [200, 404, 500]
        self.assertTrue(api.branch_exists("shadow-log"))
        self.assertFalse(api.branch_exists("shadow-log"))
        with self.assertRaises(urllib.error.HTTPError):
            api.branch_exists("shadow-log")
        self.assertEqual(answers, ["https://api.github.com/repos/synthetic/bot/branches/shadow-log"] * 3)

    def test_a_branch_pushed_with_no_log_folder_is_read_as_an_empty_log(self):
        """
        A record job that wrote no line (its plan download failed, say) pushes shadow-log with
        .gitattributes alone, so the next checkout succeeds with no shadow/ folder. That log was read
        and is empty, so the halt names the run that spent and how to record it, and ends once it is.
        """
        runs = [{"id": 555, "status": "completed", "conclusion": "failure"}]
        jobs = {555: [{"name": "cards", "conclusion": "success"}, {"name": "loop", "conclusion": "success"},
                      {"name": "record", "conclusion": "failure"}]}
        github = FakeGitHub(branches={"shadow-log"}, runs=runs, jobs=jobs)
        self.post(*lines_for("binary"))
        self.log_dir.parent.mkdir(parents=True)
        (self.log_dir.parent / ".gitattributes").write_text("shadow/*.jsonl merge=union\n", encoding="utf-8")
        env = self.env(**{shadow.LOG_CHECKOUT_ENV: "success"})
        code, fake, _ = self.cards([load_post("binary")], env=env, github=github)
        self.assertEqual((code, fake.calls), (1, []))
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
        self.assertEqual(
            self.shown[-1],
            "Shadow halted: earlier runs spent and were not recorded: 555. "
            "Record each with: python shadow.py recover --run-id N --log shadow.",
        )
        self.assertEqual(
            shadow.recover_command(555, log_dir=self.log_dir, artifact_dir=None, lost_usd=Decimal("4.50"),
                                   environ={}, now=NOW),
            0,
        )
        code, fake, _ = self.cards([load_post("binary")], env=env, github=github)
        self.assertEqual((code, fake.read_ids()), (0, [601]))
        # A checkout that failed, or whose outcome is not known, still halts when the branch exists.
        for outcome in ("failure", ""):
            with self.subTest(outcome=outcome):
                self.fresh()
                self.post(*lines_for("binary"))
                self.log_dir.parent.mkdir(parents=True)
                code, fake, _ = self.cards([load_post("binary")], env=self.env(**{shadow.LOG_CHECKOUT_ENV: outcome}),
                                           github=FakeGitHub(branches={"shadow-log"}))
                self.assertEqual((code, fake.calls), (1, []))
                self.assertIn("shadow-log exists but its log was not read", self.shown[-1])

    def test_unrecorded_run_halts_until_recovered(self):
        self.post(*lines_for("binary"))
        runs = [
            {"id": 555, "status": "completed", "conclusion": "failure"},  # spent, not recorded
            {"id": 556, "status": "completed", "conclusion": "failure"},  # its loop and record jobs were skipped
            {"id": 557, "status": "completed", "conclusion": "success"},  # its record job pushed
            {"id": 558, "status": "in_progress", "conclusion": None},  # still running
            {"id": 777, "status": "in_progress", "conclusion": None},  # this run
        ]
        jobs = {
            555: [{"name": "cards", "conclusion": "success"}, {"name": "loop", "conclusion": "failure"},
                  {"name": "record", "conclusion": "skipped"}],
            556: [{"name": "cards", "conclusion": "failure"}, {"name": "loop", "conclusion": "skipped"},
                  {"name": "record", "conclusion": "skipped"}],
        }
        github = FakeGitHub(runs=runs, jobs=jobs)
        code, fake, _ = self.cards([load_post("binary")], github=github)
        self.assertEqual((code, fake.calls), (1, []))
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
        self.assertEqual(
            self.shown[-1],
            "Shadow halted: earlier runs spent and were not recorded: 555. "
            "Record each with: python shadow.py recover --run-id N --log shadow.",
        )
        # With no run recorded yet, every run is looked for; one that succeeded or is still running is not looked into.
        self.assertIn(("runs", shadow.SHADOW_WORKFLOW, None), github.calls)
        self.assertEqual([call for call in github.calls if call[0] == "jobs"], [("jobs", 555), ("jobs", 556)])

        # Without its artifacts or an amount, recover records nothing.
        self.assertEqual(shadow.recover_command(555, log_dir=self.log_dir, artifact_dir=None, environ={}, now=NOW), 2)
        self.assertFalse((self.log_dir / shadow.RUNS_FILE).exists())
        # With what it may have spent: booked as lost, and the halt ends.
        self.assertEqual(
            shadow.recover_command(555, log_dir=self.log_dir, artifact_dir=None, lost_usd=Decimal("4.50"),
                                   environ={}, now=NOW),
            0,
        )
        [lost] = self.log(shadow.SPEND_FILE)
        self.assertEqual((lost["event"], lost["run_mode"], lost["cap_basis_usd"]), ("run_lost", "shadow", "4.50"))
        [run] = self.log(shadow.RUNS_FILE)
        self.assertEqual((run["run_id"], run["outcome"], run["run_lost_usd"]), (555, "recovered", "4.50"))
        code, fake, _ = self.cards([load_post("binary")], github=github)
        self.assertEqual((code, fake.read_ids()), (0, [601]))
        # Recovering it again books nothing more.
        self.assertEqual(
            shadow.recover_command(555, log_dir=self.log_dir, artifact_dir=None, lost_usd=Decimal("1.00"),
                                   environ={}, now=NOW),
            0,
        )
        self.assertEqual(len(self.log(shadow.SPEND_FILE)), 1)

        # With its artifacts: the lines pass the gate as the record job's would,
        # and what the run did not book of its budget is booked as lost.
        artifacts = Path("artifacts-559")
        (artifacts / "out").mkdir(parents=True)
        plan = {
            "plan_version": 1, "run_id": "559", "created_at_utc": "2026-12-14T08:57:00Z",
            "due": [{"question_ids": [6001], "post_id": 601, "close_time_utc": "2026-12-14T11:00:00Z"}],
            "skipped": [], "run_budget_usd": "1.50",
        }
        (artifacts / shadow.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
        append_json_line(
            artifacts / "out" / shadow.SPEND_FILE,
            {"spend_version": spend.SPEND_VERSION, "recorded_at_utc": "2026-12-14T09:01:00Z", "utc_day": DAY,
             "run_mode": "shadow", "dry_run": False, "event": "model_call", "question_id": 6001,
             "purpose": "shadow_research", "cap_basis_usd": "0.40"},
        )
        self.assertEqual(shadow.recover_command(559, log_dir=self.log_dir, artifact_dir=artifacts, environ={}, now=NOW), 0)
        run = self.log(shadow.RUNS_FILE)[-1]
        # (c) 1.50 - 0.40 = 1.10
        self.assertEqual((run["run_id"], run["outcome"], run["booked_usd"], run["run_lost_usd"]),
                         (559, "recovered", "0.40", "1.10"))
        self.assertEqual(shadow.recover_command(560, log_dir=self.log_dir, artifact_dir=artifacts, environ={}, now=NOW), 1)

    def test_the_halt_lasts_however_old_the_lost_run_and_however_many_runs_follow(self):
        lost_jobs = [{"name": "cards", "conclusion": "success"}, {"name": "loop", "conclusion": "failure"},
                     {"name": "record", "conclusion": "failure"}]
        halted_jobs = [{"name": "cards", "conclusion": "failure"}, {"name": "loop", "conclusion": "skipped"},
                       {"name": "record", "conclusion": "skipped"}]
        # (SYNTHETIC) newest first: 650 runs the lost run halted, the lost run 555 made 20 days ago, run 500,
        # which the record job recorded on 2026-11-24, and 200 older failed runs. Run 400 was recovered by hand.
        runs = [{"id": 10_000 - n, "status": "completed", "conclusion": "failure", "created_at": "2026-12-13T09:00:00Z"}
                for n in range(650)]
        runs += [{"id": 555, "status": "completed", "conclusion": "failure", "created_at": "2026-11-24T10:30:00Z"},
                 {"id": 500, "status": "completed", "conclusion": "success", "created_at": "2026-11-24T08:00:00Z"}]
        runs += [{"id": 499 - n, "status": "completed", "conclusion": "failure", "created_at": "2026-11-20T08:00:00Z"}
                 for n in range(200)]
        jobs = {run["id"]: halted_jobs for run in runs[:650]}
        jobs[555] = lost_jobs
        append_json_line(self.log_dir / shadow.RUNS_FILE,
                         {"run_id": 500, "outcome": "recorded", "recorded_at_utc": "2026-11-24T10:05:00Z"})
        append_json_line(self.log_dir / shadow.RUNS_FILE,
                         {"run_id": 400, "outcome": "recovered", "recorded_at_utc": "2026-12-13T12:00:00Z"})
        asked = []

        def opener(request, timeout):
            url = urllib.parse.urlparse(request.full_url)
            query = urllib.parse.parse_qs(url.query)
            asked.append((url.path, query))
            if url.path.endswith("/runs"):
                page, per_page = int(query["page"][0]), int(query["per_page"][0])
                body = {"workflow_runs": runs[(page - 1) * per_page: page * per_page]}
            else:
                body = {"jobs": jobs.get(int(url.path.split("/")[-2]), [])}
            return io.BytesIO(json.dumps(body).encode("utf-8"))

        api = shadow.GitHubApi(token="SYNTHETIC-github-token", repository="synthetic/bot", opener=opener)
        found = shadow.unrecorded_runs(api, self.log_dir / shadow.RUNS_FILE, now=NOW, current_run_id=777)
        self.assertEqual(found, [555])
        listings = [query for path, query in asked if path.endswith("/runs")]
        looked_into = [int(path.split("/")[-2]) for path, _ in asked if path.endswith("/jobs")]
        # (c) 852 runs at 100 a page: the seventh holds 555, 500 and the first runs made before the start, the
        # day before run 500 was recorded (the recovered line does not move it). No later page is asked for,
        # and no run made before the start is looked into.
        self.assertEqual([query["page"] for query in listings], [[str(n)] for n in range(1, 8)])
        self.assertTrue(all("created" not in query for query in listings))
        self.assertEqual(sorted(looked_into), sorted([run["id"] for run in runs[:650]] + [555]))

        # Through the cards job: it halts on 555 and reads no post.
        self.post(*lines_for("binary"))
        github = FakeGitHub(runs=runs, jobs=jobs)
        code, fake, _ = self.cards([load_post("binary")], github=github)
        self.assertEqual((code, fake.calls), (1, []))
        self.assertIn(("runs", shadow.SHADOW_WORKFLOW, "2026-11-23"), github.calls)
        self.assertIn(": 555. ", self.shown[-1])

    def test_a_re_run_plans_nothing_and_starts_nothing(self):
        # GitHub keeps the run id when a run is re-run; only GITHUB_RUN_ATTEMPT changes.
        names = ("binary", "numeric", "date")
        self.post(*lines_for(*names))
        env = self.env(**{spend.SHADOW_DAILY_CAP_ENV: "4.50"})
        for attempt in ("2", "x"):
            with self.subTest(attempt=attempt):
                github = FakeGitHub()
                code, fake, _ = self.cards([load_post(name) for name in names], github=github,
                                           env=self.env(GITHUB_RUN_ATTEMPT=attempt))
                self.assertEqual((code, fake.calls, github.calls), (1, [], []))
                self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
                self.assertEqual(self.shown[-1], f"Shadow halted: run 777 is a re-run (attempt {attempt}), which "
                                                 "would spend again under a run id already planned. Nothing is "
                                                 "planned; a new run plans afresh.")
                self.output_file.unlink()
        code, _, _ = self.cards([load_post(name) for name in names], env=self.env(GITHUB_RUN_ATTEMPT="1"))
        self.assertEqual((code, self.plan()["run_budget_usd"]), (0, "4.50"))
        # Attempt 1 lost its loop: the record job books the whole budget as lost.
        self.assertEqual(self.record("failure", env=env), 0)
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), Decimal("4.50"))
        # Attempt 2 ("Re-run failed jobs") runs the loop job again on the same plan and cards: it starts
        # nothing, and fails, so the record job re-run with it is told the loop failed.
        model = ScriptedModel()
        rerun = self.env(GITHUB_RUN_ATTEMPT="2", **{spend.SHADOW_DAILY_CAP_ENV: "4.50"})
        self.assertEqual(self.loop(model, env=rerun), 1)
        self.assertEqual((model.requests, self.credit_checks), ([], []))
        self.assertFalse(self.out.exists())
        self.assertEqual(self.shown[-1], "Shadow loop: nothing started: run 777 is a re-run (attempt 2), which would "
                                         "spend again under a run id already planned.")
        self.assertEqual(self.record("failure", env=rerun), 0)
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), Decimal("4.50"))

        # The halt check reads the jobs of every attempt, so a re-run's skipped jobs do not hide a lost loop.
        asked = []

        def opener(request, timeout):
            asked.append(request.full_url)
            return io.BytesIO(json.dumps({"jobs": []}).encode("utf-8"))

        shadow.GitHubApi(token="SYNTHETIC-github-token", repository="synthetic/bot", opener=opener).jobs(555)
        self.assertEqual(asked,
                         ["https://api.github.com/repos/synthetic/bot/actions/runs/555/jobs?per_page=100&filter=all"])

    def test_a_re_run_does_not_hide_a_loop_that_attempt_one_lost(self):
        """
        Attempt 1's loop job wrote part of out/ and then failed, and its record job did not push.
        "Re-run failed jobs" runs both again, and the record job reads attempt 1's plan and out/, but
        needs.loop.result is attempt 2's. So the re-run's loop job must fail for the rest of the run
        budget to be booked as lost.
        """
        names = ("binary", "numeric", "date")
        self.post(*lines_for(*names))
        env = self.env(**{spend.SHADOW_DAILY_CAP_ENV: "4.50"})
        code, _, _ = self.cards([load_post(name) for name in names], env=env)
        self.assertEqual((code, self.plan()["run_budget_usd"]), (0, "4.50"))
        self.assertEqual(self.loop(ResearchingModel(), env=env), 0)
        written = spend.shadow_spent(self.out_lines(shadow.SPEND_FILE), day=None)
        self.assertGreater(written, ZERO)
        # Attempt 2. GitHub marks a job failed when a step exits with a code other than 0.
        rerun = self.env(GITHUB_RUN_ATTEMPT="2", **{spend.SHADOW_DAILY_CAP_ENV: "4.50"})
        model = ScriptedModel()
        loop_code = self.loop(model, env=rerun)
        self.assertEqual((loop_code, model.requests), (1, []))
        self.assertEqual(self.record("success" if loop_code == 0 else "failure", env=rerun), 0)
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), Decimal("4.50"))
        [run] = self.log(shadow.RUNS_FILE)
        self.assertEqual((run["run_id"], run["loop_result"], Decimal(run["run_lost_usd"])),
                         (777, "failure", Decimal("4.50") - written))


# ==================================================================== money


class Money(ShadowCase):
    def test_run_budget_rules(self):
        caps = spend.ShadowCaps(daily=Decimal("12.00"), total=Decimal("40.00"), until_utc_day="2026-12-20")

        def budget(n_due, today=DAY, spent_today=ZERO, spent_total=ZERO, the_caps=caps):
            return spend.shadow_run_budget(the_caps, spent_today=spent_today, spent_total=spent_total, n_due=n_due,
                                           today=today)

        self.assertEqual(budget(0), ZERO)
        # (rule) US$1.50 a question, then the daily and the total caps.
        self.assertEqual(budget(1), Decimal("1.50"))
        self.assertEqual(budget(5), Decimal("7.50"))
        self.assertEqual(budget(60), Decimal("12.00"))
        self.assertEqual(budget(60, spent_total=Decimal("37.01")), Decimal("2.99"))
        # Under one question's cap, nothing starts.
        self.assertEqual(budget(60, spent_today=Decimal("10.51")), ZERO)
        self.assertEqual(budget(60, today="2026-12-21"), ZERO)
        self.assertEqual(budget(60, the_caps=spend.ShadowCaps(Decimal("12.00"), Decimal("40.00"), None)), ZERO)
        # What the shadow's spend lines book: model calls and lost runs, erring high on what cannot be read.
        lines = [
            {"event": "model_call", "utc_day": DAY, "cap_basis_usd": "0.25"},
            {"event": "run_lost", "utc_day": DAY, "cap_basis_usd": "1.00"},
            {"event": "model_call", "utc_day": "2026-12-13", "cap_basis_usd": "2.00"},
            {"event": "call_refused", "utc_day": DAY, "cap_basis_usd": "5.00"},
            {"event": "model_call", "utc_day": DAY, "cap_basis_usd": "Unknown"},
            {"event": "model_call", "utc_day": "SYNTHETIC", "cap_basis_usd": "0.10"},
        ]
        # (c) 0.25 + 1.00 + 1.50 + 0.10 = 2.85 today, and 2.00 more in all.
        self.assertEqual(spend.shadow_spent(lines, day=DAY), Decimal("2.85"))
        self.assertEqual(spend.shadow_spent(lines, day=None), Decimal("4.85"))
        self.log_dir.mkdir(parents=True)
        (self.log_dir / shadow.SPEND_FILE).write_text("SYNTHETIC: not JSON\n", encoding="utf-8")
        self.assertEqual(spend.shadow_spent(shadow.read_spend_lines(self.log_dir / shadow.SPEND_FILE), day=DAY),
                         Decimal("1.50"))

        # Through the cards job: under one question's cap left today, nothing is planned and no post is read.
        names = ("binary", "numeric", "date")
        self.post(*lines_for(*names))
        (self.log_dir / shadow.SPEND_FILE).write_text(
            json.dumps({"event": "run_lost", "utc_day": DAY, "run_mode": "shadow", "cap_basis_usd": "10.51"}) + "\n",
            encoding="utf-8",
        )
        code, fake, _ = self.cards([load_post(name) for name in names])
        self.assertEqual((code, fake.calls), (0, []))
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
        self.assertIn("under one question's US$1.50 left", self.shown[-1])

        # A budget for two of three cards: all three go to the loop, and the meter refuses the third.
        self.fresh()
        self.post(*lines_for(*names))
        env = self.env(**{spend.SHADOW_DAILY_CAP_ENV: "3.00"})
        self.cards([load_post(name) for name in names], env=env)
        self.assertEqual((self.plan()["run_budget_usd"], len(self.plan()["due"])), ("3.00", 3))
        self.assertEqual(self.loop(ResearchingModel(), env=env), 0)
        self.assertEqual(
            sorted(self.statuses(self.out_lines(shadow.STATUS_FILE))),
            [(6001, "completed", "done"), (6003, "completed", "done"), (6005, "not_started", "no_budget")],
        )
        booked = spend.shadow_spent(self.out_lines(shadow.SPEND_FILE), day=None)
        self.assertGreater(booked, ZERO)
        self.assertLessEqual(booked, Decimal("3.00"))
        # The next run that day sees what this one booked.
        self.assertEqual(self.record(), 0)
        self.post(sealed_line(6002, 602, at="2026-12-14T09:30:00Z"))
        self.cards([load_post("multiple_choice")], env=env, now=NOW + timedelta(minutes=40))
        self.assertEqual(self.plan()["run_budget_usd"], "1.50")
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), booked)

    def test_credit_floor_refuses_unknown_or_low_credit(self):
        floor = Decimal("10.00")
        unknown = credit.Credit(None, None, "SYNTHETIC: unknown")
        # (c) 11.50 - 0 - 1.50 = 10.00, at the floor; 11.49 is under it; and 14.00 - 3.00 - 1.50 = 9.50.
        self.assertIsNone(shadow.credit_reason(credit.Credit(Decimal("11.50"), None), held=ZERO, floor=floor))
        self.assertEqual(shadow.credit_reason(credit.Credit(Decimal("11.49"), None), held=ZERO, floor=floor),
                         "credit_floor")
        self.assertEqual(
            shadow.credit_reason(credit.Credit(Decimal("14.00"), None), held=Decimal("3.00"), floor=floor),
            "credit_floor",
        )
        self.assertEqual(shadow.credit_reason(unknown, held=ZERO, floor=floor), "credit_floor")

        names = ("binary", "numeric")
        self.post(*lines_for(*names))
        self.cards([load_post(name) for name in names])
        refused = [(6001, "not_started", "credit_floor"), (6003, "not_started", "credit_floor")]
        cases = {
            "low": ("11.49", self.env()),
            "unknown": (None, self.env()),
            # A float is never read as money (credit.py): the credit is unknown.
            "float": (100.0, self.env()),
            "no key": ("100.00", self.env(OPENROUTER_API_KEY=None)),
            # (c) the floor is twice the live cap of 6.00: 13.49 - 1.50 = 11.99 < 12.00.
            "live cap": ("13.49", self.env(**{spend.CAP_ENV: "6.00", spend.CAP_UNTIL_ENV: "2026-12-31"})),
        }
        for case, (remaining, env) in cases.items():
            with self.subTest(case=case):
                shutil.rmtree(self.out, ignore_errors=True)
                model = ScriptedModel()
                self.assertEqual(self.loop(model, env=env, remaining=remaining), 0)
                self.assertEqual(model.requests, [])
                self.assertEqual(self.statuses(self.out_lines(shadow.STATUS_FILE)), refused)
        # With enough credit both start, and the key is checked before each start.
        shutil.rmtree(self.out)
        self.credit_checks.clear()
        self.assertEqual(self.loop(ResearchingModel(), remaining="13.50"), 0)
        self.assertEqual([status for _, status, _ in self.statuses(self.out_lines(shadow.STATUS_FILE))],
                         ["completed", "completed"])
        self.assertEqual(self.credit_checks, [OPENROUTER_KEY, OPENROUTER_KEY])

    def test_credit_floor_counts_calls_still_in_flight(self):
        """A call in flight is not billed yet, so the key's credit does not show it; the floor check must."""

        class SlowFirstCallFor(ResearchingModel):
            def __init__(self, marker):
                super().__init__()
                self.marker, self.slowed = marker, False

            def _next(self, n):
                reply = super()._next(n)
                if not self.slowed and self.marker in json.dumps(self.requests[-1]["messages"], default=str):
                    self.slowed, reply.seconds = True, 300.0
                return reply

        env = self.env()
        settings = shadow.settings_from_env(env)
        self.assertEqual(settings.floor_on(DAY), Decimal("10.00"))
        cards = [binary_card(n, NOW + timedelta(hours=3, minutes=10 * n)) for n in (41, 42, 43)]
        model = SlowFirstCallFor("event number 42")
        checks = []

        def credit_fetch(api_key):
            at = asyncio.get_running_loop().time() - START
            # (SYNTHETIC) US$13.00 left at the first two starts, US$12.99 when 7041 has ended.
            remaining = "13.00" if at == 0 else "12.99"
            checks.append((at, remaining, captured["meter"].in_flight))
            return {"data": {"limit": "200.00", "limit_remaining": remaining}}

        captured = {}

        def factory(meter):
            captured["meter"] = meter
            return lambda: FakeToolBox(meter)

        outcomes, _ = shadow.run_in_shadow(
            env, settings, cards=cards, budget=Decimal("40.00"), out_dir=self.out, run_id=RUN_ID, at_once=2,
            now_utc=virtual_now, complete=functools.partial(metered_completion, acompletion=model),
            toolbox_factory=factory, credit_fetch=credit_fetch,
            python_status=SandboxStatus(on=False, why="SYNTHETIC: off in the tests"),
            runner_loop=lambda coroutine: run_virtual(coroutine, VirtualTimeLoop(start=START)),
        )
        by_id = {outcome.question_ids[0]: (outcome.status, outcome.reason) for outcome in outcomes}
        self.assertEqual(by_id[7041], ("completed", None))
        self.assertEqual(by_id[7042], ("completed", None))
        # The check before 7043: 7042 has billed nothing and has its first call in flight.
        [later] = [check for check in checks if check[0] > 0]
        self.assertGreater(later[2], ZERO)
        # (c) 12.99 - 1.50 (7042 may still bill all of its cap) - 1.50 (7043) = 9.99 < 10.00.
        self.assertEqual(by_id[7043], ("not_started", "credit_floor"))

    def searching_run(self, *statuses, names=("binary", "numeric"), turns=2, at_once=1, final=None, cost="0.010"):
        """
        The loop job with the toolbox it makes itself, one question at a time. Each question asks for
        `at_once` searches in each of `turns` turns; the search requests get `statuses` in turn, then answers
        (SYNTHETIC). Returns the status lines and each question's search outcomes, both public.
        """
        left = list(statuses)
        others = self.models.acompletion

        async def acompletion(messages, **kwargs):
            if kwargs["model"] != web_tools.SEARCH_MODEL_ONLINE:
                return await others(messages, **kwargs)
            await asyncio.sleep(1)
            if left:
                status = left.pop(0)
                if isinstance(status, tuple):
                    # (the seconds it takes, the status)
                    await asyncio.sleep(status[0])
                    status = status[1]
                if isinstance(status, BaseException):
                    raise status
                if status != 200:
                    raise StatusError(status)
            text = "Title: SYNTHETIC news\nAddress: https://www.example.org/a\nDate: unknown\nSummary: SYNTHETIC."
            return ScriptedModel().response(Reply(text=text, cost="0.0123"), {"model": kwargs["model"],
                                                                              "messages": messages})

        def research(n):
            done = sum(1 for message in model.requests[-1]["messages"] if message.get("role") == "tool")
            if done >= turns * at_once:
                return Reply(text="SYNTHETIC notes.")
            return Reply(calls=[search(f"SYNTHETIC query {done + i}") for i in range(at_once)], cost=cost)

        model = ScriptedModel(then=research, final=final)
        with mock.patch.object(general_llm, "acompletion", acompletion):
            self.post(*lines_for(*names))
            self.assertEqual(self.cards([load_post(name) for name in names])[0], 0)
            self.assertEqual(self.loop(model, env=self.env(**{shadow.PARALLEL_ENV: "1"}), toolbox=False), 0)
        lines = self.out_lines(shadow.STATUS_FILE)
        outcomes = {line["question_id"]: [] for line in lines}
        for line in self.out_lines(shadow.SPEND_FILE):
            if line.get("purpose") == web_tools.SEARCH_PURPOSE:
                outcomes.setdefault(line["question_id"], []).append(line["outcome"])
        return lines, outcomes

    def test_a_refused_search_leaves_the_other_questions_their_search(self):
        """L8: the first question's search meets 401, 402, 403 or 429; the second question's search still works."""
        failed = "failed (StatusError)"
        for status, first, off in ((401, [failed], 401), (402, [failed], 402), (403, [failed, "ok"], None),
                                   (429, [failed, "ok", "ok"], None)):
            with self.subTest(status):
                self.fresh()
                lines, outcomes = self.searching_run(status)
                self.assertEqual([line["status"] for line in lines], ["completed", "completed"])
                self.assertEqual(outcomes, {6001: first, 6003: ["ok", "ok"]})
                # The public line says whose search went off, and by which status.
                self.assertEqual([line["search_off"] for line in lines], [off, None])
                self.assertEqual(self.record(), 0)
                self.assertEqual([(line["question_id"], line["search_off"]) for line in self.log(shadow.STATUS_FILE)],
                                 [(6001, off), (6003, None)])

    def test_searches_that_only_meet_429_leave_the_forecast_its_money(self):
        """L8: every search of every turn is rate limited; the retries never take what the forecast needs."""
        for name, ids in (("binary", 1), ("conditional", 4)):
            with self.subTest(name):
                self.fresh()
                lines, outcomes = self.searching_run(*[429] * 100, names=(name,), turns=8, at_once=6)
                self.assertEqual([line["status"] for line in lines], ["completed"] * ids)
                self.assertEqual([line["search_off"] for line in lines], [429] * ids)
                # A conditional's spend lines carry its own id, not a part's.
                self.assertGreater(len(outcomes[6010 if ids == 4 else 6001]), 2)
                self.assertLessEqual(Decimal(lines[0]["cost_usd"]), Decimal("1.50"))

    def test_retries_leave_a_failed_forecast_its_second_try(self):
        """
        L8, found by its checker: the live code asks again when a final turn fails. With every search rate
        limited and the first final turn answered 500, the second must still have its money, however many
        turns of research follow the retries.
        """
        for turns, at_once, cost in ((2, 2, "0.010"), (3, 3, "0.010"), (2, 6, "0.010"), (5, 1, "0.010"),
                                     (3, 1, "0.05"), (8, 1, "0.05"), (5, 2, "0.10")):
            with self.subTest(turns=turns, at_once=at_once, cost=cost):
                self.fresh()
                lines, _ = self.searching_run(
                    *[429] * 100, names=("binary",), turns=turns, at_once=at_once, cost=cost,
                    final=lambda prompt, n: Reply(error=StatusError(500)) if n == 1 else Reply(text=live_answer(prompt)))
                self.assertEqual([(line["status"], line["search_off"]) for line in lines], [("completed", 429)])

    def test_retries_leave_a_slow_forecast_the_time_of_its_second_try(self):
        """L8: refusals that take 59 s each and ask for 100 s more, then finals of 150 s (a 500) and 200 s."""
        def slow():
            error = StatusError(429)
            error.litellm_response_headers = {"retry-after": "100"}
            return 59, error

        for turns, at_once in ((1, 1), (2, 1), (3, 3)):
            with self.subTest(turns=turns, at_once=at_once):
                self.fresh()
                lines, _ = self.searching_run(
                    *[slow() for _ in range(40)], names=("binary",), turns=turns, at_once=at_once,
                    final=lambda prompt, n: (Reply(error=StatusError(500), seconds=150) if n == 1
                                             else Reply(text=live_answer(prompt), seconds=200)))
                self.assertEqual([line["status"] for line in lines], ["completed"])

    def test_a_search_lost_to_429_shows_on_every_public_line(self):
        """
        L8, found by its checker: after one 429 told to wait too long, a conditional's other searches may have no
        money left beside its forecasts. Nothing turned its search off, and the public line must say so anyway.
        """
        error = StatusError(429)
        error.litellm_response_headers = {"retry-after": "121"}
        lines, _ = self.searching_run(error, names=("conditional",), turns=8, cost="0.05")
        self.assertEqual([(line["status"], line["search_off"]) for line in lines], [("completed", 429)] * 4)

    def test_a_long_retry_after_does_not_hold_the_question(self):
        """L8: a wait of 850 s would leave a slow forecast no time for its second try; the search fails at once."""
        error = StatusError(429)
        error.litellm_response_headers = {"retry-after": "850"}
        lines, outcomes = self.searching_run(
            error, names=("binary",),
            final=lambda prompt, n: (Reply(error=StatusError(500), seconds=150) if n == 1
                                     else Reply(text=live_answer(prompt), seconds=200)))
        self.assertEqual([line["status"] for line in lines], ["completed"])
        self.assertEqual(outcomes, {6001: ["failed (StatusError)", "ok"]})
        self.assertLess(lines[0]["seconds"], 400)

    def test_a_search_that_went_off_shows_however_the_question_ended(self):
        """L8: on every id of a conditional, and on a question that ran out of time or could not be sealed."""
        lines, _ = self.searching_run(401, names=("conditional",))
        self.assertEqual([line["search_off"] for line in lines], [401] * 4)
        self.fresh()
        lines, _ = self.searching_run(402, names=("binary",), final=lambda prompt, n: Reply(text="", seconds=5000))
        self.assertEqual([(line["status"], line["search_off"]) for line in lines], [("overrun", 402)])
        self.fresh()
        with mock.patch.object(shadow_seal, "seal_shadow_record", side_effect=ValueError("SYNTHETIC")):
            lines, _ = self.searching_run(403, 403, 403, names=("binary",), turns=3)
        self.assertEqual([(line["status"], line["stop_reason"], line["search_off"]) for line in lines],
                         [("failed", "not_sealed", 403)])

    def test_a_question_that_fails_still_says_its_search_went_off(self):
        class Refused(FakeToolBox):
            search_off = 402

        model = ResearchingModel(final=lambda prompt, n: Reply(error=StatusError(500)))
        _, [outcome], _ = self.run_cards([binary_card(1, NOW + timedelta(hours=3))], model,
                                         factory=lambda meter: lambda: Refused(meter))
        self.assertEqual(outcome.status, "failed")
        for status_line in shadow.status_lines(outcome, run_id=RUN_ID, seals={}, recorded_at="2026-12-14T09:00:00Z"):
            self.assertEqual(status_line["search_off"], 402)

    def test_402_stops_for_the_day_and_429_pauses_ten_minutes(self):
        # 429: the question fails, and no question starts for 10 minutes (e).
        cards = [binary_card(40 + n, NOW + timedelta(hours=3, minutes=n)) for n in range(3)]
        starts = []

        def factory(meter):
            def make():
                starts.append(asyncio.get_running_loop().time())
                return FakeToolBox(meter)

            return make

        model = ResearchingModel(research=[Reply(error=StatusError(429))])
        _, outcomes, _ = self.run_cards(cards, model, at_once=1, factory=factory)
        self.assertEqual([(o.status, o.reason) for o in outcomes],
                         [("failed", "rate_limited"), ("completed", None), ("completed", None)])
        self.assertGreaterEqual(starts[1] - (starts[0] + outcomes[0].seconds), shadow.RATE_PAUSE_S)
        self.assertLess(starts[1] - (starts[0] + outcomes[0].seconds), shadow.RATE_PAUSE_S + 1)
        # A pause that reaches the start limit: the rest are not started (rate_limited).
        model = ResearchingModel(research=[Reply(error=StatusError(429))])
        _, outcomes, _ = self.run_cards(cards, model, at_once=1, stop_after=300.0)
        self.assertEqual([(o.status, o.reason) for o in outcomes],
                         [("failed", "rate_limited"), ("not_started", "rate_limited"), ("not_started", "rate_limited")])
        # 401: the key is refused, and nothing else starts in the run.
        model = ResearchingModel(research=[Reply(error=StatusError(401))])
        _, outcomes, _ = self.run_cards(cards, model, at_once=1)
        self.assertEqual([(o.status, o.reason) for o in outcomes],
                         [("failed", "key_refused"), ("not_started", "key_refused"), ("not_started", "key_refused")])

        # 402 through the jobs: nothing else starts, and later runs that UTC day plan nothing.
        names = ("binary", "numeric", "date")
        self.post(*lines_for(*names))
        self.cards([load_post(name) for name in names])
        model = ResearchingModel(research=[Reply(error=StatusError(402))])
        self.assertEqual(self.loop(model, env=self.env(**{shadow.PARALLEL_ENV: "1"})), 0)
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(
            self.statuses(self.out_lines(shadow.STATUS_FILE)),
            [(6001, "failed", "out_of_credit"), (6003, "not_started", "out_of_credit"),
             (6005, "not_started", "out_of_credit")],
        )
        self.assertEqual(self.record(), 0)
        self.assertEqual(self.log(shadow.RUNS_FILE)[-1]["day_stop"], DAY)
        self.post(sealed_line(6002, 602, at="2026-12-14T10:00:00Z"))
        code, fake, _ = self.cards([load_post("multiple_choice")], now=NOW + timedelta(hours=1, minutes=10))
        self.assertEqual((code, fake.calls), (0, []))
        self.assertEqual(self.shown[-1],
                         "Shadow: OpenRouter answered 402 earlier this UTC day, so nothing is planned until tomorrow.")
        # The next UTC day reads again.
        self.post(sealed_line(6004, 604, at="2026-12-15T08:40:00Z"))
        code, fake, _ = self.cards([load_post("discrete")], now=NOW + timedelta(days=1))
        self.assertEqual(fake.read_ids(), [604])

        # The reason is read from the cause chain: the live functions wrap the last try's error.
        def wrapped(error):
            try:
                try:
                    raise error
                except Exception as inner:
                    raise RuntimeError("SYNTHETIC: the last try failed") from inner
            except RuntimeError as outer:
                return outer

        for error, reason in (
            (agent_loop.OutOfCredit("SYNTHETIC"), "out_of_credit"),
            (agent_loop.RateLimited("SYNTHETIC"), "rate_limited"),
            (agent_loop.KeyRefused("SYNTHETIC"), "key_refused"),
            (agent_loop.InputRefused("SYNTHETIC"), "refused"),
            (spend.QuestionCapReached("SYNTHETIC"), "money"),
            (agent_loop.FinalTurnFailed("SYNTHETIC"), "final_turn"),
            (main.EmptyForecast("SYNTHETIC"), "final_turn"),
            (StatusError(500), "model_error"),
            (ValueError("SYNTHETIC"), "parse_failure"),
            (KeyError("SYNTHETIC"), "error"),
        ):
            with self.subTest(error=type(error).__name__):
                self.assertEqual(shadow.failure_reason(wrapped(error)), reason)

    def test_a_403_fails_its_own_call_and_stops_no_other_question(self):
        """
        OpenRouter answers 403 to a request it refuses: a flagged input (a page the research fetched), a
        provider's refusal, a guardrail. The key is not refused (that is 401), so nothing holds for the run.
        A not_started line is final, so a 403 read as a refused key would lose every question still waiting.
        """
        cards = [binary_card(40 + n, NOW + timedelta(hours=3, minutes=n)) for n in range(3)]
        # On a research call: as after any failed research call, the research stops (model_error) and the
        # forecast is still asked for. The other questions start as usual.
        model = ResearchingModel(research=[Reply(error=StatusError(403))])
        runner, outcomes, _ = self.run_cards(cards, model, at_once=1)
        self.assertEqual([(o.status, o.stop_reason) for o in outcomes],
                         [("completed", "model_error"), ("completed", "done"), ("completed", "done")])
        self.assertIsNone(runner.stop_all)
        # On the first question's forecast too, both tries: that question fails as "refused", and it alone.
        first_prompt = []

        def final(prompt, n):
            if not first_prompt:
                first_prompt.append(prompt)
            if prompt == first_prompt[0]:
                return Reply(error=StatusError(403))
            return Reply(text=live_answer(prompt))

        model = ResearchingModel(research=[Reply(error=StatusError(403))], final=final)
        with self.assertLogs(level="WARNING"):
            runner, outcomes, _ = self.run_cards(cards, model, at_once=1)
        self.assertEqual([(o.status, o.reason) for o in outcomes],
                         [("failed", "refused"), ("completed", None), ("completed", None)])
        self.assertIsNone(runner.stop_all)
        self.assertEqual(model.final_calls, 4)  # two tries of the first forecast, then one each

    def test_a_403_on_every_request_fails_each_question_in_turn(self):
        """
        The price of reading a 403 as one refused request: a 403 that holds for every request (a guardrail or
        a budget on the key, SYNTHETIC) does not stop the run. Each question makes its research call and both
        tries of its forecast, three failed calls, and ends failed (refused). Nothing is left not_started.
        """
        cards = [binary_card(40 + n, NOW + timedelta(hours=3, minutes=n)) for n in range(3)]
        model = ScriptedModel(then=lambda n: Reply(error=StatusError(403)),
                              final=lambda prompt, n: Reply(error=StatusError(403)))
        with self.assertLogs(level="WARNING"):
            runner, outcomes, _ = self.run_cards(cards, model, at_once=1)
        self.assertEqual([(o.status, o.reason) for o in outcomes], [("failed", "refused")] * 3)
        self.assertIsNone(runner.stop_all)
        self.assertEqual((model.research_calls, model.final_calls), (3, 6))

    def test_lost_or_rejected_loop_books_the_rest_of_the_run_budget(self):
        names = ("binary", "numeric", "date")
        self.post(*lines_for(*names))
        self.cards([load_post(name) for name in names])
        # (rule) three cards at US$1.50 each.
        self.assertEqual(self.plan()["run_budget_usd"], "4.50")
        self.assertEqual(self.loop(ResearchingModel()), 0)
        booked = spend.shadow_spent(self.out_lines(shadow.SPEND_FILE), day=None)
        self.assertGreater(booked, ZERO)
        kept = Path("kept-out")
        shutil.copytree(self.out, kept)

        # The loop job failed after writing what it booked: the rest of the budget is booked as lost.
        self.assertEqual(self.record("failure"), 0)
        run = self.log(shadow.RUNS_FILE)[-1]
        lost = Decimal("4.50") - booked
        self.assertEqual((run["outcome"], run["booked_usd"], run["run_lost_usd"]),
                         ("lost", spend.money_text(booked), spend.money_text(lost)))
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), Decimal("4.50"))
        self.assertEqual(len(self.log(shadow.SEALED_FILE)), 3)

        # The loop's files never arrived: the whole budget is lost.
        shutil.rmtree(self.log_dir)
        shutil.rmtree(self.out)
        self.assertEqual(self.record("success"), 0)
        run = self.log(shadow.RUNS_FILE)[-1]
        self.assertEqual((run["outcome"], run["booked_usd"], run["run_lost_usd"]), ("lost", "0", "4.50"))
        self.assertFalse((self.log_dir / shadow.STATUS_FILE).exists())

        # The gate rejects a line: only the spend and runs lines are kept, the whole budget is lost, and it exits 1.
        shutil.rmtree(self.log_dir)
        shutil.copytree(kept, self.out)
        status_lines = self.out_lines(shadow.STATUS_FILE)
        status_lines[0]["probability"] = 0.35
        (self.out / shadow.STATUS_FILE).write_text("".join(json.dumps(line) + "\n" for line in status_lines),
                                                  encoding="utf-8")
        self.assertEqual(self.record("success"), 1)
        self.assertEqual(sorted(path.name for path in self.log_dir.iterdir()), [shadow.RUNS_FILE, shadow.SPEND_FILE])
        [lost_line] = self.log(shadow.SPEND_FILE)
        self.assertEqual((lost_line["event"], lost_line["cap_basis_usd"]), ("run_lost", "4.50"))
        self.assertEqual(self.log(shadow.RUNS_FILE)[-1]["outcome"], "rejected")
        self.assertIn("rejected by the gate", self.shown[-1])
        # The next cards run counts it: (c) 12.00 - 4.50 = 7.50 left today.
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), Decimal("4.50"))

        # A loop that succeeded books nothing as lost.
        shutil.rmtree(self.log_dir)
        shutil.rmtree(self.out)
        shutil.copytree(kept, self.out)
        self.assertEqual(self.record("success"), 0)
        run = self.log(shadow.RUNS_FILE)[-1]
        self.assertEqual((run["outcome"], run["run_lost_usd"]), ("recorded", "0"))
        self.assertEqual(spend.shadow_spent(self.log(shadow.SPEND_FILE), day=DAY), booked)
        # A plan that cannot be read records nothing.
        (self.handoff / shadow.PLAN_FILE).write_text("SYNTHETIC: not JSON", encoding="utf-8")
        self.assertEqual(self.record("success"), 1)


# ==================================================================== the handoff


class Handoff(ShadowCase):
    def test_handoff_round_trip_and_wrong_run_id_fails(self):
        content = {"run_id": RUN_ID, "cards": [card_of("binary"), card_of("conditional")]}
        blob = shadow.seal_handoff(content, HANDOFF_KEY, RUN_ID)
        self.assertEqual(shadow.open_handoff(blob, HANDOFF_KEY, RUN_ID), content)
        # A fresh nonce each time.
        self.assertNotEqual(blob, shadow.seal_handoff(content, HANDOFF_KEY, RUN_ID))
        changed = blob[:-1] + bytes([blob[-1] ^ 1])
        for name, attempt in {
            "another run": lambda: shadow.open_handoff(blob, HANDOFF_KEY, "778"),
            "another key": lambda: shadow.open_handoff(blob, OTHER_HANDOFF_KEY, RUN_ID),
            "a changed byte": lambda: shadow.open_handoff(changed, HANDOFF_KEY, RUN_ID),
            "too short": lambda: shadow.open_handoff(blob[:12], HANDOFF_KEY, RUN_ID),
            "a short key": lambda: shadow.open_handoff(blob, HANDOFF_KEY[:31], RUN_ID),
            "sealing with a short key": lambda: shadow.seal_handoff(content, HANDOFF_KEY[:31], RUN_ID),
        }.items():
            with self.subTest(case=name):
                with self.assertRaises(shadow.ShadowHandoffError):
                    attempt()

        # Through the loop job: a plan for another run starts nothing.
        self.post(*lines_for("binary"))
        self.cards([load_post("binary")])
        model = ScriptedModel()
        self.assertEqual(self.loop(model, env=self.env(GITHUB_RUN_ID="778")), 1)
        self.assertEqual(self.shown[-1], "Shadow loop: the plan is for another run.")
        # Cards sealed for another run do not open, even beside a plan naming this one.
        (self.handoff / shadow.CARDS_FILE).write_bytes(
            shadow.seal_handoff({"run_id": "778", "cards": [card_of("binary")]}, HANDOFF_KEY, "778")
        )
        with self.assertRaises(shadow.ShadowHandoffError):
            self.loop(model)
        self.assertEqual(model.requests, [])
        self.assertFalse((self.out / shadow.STATUS_FILE).exists())
        # The command line stops on it with exit 1.
        with mock.patch.object(shadow, "loop_command", side_effect=shadow.ShadowHandoffError("SYNTHETIC")):
            code = shadow.main(["loop", "--plan", "p", "--cards", "c", "--out", "o"], environ={})
        self.assertEqual(code, 1)
        self.assertEqual(self.shown[-1], "Shadow loop: stopped by a setting or key: SYNTHETIC")

    def test_cards_file_holds_no_plain_text(self):
        names = tuple(POSTS)
        self.post(*lines_for(*names))
        self.cards([load_post(name) for name in names])
        blob = (self.handoff / shadow.CARDS_FILE).read_bytes()
        cards = shadow.open_handoff(blob, HANDOFF_KEY, RUN_ID)["cards"]
        # Five single questions, one conditional and three group sub-questions.
        self.assertEqual(len(cards), 9)
        for text in [text for card in cards for text in card_texts(card)] + ["SYNTHETIC", "question_text"]:
            self.assertNotIn(text.encode("utf-8"), blob)
        plan_text = (self.handoff / shadow.PLAN_FILE).read_text(encoding="utf-8")
        self.assertNotIn("SYNTHETIC", plan_text)
        plan = json.loads(plan_text)
        self.assertEqual(set(plan), {"plan_version", "run_id", "created_at_utc", "due", "skipped", "run_budget_usd"})
        for entry in plan["due"]:
            self.assertEqual(set(entry), {"question_ids", "post_id", "close_time_utc"})
        self.assertEqual(sorted(qid for entry in plan["due"] for qid in entry["question_ids"]),
                         sorted(qid for name in names for qid in IDS[name]))


# ==================================================================== the forecaster


class Forecaster(ShadowCase):
    def test_no_post_client_refuses_every_post_and_comment_method(self):
        names = [
            name for name, member in inspect.getmembers(MetaculusClient)
            if not name.startswith("_") and callable(member) and not inspect.isclass(member)
        ]
        for posting in ("post_binary_question_prediction", "post_multiple_choice_question_prediction",
                        "post_numeric_question_prediction", "post_question_comment", "get_question_by_post_id"):
            self.assertIn(posting, names)
        client = NoPostClient()
        self.assertIsNone(client.token)
        for name in names:
            with self.subTest(method=name):
                with self.assertRaises(ShadowMustNotPost):
                    getattr(client, name)(1, 0.5)
        # The forecaster: this client, publishing off, and the live batch refused.
        bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
        self.assertIsInstance(bot.metaculus_client, NoPostClient)
        self.assertFalse(bot.publish_reports_to_metaculus)
        question = shadow.question_from_card(card_of("binary"))
        for method in ("forecast_questions", "forecast_on_tournament", "forecast_question"):
            with self.subTest(method=method):
                with self.assertRaises(ShadowMustNotPost):
                    run_virtual(getattr(bot, method)([question]), VirtualTimeLoop(START))
        self.assertEqual(self.metaculus.gets + self.metaculus.posts, [])

    def test_shadow_forecaster_runs_each_live_type_through_the_live_functions(self):
        calls = []
        make_prediction = main.GlassEarthBot._make_prediction_with
        aggregate = main.GlassEarthBot._aggregate_predictions

        async def spy_make(bot, *args, **kwargs):
            calls.append(("make", type(args[1]).__name__))
            return await make_prediction(bot, *args, **kwargs)

        async def spy_aggregate(bot, *args, **kwargs):
            calls.append(("aggregate", type(args[1]).__name__))
            return await aggregate(bot, *args, **kwargs)

        cards = [card_of(name) for name in POSTS if name != "group"] + [card_of("group", 6022)]
        with mock.patch.object(main.GlassEarthBot, "_make_prediction_with", spy_make), \
                mock.patch.object(main.GlassEarthBot, "_aggregate_predictions", spy_aggregate):
            for card in cards:
                with self.subTest(card=card["class"], question=card["id_of_question"]):
                    calls.clear()
                    question = shadow.question_from_card(card)
                    model = ResearchingModel()
                    run = self.forecast(question, model)
                    name = type(question).__name__
                    self.assertEqual(calls[0], ("make", name))
                    self.assertEqual(calls[-1], ("aggregate", name))
                    self.assertEqual(sorted(run.answer.payloads), sorted(shadow.card_ids(card)))
                    self.assertEqual(run.state.stop_reason, "done")
                    for request in model.final_requests:
                        self.assertIn(LIVE_PROMPT_MARK, text_of(request["messages"][-1]))
                    payload = run.answer.payloads[shadow.card_ids(card)[-1]]
                    if card["class"] in ("BinaryQuestion", "ConditionalQuestion"):
                        self.assertEqual(payload, {"probability_yes": 0.35})
                    elif card["class"] == "MultipleChoiceQuestion":
                        shares = payload["probability_yes_per_category"]
                        self.assertEqual(sorted(shares), ["0", "1", "2"])
                        self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
                    else:
                        cdf = payload["continuous_cdf"]
                        self.assertEqual(len(cdf), card["cdf_size"])
                        self.assertEqual(cdf, sorted(cdf))

    def test_constructor_turns_off_every_live_extra_whatever_the_environment(self):
        self.set_env(**{
            comments.READ_BACK_ENV: "true",
            main.SECOND_LAB_ENV: "true",
            main.CONNECTION_RETRY_ENV: "true",
            routing.DEGRADE_ENV: "true",
            routing.FALLBACK_FORECASTER_ENV: routing.DEFAULT_FALLBACK_FORECASTER,
            sealed_ledger.KEY_ENV: FAKE_LEDGER_KEY_TEXT,
            routing.ENSEMBLE_SIZE_ENV: "3",
            routing.HIGH_VALUE_MODEL_ENV: "true",
            spend.QUESTION_RESERVATION_ENV: "9.99",
            run_budget.PARALLEL_ENV: "2",
            run_budget.MAX_FAILED_RUNS_ENV: "2",
        })
        # The live bot reads them: each turns its extra on.
        live = main.GlassEarthBot(run_mode="offline-test", spend_meter=self.make_meter(),
                                  publish_reports_to_metaculus=False)
        self.assertTrue(live.read_back and live.second_lab and live.connection_retry and live.degrade_before_skip)
        self.assertEqual((live.ensemble_size, live.high_value_model, live.parallel_questions, live.max_failed_runs),
                         (3, True, 2, 2))
        self.assertIsNotNone(live.fallback_forecaster)
        # The shadow forecaster ignores every one.
        meter = shadow_meter(at_once=8)
        alerts = shadow_alerts()
        bot = ShadowForecaster(meter=meter, alerts=alerts, clock=lambda: NOW, parallel=8)
        self.assertFalse(bot.read_back)
        self.assertFalse(bot.second_lab)
        self.assertIsNone(bot._second_researcher)
        self.assertFalse(bot.connection_retry)
        self.assertFalse(bot.degrade_before_skip)
        self.assertIsNone(bot.fallback_forecaster)
        self.assertIsNone(bot.run_budget)
        self.assertIsNone(bot._ledger_key)
        self.assertEqual(bot.ensemble_size, 1)
        self.assertFalse(bot.high_value_model)
        # (rule) the question cap.
        self.assertEqual(bot.question_reservation_usd, Decimal("1.50"))
        self.assertEqual(bot.parallel_questions, 8)
        self.assertIsNone(bot.max_failed_runs)
        self.assertIs(bot.meter, meter)
        self.assertIs(bot.alerts, alerts)
        self.assertFalse(bot.publish_reports_to_metaculus)
        self.assertIsInstance(bot.metaculus_client, NoPostClient)
        self.assertEqual(bot.force_reforecast_in_conditional, frozenset({"parent", "child"}))
        # It books only on the shadow's own meter.
        with self.assertRaises(TypeError):
            ShadowForecaster(meter=self.make_meter(), alerts=alerts, clock=lambda: NOW, parallel=1)

    def test_constructor_turns_p2_off_whatever_the_environment(self):
        # P2's three settings (p2_numeric.py), at values the live bot takes (SYNTHETIC allowance).
        for value, mode in (("true", "on"), ("shadow", "shadow")):
            with self.subTest(p2=value):
                self.set_env(**{p2_numeric.P2_ENV: value, p2_numeric.P2_FLOOR_ENV: "1",
                                p2_numeric.P2_SHADOW_ALLOWANCE_ENV: "3.00"})
                live = main.GlassEarthBot(run_mode="offline-test", spend_meter=self.make_meter(),
                                          publish_reports_to_metaculus=False)
                self.assertEqual((live.p2_numeric, live._p2_even_floor), (mode, 0.01))
                self.assertTrue(live._p2_llms)
                # The shadow forecaster ignores them: P2 off, so no P2 models, no book and no allowance.
                bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
                self.assertEqual((bot.p2_numeric, bot._p2_even_floor), ("off", numeric.EVEN_FLOOR_DEFAULT))
                self.assertEqual(bot._p2_llms, {})
                self.assertIsNone(bot.p2_book)
                self.assertIsNone(bot.p2_shadow_allowance)
        # A value P2 cannot take stops the live bot. The shadow forecaster never reads it.
        self.set_env(**{p2_numeric.P2_ENV: "SYNTHETIC-junk", p2_numeric.P2_FLOOR_ENV: "SYNTHETIC-junk",
                        p2_numeric.P2_SHADOW_ALLOWANCE_ENV: "SYNTHETIC-junk"})
        with self.assertRaises(p2_numeric.P2SettingError):
            main.GlassEarthBot(run_mode="offline-test", spend_meter=self.make_meter(),
                               publish_reports_to_metaculus=False)
        bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
        self.assertEqual((bot.p2_numeric, bot._p2_llms, bot.p2_book), ("off", {}, None))

    def test_a_numeric_question_asks_p2_nothing_whatever_the_environment(self):
        self.set_env(**{p2_numeric.P2_ENV: "true", p2_numeric.P2_FLOOR_ENV: "1",
                        p2_numeric.P2_SHADOW_ALLOWANCE_ENV: "3.00"})
        question = shadow.question_from_card(card_of("numeric"))
        run = self.forecast(question, ResearchingModel())
        self.assertEqual(run.state.stop_reason, "done")
        self.assertEqual(sorted(run.answer.payloads), IDS["numeric"])
        # No P2 member was asked: no call to the live forecaster's models, and nothing booked for P2 on the
        # shadow's meter.
        self.assertEqual(self.models.forecast_calls, [])
        booked = [line for path in sorted(Path("out").glob("forecast-*.jsonl")) for line in self.read_jsonl(path)]
        self.assertTrue(booked)
        self.assertEqual([line for line in booked if line.get("purpose") == "p2_forecaster"], [])

    def test_final_tries_start_from_the_research_snapshot(self):
        question = shadow.question_from_card(card_of("binary"))
        # The first final answer is empty, so the live functions try again.
        model = ResearchingModel(final=lambda prompt, n: Reply(text="" if n == 1 else live_answer(prompt)))
        run = self.forecast(question, model)
        self.assertEqual(run.answer.final_calls, 2)
        first, second = model.final_requests
        self.assertEqual(first["messages"], second["messages"])
        self.assertIn(LIVE_PROMPT_MARK, text_of(first["messages"][-1]))
        # The research conversation is left as it was: no live prompt and no answer in it.
        self.assertFalse(any(LIVE_PROMPT_MARK in text_of(message) for message in run.conversation.messages))
        research = model.research_requests[-1]["messages"]
        self.assertEqual(first["messages"][: len(research) - 1], research[:-1])
        self.assertEqual(run.answer.payloads, {6001: {"probability_yes": 0.35}})

    # Parity's four settings (parity.py) and the AskNews source's two and its key (asknews_source.py), at
    # values the live bot takes. The key and the amounts are SYNTHETIC.
    PARITY_AND_ASKNEWS_ON = {
        "GLASS_EARTH_PARITY": "true",
        "GLASS_EARTH_PARITY_MODEL": "anthropic/claude-opus-5.5",
        "GLASS_EARTH_PARITY_MAX_USD": "0.50",
        "GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD": "1.00",
        "GLASS_EARTH_ASKNEWS": "true",
        "GLASS_EARTH_ASKNEWS_USD_PER_CALL": "0.01",
        "ASKNEWS_API_KEY": "SYNTHETIC-asknews-key-not-real",
    }

    def test_constructor_turns_parity_and_asknews_off_whatever_the_environment(self):
        self.set_env(**self.PARITY_AND_ASKNEWS_ON)
        live = main.GlassEarthBot(run_mode="offline-test", spend_meter=self.make_meter(),
                                  publish_reports_to_metaculus=False)
        self.assertTrue(live.parity.on)
        self.assertIsNotNone(live._parity_llm)
        self.assertIsNotNone(live._asknews)
        # The shadow forecaster ignores them: parity off, so no draw model, and no AskNews source.
        bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
        self.assertEqual(bot.parity, ParitySettings())
        self.assertFalse(bot.parity.on)
        self.assertIsNone(bot._parity_llm)
        self.assertIsNone(bot._asknews)
        # A value one of them cannot take stops the live bot. The shadow forecaster never reads it.
        for name, error in (
            ("GLASS_EARTH_PARITY", ParitySettingError),
            ("GLASS_EARTH_PARITY_MODEL", ParitySettingError),
            ("GLASS_EARTH_PARITY_MAX_USD", ParitySettingError),
            ("GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD", ParitySettingError),
            ("GLASS_EARTH_ASKNEWS", AskNewsSettingError),
            ("GLASS_EARTH_ASKNEWS_USD_PER_CALL", AskNewsSettingError),
        ):
            with self.subTest(setting=name):
                self.set_env(**{name: "SYNTHETIC-junk"})
                with self.assertRaises(error):
                    main.GlassEarthBot(run_mode="offline-test", spend_meter=self.make_meter(),
                                       publish_reports_to_metaculus=False)
                bot = ShadowForecaster(meter=shadow_meter(), alerts=shadow_alerts(), clock=lambda: NOW, parallel=1)
                self.assertEqual((bot.parity, bot._parity_llm, bot._asknews), (ParitySettings(), None, None))
                self.set_env(**{name: self.PARITY_AND_ASKNEWS_ON[name]})

    def test_a_question_asks_parity_and_asknews_nothing_whatever_the_environment(self):
        self.set_env(**self.PARITY_AND_ASKNEWS_ON)
        # Parity takes these two types on the live path (parity.takes_parity).
        for name in ("binary", "multiple_choice"):
            with self.subTest(card=name):
                question = shadow.question_from_card(card_of(name))
                run = self.forecast(question, ResearchingModel())
                self.assertEqual(run.state.stop_reason, "done")
                self.assertEqual(sorted(run.answer.payloads), IDS[name])
        # No draw, no unposted single forecast and no AskNews search: no call to the live forecaster's
        # models, and nothing booked for parity or AskNews on the shadow's meter.
        self.assertEqual(self.models.forecast_calls, [])
        booked = [line for path in sorted(Path("out").glob("forecast-*.jsonl")) for line in self.read_jsonl(path)]
        self.assertTrue(booked)
        purposes = {line.get("purpose") for line in booked}
        self.assertEqual(purposes & {FORECASTER_PURPOSE, OLD_FORECAST_PURPOSE, ASKNEWS_PURPOSE}, set())


# ==================================================================== the runner


class Runner(ShadowCase):
    def test_runner_eight_at_once_soonest_close_first_and_rechecks_each_slot(self):
        order = [5, 0, 11, 3, 8, 1, 10, 2, 7, 4, 9, 6]
        cards = [binary_card(n, NOW + timedelta(hours=3, minutes=10 * n)) for n in order]
        model = ResearchingModel(seconds=60.0)
        state = {"running": 0, "most": 0}
        written = []
        checks = []

        def factory(meter):
            def make():
                state["running"] += 1
                state["most"] = max(state["most"], state["running"])
                return FakeToolBox(meter)

            return make

        def write(outcome):
            written.append(outcome)
            if outcome.status != "not_started":
                state["running"] -= 1

        def credit_ok():
            checks.append(len(written))
            return "credit_floor" if len(checks) > 10 else None

        runner, outcomes, meter = self.run_cards(cards, model, factory=factory, write=write, credit_ok=credit_ok)
        # (rule) 8 at once, soonest close first.
        self.assertEqual(state["most"], 8)
        self.assertEqual(runner.started_order, [[7000 + n] for n in range(10)])
        # The credit is read again at each free slot.
        self.assertEqual(checks[:8], [0] * 8)
        self.assertTrue(all(done >= 1 for done in checks[8:]))
        self.assertEqual(len(checks), 12)
        self.assertEqual([(o.question_ids, o.status, o.reason) for o in outcomes if o.status == "not_started"],
                         [([7010], "not_started", "credit_floor"), ([7011], "not_started", "credit_floor")])
        self.assertEqual(sum(o.status == "completed" for o in outcomes), 10)
        self.assertEqual(len(written), 12)
        self.assertEqual(meter.held_worst_case(), ZERO)

        # A slot that frees too near a card's close: the card is not started (closing_soon).
        cards = [binary_card(20, NOW + timedelta(minutes=30)), binary_card(21, NOW + timedelta(minutes=34))]
        _, outcomes, _ = self.run_cards(cards, ResearchingModel(seconds=300.0), at_once=1)
        self.assertEqual([(o.question_ids, o.status, o.reason) for o in outcomes],
                         [([7020], "completed", None), ([7021], "not_started", "closing_soon")])
        # (c) 300 + 2 + 300 + 1 = 603 s: a research turn, two tool calls of 2 s at once,
        # a second research turn and the final turn of 1 s, all on the fakes.
        self.assertEqual(outcomes[0].seconds, 603.0)
        with self.assertRaises(ValueError):
            self.run_cards(cards, ResearchingModel(), at_once=9)

    def test_runner_deadline_is_twenty_minutes_or_close_minus_two(self):
        def slow_final(prompt, n):
            return Reply(text=live_answer(prompt), seconds=5000.0)

        # A question closing in 3 hours: 20 minutes (rule).
        model = ResearchingModel(final=slow_final)
        _, [outcome], meter = self.run_cards([binary_card(30, NOW + timedelta(hours=3))], model, at_once=1)
        self.assertEqual((outcome.status, outcome.reason), ("overrun", "time"))
        self.assertAlmostEqual(outcome.seconds, 1200.0, delta=0.5)
        self.assertEqual(outcome.run.state.stop_reason, "done")
        self.assertEqual(meter.held_worst_case(), ZERO)
        self.assertGreater(outcome.cost_usd, ZERO)

        # A question closing in 10 minutes: its close less 2 minutes (e), so 480 s (c).
        card = binary_card(31, NOW + timedelta(minutes=10))
        meter = shadow_meter("12.00", clock=virtual_now, log_path="out/late.jsonl")
        bot = ShadowForecaster(meter=meter, alerts=shadow_alerts(), clock=virtual_now, parallel=1)
        model = ResearchingModel(final=slow_final)

        async def one(the_card, the_meter):
            loop = asyncio.get_running_loop()
            return await shadow.shadow_one(
                the_card, forecaster=bot, toolbox_factory=lambda: FakeToolBox(the_meter), meter=the_meter,
                limits=LoopLimits(), clock=loop.time, now_utc=virtual_now,
                complete=functools.partial(metered_completion, acompletion=model),
            )

        outcome = run_virtual(one(card, meter), VirtualTimeLoop(START))
        self.assertEqual((outcome.status, outcome.reason), ("late", "close"))
        self.assertAlmostEqual(outcome.seconds, 480.0, delta=0.5)
        self.assertEqual(outcome.question_ids, [7031])
        # A run budget under one question's cap starts nothing (no_budget).
        poor = shadow_meter("1.00", clock=virtual_now, log_path="out/poor.jsonl")
        outcome = run_virtual(one(binary_card(32, NOW + timedelta(hours=3)), poor), VirtualTimeLoop(START))
        self.assertEqual((outcome.status, outcome.reason, outcome.started_at_utc is not None), ("not_started", "no_budget", True))
        # The late question made the one final call; the refused one made none.
        self.assertEqual(model.final_calls, 1)


# ==================================================================== records


class Records(ShadowCase):
    def test_record_fields_and_size_limit(self):
        self.full_run(("binary", "multiple_choice", "conditional"))
        boxes = {line["seal_sha256"]: line["box"] for line in self.out_lines(shadow.BOXES_FILE)}
        records = {}
        for line in self.out_lines(shadow.SEALED_FILE):
            self.assertEqual(tuple(line), SEALED_LINE_FIELDS)
            self.assertEqual((line["ledger_version"], line["sealed"]), ("shadow-1", True))
            record = shadow_seal.open_shadow_box(line["seal_sha256"], boxes[line["seal_sha256"]], SEAL_KEY)
            records[record["question_id"]] = record
        self.assertEqual(sorted(records), [6001, 6002, 6011, 6012, 6013, 6014])
        cards = {card["id_of_question"]: card for card in self.handed_cards()}
        for question_id, record in records.items():
            with self.subTest(question=question_id):
                self.assertEqual(set(record), RECORD_FIELDS)
                self.assertEqual((record["run_mode"], record["loop_status"], record["stop_reason"]),
                                 ("shadow", "completed", "done"))
                self.assertEqual((record["model"], record["effort"], record["python_on"]),
                                 (agent_loop.LOOP_MODEL, "medium", False))
                self.assertEqual(shadow.post_id_from_url(record["url"]), record["post_id"])
                self.assertEqual(record["close_time_utc"], "2026-12-14T11:00:00Z")
                self.assertLessEqual(len(json.dumps(record).encode("utf-8")), shadow.RECORD_BYTES)
                text = json.dumps(record)
                for card in cards.values():
                    for own_words in card_texts(card):
                        self.assertNotIn(own_words, text)
        self.assertEqual(records[6001]["final_forecast"], {"probability_yes": 0.35})
        self.assertIsNone(records[6001]["option_count"])
        choice = records[6002]
        self.assertEqual(sorted(choice["final_forecast"]["probability_yes_per_category"]), ["0", "1", "2"])
        self.assertEqual(choice["option_count"], 3)
        self.assertIn("[option 0]", choice["reasoning"])
        # A conditional: the notes and the tool log in the parent's record only.
        self.assertTrue(records[6011]["tool_log"])
        self.assertTrue(records[6011]["research_notes"])
        for question_id in (6012, 6013, 6014):
            self.assertIsNone(records[question_id]["tool_log"])
            self.assertIsNone(records[question_id]["research_notes"])
        for entry in records[6011]["tool_log"]:
            self.assertEqual(set(entry), {"name", "ok", "kind", "characters", "seconds", "cost_usd", "arguments"})
            self.assertLessEqual(len(entry["arguments"]), shadow.ARGUMENT_CHARS)
        # The loop calls: in the first id's record only. ResearchingModel makes two research calls a question,
        # then each part's final turn answers at once: 3 for a binary or multiple choice question, 6 for a
        # conditional's 4 parts (c).
        for question_id in (6012, 6013, 6014):
            self.assertIsNone(records[question_id]["loop_calls"])
        purposes = {question_id: [call["purpose"] for call in records[question_id]["loop_calls"]]
                    for question_id in (6001, 6002, 6011)}
        self.assertEqual(purposes, {6001: ["shadow_research"] * 2 + ["shadow_final"],
                                    6002: ["shadow_research"] * 2 + ["shadow_final"],
                                    6011: ["shadow_research"] * 2 + ["shadow_final"] * 4})
        for question_id in (6001, 6002, 6011):
            for call in records[question_id]["loop_calls"]:
                self.assertEqual(set(call), LOOP_CALL_FIELDS)
                self.assertEqual((call["reading"], type(call["bound"])), ("none", int))
        self.assertEqual({record["rolled_back"] for record in records.values()}, {0})

        # The size limit (e): long text is cut to its limit, and a record over 200 kB loses its notes first.
        question = shadow.question_from_card(card_of("binary"))
        run = self.forecast(question, ResearchingModel())
        run.answer.reasoning = "SYNTHETIC reasoning goes on. " * 4000
        run.state.notes = ["SYNTHETIC notes go on. " * 4000]
        outcome = shadow.Outcome(card=card_of("binary"), question_ids=[6001], status="completed", run=run,
                                 started_at_utc="2026-12-14T09:00:00Z", finished_at_utc="2026-12-14T09:05:00Z")
        [record] = shadow.build_records(outcome, outcome.card, run_url=None, code_commit=None)
        self.assertEqual(len(record["reasoning"]), shadow.REASONING_CHARS)
        self.assertEqual(len(record["research_notes"]), shadow.NOTES_CHARS)
        call = {"purpose": "shadow_research", "bound": 123_456, "reading": "none", "prompt_tokens": 123_456,
                "cached": 123_456, "cache_write": 12_345, "completion": 5_900, "max_tokens": 6_000}
        big = {"reasoning": "R" * 150_000, "research_notes": "N" * 150_000,
               "tool_log": [{"name": "search_web", "arguments": "A" * 200}] * 120,
               "loop_calls": [call] * shadow.LOOP_CALL_ENTRIES}
        fitted = shadow._fit(copy.deepcopy(big))
        self.assertLessEqual(shadow._record_size(fitted), shadow.RECORD_BYTES)
        self.assertEqual(fitted["reasoning"], big["reasoning"])
        self.assertLess(len(fitted["research_notes"]), 150_000)
        self.assertEqual(len(fitted["tool_log"]), 120)
        self.assertEqual(len(fitted["loop_calls"]), 60)
        # (c) 60 loop calls with six-digit counts take 9,436 bytes as a record's JSON (156 each).
        self.assertEqual(shadow._record_size({"loop_calls": [call] * 60}), 9436)
        # The loop calls go last: halved once the notes, the reasoning and the tool log are cut.
        huge = {"tool_log": [{"name": "search_web", "arguments": "A" * 4000}] * 120,
                "loop_calls": [{**call, "purpose": "P" * 4000}] * 60}
        fitted = shadow._fit(copy.deepcopy(huge))
        self.assertLessEqual(shadow._record_size(fitted), shadow.RECORD_BYTES)
        self.assertEqual((fitted["tool_log"], len(fitted["loop_calls"])), ([], 30))
        # At most LOOP_CALL_ENTRIES calls go into a record: the first 60.
        calls = [{**call, "bound": n} for n in range(75)]
        run.state.calls = calls
        [record] = shadow.build_records(outcome, outcome.card, run_url=None, code_commit=None)
        self.assertEqual(record["loop_calls"], calls[:60])
        # Nothing to record for a question that did not complete.
        self.assertEqual(shadow.build_records(shadow.Outcome(card=card_of("binary"), question_ids=[6001]),
                                              card_of("binary"), run_url=None, code_commit=None), [])

    def test_without_copied_text_drops_copied_sentences_and_option_labels(self):
        card = card_of("multiple_choice")
        words = shadow._words(card["resolution_criteria"])
        self.assertGreaterEqual(len(words), 9)
        copied = " ".join(words[:8]).upper() + " is what it says."
        near = " ".join(words[:7]) + " zzsynthetic then it differs."
        fake_key = "sk-" + "SYNTHETIC" + "x" * 16
        text = (
            f"{copied} {near} The title was {card['question_text']} as asked.\n"
            f"SYNTHETIC Brightwater leads, then SYNTHETIC Amberflow. A key {fake_key} was seen."
        )
        cleaned, changes = shadow.without_copied_text(text, card)
        self.assertNotIn(words[0] + " " + words[1] + " " + words[2], cleaned.lower().replace(near.lower(), ""))
        self.assertIn(near, cleaned)
        self.assertNotIn(card["question_text"], cleaned)
        self.assertIn("[option 1] leads, then [option 0].", cleaned)
        self.assertNotIn("Brightwater", cleaned)
        self.assertNotIn(fake_key, cleaned)
        self.assertIn(comments.REMOVED, cleaned)
        # Two sentences dropped, two labels replaced and one key removed.
        self.assertEqual(changes, 5)
        self.assertEqual(shadow.without_copied_text("", card), ("", 0))
        # A conditional: every part's title counts.
        conditional = card_of("conditional")
        child_title = conditional["child"]["question_text"]
        cleaned, changes = shadow.without_copied_text(f"About {child_title} Other words stay.", conditional)
        self.assertEqual((cleaned, changes), ("Other words stay.", 1))

    def test_status_line_is_content_free(self):
        self.full_run(("binary", "conditional"))
        lines = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual([line["question_id"] for line in lines], [6001, 6011, 6012, 6013, 6014])
        cards = self.handed_cards()
        seals = {line["question_id"]: line["seal_sha256"] for line in self.out_lines(shadow.SEALED_FILE)}
        for line in lines:
            self.assertEqual(tuple(line), shadow.STATUS_FIELDS)
            self.assertEqual(shadow._keys_at_any_depth(line) & shadow.FORECAST_KEYS, set())
            self.assertEqual(line["seal_sha256"], seals[line["question_id"]])
            self.assertEqual((line["status"], line["run_id"]), ("completed", RUN_ID))
            text = json.dumps(line)
            for card in cards:
                for own_words in card_texts(card):
                    self.assertNotIn(own_words, text)
        # A conditional's turns, calls and cost are on its first id's line only.
        parts = lines[1:]
        self.assertGreater(Decimal(parts[0]["cost_usd"]), ZERO)
        self.assertEqual([(p["cost_usd"], p["turns"], p["tool_calls"], p["seconds"]) for p in parts[1:]],
                         [("0", 0, 0, 0.0)] * 3)
        # A question that did not start: no seal.
        outcome = shadow.Outcome(card=card_of("binary"), question_ids=[6001], status="not_started",
                                 reason="credit_floor")
        [line] = shadow.status_lines(outcome, run_id=RUN_ID, seals={}, recorded_at="2026-12-14T09:00:00Z")
        self.assertEqual((line["status"], line["stop_reason"], line["seal_sha256"], line["cost_usd"]),
                         ("not_started", "credit_floor", None, "0"))

    def opened_records(self):
        boxes = {line["seal_sha256"]: line["box"] for line in self.out_lines(shadow.BOXES_FILE)}
        return {line["question_id"]: shadow_seal.open_shadow_box(line["seal_sha256"], boxes[line["seal_sha256"]],
                                                                 SEAL_KEY)
                for line in self.out_lines(shadow.SEALED_FILE)}

    def test_a_lone_surrogate_never_stops_a_record_being_sealed(self):
        """
        L9: half of a UTF-16 pair has no UTF-8 form, and JSON may carry one as an escape. With one in each place
        the model's words reach a record from (SYNTHETIC), the question still ends completed, with a seal for
        every id, and the box opens: the half is U+FFFD there, and two halves that are a pair are the character.
        Every model here, the parser too, refuses a request that holds half of a pair.
        """
        others = self.models.acompletion

        async def strict(messages, **kwargs):
            refuse_halves({"messages": messages})
            return await others(messages, **kwargs)

        patcher = mock.patch.object(general_llm, "acompletion", strict)
        patcher.start()
        self.addCleanup(patcher.stop)
        half = "cut \ud83d here, \udc00 there, a pair \ud83d\ude00."
        mended = "cut \ufffd here, \ufffd there, a pair \U0001F600."
        thinking = [{"type": "reasoning.text", "text": half, "signature": half, "format": "anthropic-claude-v1",
                     "index": 0}]
        places = {
            "notes": ([Reply(text=half)], None, ("research_notes",)),
            "notes beside a call": ([Reply(text=half, calls=[search()]), Reply(text="SYNTHETIC.")], None,
                                    ("research_notes",)),
            "arguments as JSON escapes": ([Reply(calls=[search(half)]), Reply(text="SYNTHETIC.")], None, ("tool_log",)),
            "arguments as they are": ([Reply(calls=[("search_web", json.dumps({"query": half}, ensure_ascii=False))]),
                                       Reply(text="SYNTHETIC.")], None, ("tool_log",)),
            "arguments that are not JSON": ([Reply(calls=[("search_web", half)]), Reply(text="SYNTHETIC.")], None,
                                            ("tool_log",)),
            "an address": ([Reply(calls=[fetch(f"https://www.example.org/{half}")]), Reply(text="SYNTHETIC.")], None,
                           ()),
            "a tool's name": ([Reply(calls=[(half, {"query": "x"})]), Reply(text="SYNTHETIC.")], None, ()),
            "reasoning": ([Reply(calls=[search()], reasoning_details=thinking), Reply(text="SYNTHETIC.")], None, ()),
            "the final answer": ([Reply(text="SYNTHETIC.")],
                                 lambda prompt, n: Reply(text=f"{half}\n{live_answer(prompt)}"), ("reasoning",)),
        }
        for name in ("binary", "multiple_choice", "numeric", "conditional"):
            for place, (research, final, fields) in places.items():
                with self.subTest(question=name, place=place):
                    self.fresh()
                    self.full_run((name,), StrictModel(list(research), final=final), toolbox=RealSearchBox)
                    lines = self.out_lines(shadow.STATUS_FILE)
                    self.assertEqual([line["status"] for line in lines], ["completed"] * len(IDS[name]))
                    records = self.opened_records()
                    self.assertEqual(sorted(records), sorted(IDS[name]))
                    first = records[lines[0]["question_id"]]
                    for field in fields:
                        text = json.dumps(first[field], ensure_ascii=False)
                        self.assertIn(mended, text)
                    self.assertEqual(shadow.record_gate(self.out, self.plan()), [])

    def test_a_lone_surrogate_in_the_question_s_own_text(self):
        """L9: the same in a post's title, text and options: every model request is clean, and the question ends sealed."""
        others = self.models.acompletion

        async def strict(messages, **kwargs):
            refuse_halves({"messages": messages})
            return await others(messages, **kwargs)

        def halved(value, key=None):
            if isinstance(value, dict):
                return {name: halved(item, name) for name, item in value.items()}
            if isinstance(value, list):
                return [halved(item, key) for item in value]
            if key in ("title", "description", "resolution_criteria", "fine_print", "options") and value:
                return value + " \ud83d"
            return value

        for name in ("binary", "multiple_choice", "numeric", "conditional"):
            with self.subTest(name), mock.patch.object(general_llm, "acompletion", strict):
                self.fresh()
                self.post(*lines_for(name))
                self.assertEqual(self.cards([halved(load_post(name))])[0], 0)
                model = StrictModel([Reply(text="SYNTHETIC notes.")])
                self.assertEqual(self.loop(model), 0)
                self.assertIn("\ufffd", json.dumps(model.requests[0]["messages"], ensure_ascii=False))
                self.assertEqual({line["status"] for line in self.out_lines(shadow.STATUS_FILE)}, {"completed"})
                self.assertEqual(sorted(self.opened_records()), sorted(IDS[name]))

    def test_the_scrub_reads_the_mended_text(self):
        """An option's label written as two halves of a pair is the label, so the record holds its index instead."""
        card = card_of("multiple_choice")
        card["options"] = ["\U0001F642 Yes", "No way", "Other"]
        run = self.forecast(shadow.question_from_card(card), ResearchingModel())
        split = "I pick \ud83d\ude42 Yes."
        run.state.notes, run.answer.reasoning = [split], split
        run.state.tool_log = [{"name": "search_web", "arguments": split}]
        outcome = shadow.Outcome(card=card, question_ids=[6002], status="completed", run=run)
        [record] = shadow.build_records(outcome, card, run_url="SYNTHETIC \ud83d", code_commit="SYNTHETIC \ud83d")
        for text in (record["research_notes"], record["reasoning"], record["tool_log"][0]["arguments"]):
            self.assertEqual(text, "I pick [option 0].")
        self.assertEqual((record["run_url"], record["code_commit"]), ("SYNTHETIC \ufffd",) * 2)

    def test_only_a_lone_surrogate_changes_a_sealed_record(self):
        """Every other record seals to the bytes it did before: the hash of what was given, and its own salt."""
        plain = {"question_id": 6001, "reasoning": " SYNTHETIC \u00e9 e\u0301 \U0001F600 \ufffd \x00 \ufeff ",
                 "seconds": 1.23456789012,
                 "tool_log": [{"name": "search_web", "ok": True}], "final_forecast": None, "n": [1, None, False]}
        sealed = shadow_seal.seal_shadow_record(plain, SEAL_KEY.public_key(), now=NOW)
        self.assertEqual((len(plain), "salt" in plain), (6, False))
        given = {**plain, "ledger_version": "shadow-1", "recorded_at_utc": sealed.record["recorded_at_utc"],
                 "salt": sealed.record["salt"]}
        self.assertEqual(sealed.line["seal_sha256"], sealed_ledger.sha256_hex(sealed_ledger.canonical_json(given)))
        # In a key, in a list in a list, and alone: wherever it is, the record still seals and opens.
        broken = {"question_id": 6001, "a\ud800": {"b": [["\udfff"], ("\ud800", 1)]}, "c": "\ude00\ud83d",
                  "\ud83d\ude00": " \ud800 "}
        sealed = shadow_seal.seal_shadow_record(broken, SEAL_KEY.public_key(), now=NOW)
        record = shadow_seal.open_shadow_box(sealed.line["seal_sha256"], sealed.box_line["box"], SEAL_KEY)
        self.assertEqual((record["a\ufffd"], record["c"]), ({"b": [["\ufffd"], ["\ufffd", 1]]}, "\ufffd\ufffd"))
        self.assertEqual(record["\U0001F600"], " \ufffd ")
        self.assertEqual(broken["c"], "\ude00\ud83d")

    def test_a_long_record_full_of_surrogates_is_cut_to_size(self):
        run = self.forecast(shadow.question_from_card(card_of("binary")), ResearchingModel())
        run.state.notes = ["\ud800" * 200_000]
        run.answer.reasoning = "\U0001F600\ud83d" * 100_000
        outcome = shadow.Outcome(card=card_of("binary"), question_ids=[6001], status="completed", run=run,
                                 started_at_utc="2026-12-14T09:00:00Z", finished_at_utc="2026-12-14T09:05:00Z")
        [record] = shadow.build_records(outcome, outcome.card, run_url=None, code_commit=None)
        self.assertLessEqual(len(sealed_ledger.canonical_json(record)), shadow.RECORD_BYTES)
        self.assertEqual(set(record["research_notes"]), {"\ufffd"})

    def test_a_forecast_that_is_not_sealed_is_not_a_completed_question(self):
        """
        A status line of any kind is final, so "completed" must mean a sealed forecast exists. Here the seal of
        a conditional's third record fails (SYNTHETIC). None of its four ids is sealed then: each line says
        failed (not_sealed) with no seal, no box and no sealed line of the conditional is written, and the
        job's own count says failed. The binary's record is untouched, and the record gate still passes.
        """
        real = shadow_seal.seal_shadow_record

        def seal(record, public_key, *, now):
            if record["question_id"] == 6013:
                raise ValueError("SYNTHETIC: this record cannot be sealed")
            return real(record, public_key, now=now)

        with mock.patch.object(shadow_seal, "seal_shadow_record", seal), self.assertLogs("shadow", level="ERROR"):
            self.full_run(("binary", "conditional"))
        lines = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual(self.statuses(lines),
                         [(6001, "completed", "done")] + [(qid, "failed", "not_sealed") for qid in (6011, 6012, 6013, 6014)])
        self.assertEqual([line["seal_sha256"] is None for line in lines], [False, True, True, True, True])
        sealed = self.out_lines(shadow.SEALED_FILE)
        self.assertEqual([line["question_id"] for line in sealed], [6001])
        self.assertEqual([line["seal_sha256"] for line in self.out_lines(shadow.BOXES_FILE)],
                         [sealed[0]["seal_sha256"]])
        self.assertEqual(lines[0]["seal_sha256"], sealed[0]["seal_sha256"])
        self.assertTrue(self.shown[-1].startswith("Shadow loop: 1 completed, 1 failed; booked US$"), self.shown)
        self.assertEqual(shadow.record_gate(self.out, self.plan()), [])

    def test_a_write_error_part_way_fails_the_whole_question(self):
        """
        Every record is sealed before a line is written, but a write can still fail part way. Here the box of
        a conditional's third record cannot be written (SYNTHETIC). The question is one unit: each of its four
        lines says failed (not_sealed), though two of its ids are already in the sealed file. Those two lines
        keep their seal, so every sealed line stays named by a status line, and the record gate still passes.
        """
        real_seal, real_append = shadow_seal.seal_shadow_record, shadow.append_json_line
        ids = {}

        def seal(record, public_key, *, now):
            made = real_seal(record, public_key, now=now)
            ids[made.line["seal_sha256"]] = record["question_id"]
            return made

        def append(path, line):
            if Path(path).name == shadow.BOXES_FILE and ids.get(line["seal_sha256"]) == 6013:
                raise OSError("SYNTHETIC: this box cannot be written")
            return real_append(path, line)

        with mock.patch.object(shadow_seal, "seal_shadow_record", seal), \
                mock.patch.object(shadow, "append_json_line", append), self.assertLogs("shadow", level="ERROR"):
            self.full_run(("binary", "conditional"))
        lines = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual(self.statuses(lines),
                         [(6001, "completed", "done")] + [(qid, "failed", "not_sealed") for qid in (6011, 6012, 6013, 6014)])
        sealed = self.out_lines(shadow.SEALED_FILE)
        self.assertEqual([line["question_id"] for line in sealed], [6001, 6011, 6012])
        self.assertEqual([line["seal_sha256"] for line in lines], [line["seal_sha256"] for line in sealed] + [None, None])
        self.assertEqual([line["seal_sha256"] for line in self.out_lines(shadow.BOXES_FILE)],
                         [line["seal_sha256"] for line in sealed])
        self.assertTrue(self.shown[-1].startswith("Shadow loop: 1 completed, 1 failed; booked US$"), self.shown)
        self.assertEqual(shadow.record_gate(self.out, self.plan()), [])

    def test_record_gate_rejects_bad_lines(self):
        self.full_run(("binary",))
        plan = self.plan()
        self.assertEqual(shadow.record_gate(self.out, plan), [])
        clean = {name: self.out_lines(name) for name in shadow.OUT_FILES}
        self.assertTrue(all(clean[name] for name in (shadow.SEALED_FILE, shadow.BOXES_FILE, shadow.STATUS_FILE,
                                                     shadow.SPEND_FILE)))

        def gate_with(change):
            folder = Path(f"gate-{next(self.counter)}")
            folder.mkdir()
            lines = copy.deepcopy(clean)
            change(lines)
            for name, items in lines.items():
                with open(folder / name, "w", encoding="utf-8", newline="\n") as file:
                    for item in items:
                        file.write((item if isinstance(item, str) else json.dumps(item)) + "\n")
            return " | ".join(shadow.record_gate(folder, plan))

        def first(name, **update):
            return lambda lines: lines[name][0].update(update)

        cases = {
            "a field not allowed": (first(shadow.STATUS_FILE, note="SYNTHETIC"), "fields not allowed"),
            "a forecast key": (first(shadow.STATUS_FILE, probability=0.35), "a forecast key outside a box"),
            "a nested forecast key": (lambda lines: lines[shadow.ALERTS_FILE].append(
                {"kind": "SYNTHETIC", "detail": {"forecast": 0.35}}), "a forecast key outside a box"),
            # The loop calls hold the counts and bounds: in a box only.
            "the loop calls": (first(shadow.STATUS_FILE, loop_calls=[{"bound": 1}]), "a forecast key outside a box"),
            "an alert detail": (lambda lines: lines[shadow.ALERTS_FILE].append(
                {"kind": "SYNTHETIC", "detail": "SYNTHETIC detail"}), "an alert with a detail"),
            "an id not planned": (first(shadow.SEALED_FILE, question_id=9999), "is not in the plan"),
            "a status not planned": (first(shadow.STATUS_FILE, question_id=9999), "is not in the plan"),
            "a missing box": (lambda lines: lines[shadow.BOXES_FILE].clear(), "its box is missing"),
            "a big box": (first(shadow.BOXES_FILE, box="A" * (shadow.BOX_BYTES + 4)), "the box is over"),
            "a box not base64": (first(shadow.BOXES_FILE, box="%%%SYNTHETIC"), "the box is not base64"),
            "not JSON": (lambda lines: lines[shadow.STATUS_FILE].append("{SYNTHETIC"), "not JSON objects"),
            "not an object": (lambda lines: lines[shadow.SPEND_FILE].append("[1, 2]"), "not JSON objects"),
            "an unknown status": (first(shadow.STATUS_FILE, status="posted"), "not a status"),
            "a live spend line": (first(shadow.SPEND_FILE, run_mode="tournament"), "not a shadow spend line"),
            "a live ledger line": (first(shadow.SEALED_FILE, ledger_version=2), "not a shadow line"),
            "an address with a title": (
                first(shadow.SEALED_FILE, url="https://www.metaculus.com/questions/601/synthetic-title/"),
                "not a question address"),
            "a sealed line with more": (first(shadow.SEALED_FILE, reasoning="SYNTHETIC"), "not a sealed line"),
        }
        for name, (change, reason) in cases.items():
            with self.subTest(case=name):
                self.assertIn(reason, gate_with(change))


# ==================================================================== kept apart from the live path

# P2 has a shadow of its own (GLASS_EARTH_P2_NUMERIC=shadow, in main.py and the
# tournament workflow): the same word for another thing. So the check that live
# code holds no hook to this shadow reads for this shadow's own names, not for
# the word: its modules, its settings, its files, its log branch and its part
# of spend.py.
SHADOW_MODULES = ("shadow", "shadow_seal", "agent_loop", "web_tools", "python_tool", "pta_readout")
# The first line of this shadow's part of spend.py, which runs to the end of the file.
SPEND_SECTION = "# ---------------------------------------------------------------- the shadow (A1)"
# A name stands alone: no letter, digit or underscore on either side.
_NO_NAME_BEFORE, _NO_NAME_AFTER = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"


def imported_names(source: str) -> set[str]:
    """
    The modules a source imports, by their first name: import x, from x import
    y, and a module asked for by its name as text, import_module("x"),
    __import__("x") or runpy's run_module("x").
    """
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            asked = node.args[0]
            if called in ("import_module", "__import__", "run_module") and isinstance(asked, ast.Constant):
                if isinstance(asked.value, str):
                    found.add(asked.value.split(".")[0])
    return found


def _top_level_names(tree: ast.Module, first_line: int = 1) -> dict[str, ast.AST]:
    """Each name a module assigns or defines at its top level from first_line on, with what it is given."""
    found: dict[str, ast.AST] = {}
    for node in tree.body:
        if node.lineno < first_line:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name] = node
        elif isinstance(node, ast.Assign):
            found.update({target.id: node.value for target in node.targets if isinstance(target, ast.Name)})
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found[node.target.id] = node.value
    return found


def spend_section_names() -> dict[str, ast.AST]:
    """What this shadow's part of spend.py defines: every top-level name from SPEND_SECTION's line on."""
    source = (REPO / "spend.py").read_text(encoding="utf-8")
    starts = [number for number, line in enumerate(source.splitlines(), start=1) if line.rstrip() == SPEND_SECTION]
    if len(starts) != 1:
        raise AssertionError(f"spend.py must hold the line {SPEND_SECTION!r} once, but holds it {len(starts)} times")
    return _top_level_names(ast.parse(source), starts[0])


def shadow_settings() -> set[str]:
    """This shadow's settings: the text of each *_ENV name that its modules and its part of spend.py define."""
    # Two modules may use one name (each has a SWITCH_ENV), so the pairs are kept, not a dict.
    given = list(spend_section_names().items())
    for module in SHADOW_MODULES:
        given += _top_level_names(ast.parse((REPO / f"{module}.py").read_text(encoding="utf-8"))).items()
    return {
        value.value
        for name, value in given
        if name.endswith("_ENV") and isinstance(value, ast.Constant) and isinstance(value.value, str)
    }


def names_of_this_shadow(text: str) -> list[str]:
    """
    Each of this shadow's own names a text holds, sorted: a setting (or a longer
    name that starts with one), one of its files, its log branch, one of its
    modules, or a name its part of spend.py defines. An empty list: the text
    names none. The bare name shadow is the word P2 uses too, so it is found
    only where the module is run by its name: python -m shadow, or "-m",
    "shadow" in an argument list. Elsewhere it is left to imported_names.
    """
    files = {f"{name}.py" for name in SHADOW_MODULES} | {shadow.SHADOW_WORKFLOW}
    files |= {path.name for path in (REPO / "scripts").glob("shadow*")}
    whole = set(spend_section_names()) | (set(SHADOW_MODULES) - {"shadow"})
    found = {name for name in shadow_settings() if re.search(_NO_NAME_BEFORE + re.escape(name), text)}
    found |= {name for name in files | {shadow.LOG_BRANCH} if re.search(_NO_NAME_BEFORE + re.escape(name), text)}
    found |= {name for name in whole if re.search(_NO_NAME_BEFORE + re.escape(name) + _NO_NAME_AFTER, text)}
    # A module run by its name: -m then a space, or "-m", then the name in an argument list.
    run = _NO_NAME_BEFORE + r"-m(?:\s+|[\"']\s*,\s*[\"'])"
    found |= {name for name in SHADOW_MODULES if re.search(run + re.escape(name) + _NO_NAME_AFTER, text)}
    return sorted(found)


class Isolation(ShadowCase):
    def test_settings_default_off_and_bad_values_stop(self):
        settings = shadow.settings_from_env({})
        self.assertFalse(settings.on)
        self.assertEqual(settings.caps.for_day(DAY), (ZERO, ZERO))
        self.assertEqual((settings.credit_floor_usd, settings.seal_public_key, settings.handoff_key), (None, None, None))
        # (rule) 8 at once; (e) medium effort.
        self.assertEqual((settings.parallel, settings.effort), (8, "medium"))
        self.assertEqual(len(settings.missing_for_cards(DAY)), 5)
        self.assertEqual(len(settings.missing_for_loop()), 4)
        # GitHub passes an unset variable as an empty string: still off.
        for raw in ("", "  ", "false", "FALSE"):
            with self.subTest(switch=raw):
                self.assertFalse(shadow.settings_from_env(on_env(**{shadow.SWITCH_ENV: raw})).on)
        self.assertTrue(shadow.settings_from_env(on_env(**{shadow.SWITCH_ENV: " True "})).on)
        on = shadow.settings_from_env(on_env())
        self.assertEqual((on.missing_for_cards(DAY), on.missing_for_loop()), ([], []))
        self.assertEqual(on.handoff_key, HANDOFF_KEY)
        # The floor is at least twice the live daily cap that day: (c) max(10.00, 2 x 2.00) and max(10.00, 2 x 6.00).
        self.assertEqual(on.floor_on(DAY), Decimal("10.00"))
        raised = shadow.settings_from_env(on_env(**{spend.CAP_ENV: "6.00", spend.CAP_UNTIL_ENV: "2026-12-31"}))
        self.assertEqual(raised.floor_on(DAY), Decimal("12.00"))
        self.assertIn("past its end day", " ".join(on.missing_for_cards("2026-12-21")))
        short_key = base64.b64encode(b"SYNTHETIC" * 3).decode("ascii")
        bad = [
            (shadow.SWITCH_ENV, "yes"), (shadow.SWITCH_ENV, "1"),
            (shadow.PARALLEL_ENV, "9"), (shadow.PARALLEL_ENV, "0"), (shadow.PARALLEL_ENV, "eight"),
            (shadow.EFFORT_ENV, "max"),
            (shadow.CREDIT_FLOOR_ENV, "-1.00"), (shadow.CREDIT_FLOOR_ENV, "ten"),
            (shadow_seal.PUBLIC_KEY_ENV, "SYNTHETIC not base64!"), (shadow_seal.PUBLIC_KEY_ENV, short_key),
            (shadow.HANDOFF_KEY_ENV, short_key), (shadow.HANDOFF_KEY_ENV, "%%%SYNTHETIC"),
            (spend.SHADOW_DAILY_CAP_ENV, "-1.00"), (spend.SHADOW_TOTAL_CAP_ENV, "lots"),
            (spend.SHADOW_UNTIL_ENV, "20/12/2026"),
            (spend.CAP_ENV, "-1.00"),
        ]
        for name, value in bad:
            with self.subTest(setting=name, value=value):
                with self.assertRaises(shadow.ShadowSettingError) as caught:
                    shadow.settings_from_env(on_env(**{name: value}))
                if name in (shadow_seal.PUBLIC_KEY_ENV, shadow.HANDOFF_KEY_ENV):
                    self.assertNotIn(value, str(caught.exception))

        # Off: the cards job asks nothing of GitHub or Metaculus, and the loop job reads nothing.
        github = FakeGitHub()
        code, fake, _ = self.cards([load_post("binary")], env=self.env(**{shadow.SWITCH_ENV: None}), github=github)
        self.assertEqual((code, fake.calls, github.calls), (0, [], []))
        self.assertEqual(self.outputs(), {"loop": "no", "record": "no"})
        self.assertTrue(self.shown[-1].startswith("Shadow: nothing planned: GLASS_EARTH_SHADOW is not true"))
        model = ScriptedModel()
        self.assertEqual(self.loop(model, env=self.env(**{shadow.SWITCH_ENV: "false"})), 1)
        self.assertEqual((model.requests, self.credit_checks), ([], []))
        self.assertFalse(self.out.exists())
        # A bad value stops the command with exit 1, and never repeats a key.
        code = shadow.main(
            ["cards", "--ledger", str(self.ledger), "--log", str(self.log_dir), "--out", str(self.handoff)],
            environ=on_env(**{shadow.HANDOFF_KEY_ENV: short_key}),
        )
        self.assertEqual(code, 1)
        self.assertTrue(self.shown[-1].startswith("Shadow cards: stopped by a setting or key:"))
        self.assertNotIn(short_key, self.shown[-1])

    def test_quiet_output_holds_no_card_text(self):
        names = tuple(POSTS)
        self.full_run(names)
        self.assertEqual(self.record(), 0)
        self.assertEqual(len(self.shown), 3)
        cards = self.handed_cards()
        forbidden = [text for card in cards for text in card_texts(card)]
        forbidden += list(CROWD_MARKERS) + [FAKE_TOKEN, OPENROUTER_KEY, SEAL_PUBLIC_TEXT, "SYNTHETIC", "Probability",
                                            on_env()[shadow.HANDOFF_KEY_ENV]]
        for line in self.shown:
            with self.subTest(line=line[:40]):
                for text in forbidden:
                    self.assertNotIn(text, line)
        self.assertTrue(self.shown[0].startswith("Shadow plan: 9 due, 0 left for a later run, 0 skipped, 7 post(s) read"))
        # A ninth card starts when the first of eight frees its slot: the run budget of US$12.00 (c) holds 8 caps
        # at once, and a finished question keeps only what it booked.
        self.assertTrue(self.shown[1].startswith("Shadow loop: 9 completed; booked US$"), self.shown)
        self.assertTrue(self.shown[2].startswith("Shadow record: run 777 recorded; 12 due id(s), 0 skipped"), self.shown)

    def test_live_code_does_not_import_the_shadow(self):
        shadow_modules = set(SHADOW_MODULES)

        def imports_of(path):
            return imported_names(path.read_text(encoding="utf-8"))

        local = {path.stem for path in REPO.glob("*.py")}
        self.assertLessEqual(shadow_modules, local)
        # Every repository module the live entry points reach.
        entries = [REPO / "main.py"] + [
            REPO / "scripts" / name
            for name in ("learning_loop.py", "go_live.py", "dispatch_forecast.py", "backup_salts.py",
                         "timestamp_ledger.py", "coverage_alert.py", "check_changes.py")
        ]
        seen, todo = set(), list(entries)
        while todo:
            path = todo.pop()
            if path in seen:
                continue
            seen.add(path)
            todo += [REPO / f"{name}.py" for name in imports_of(path) & local]
        reached = {path.stem for path in seen}
        self.assertIn("spend", reached)
        self.assertEqual(reached & shadow_modules, set())
        # Nothing in main.py or the live workflows names this shadow: no hook to switch off. P2's own
        # shadow is named there (the same word, another thing), so the check is names_of_this_shadow.
        self.assertEqual(names_of_this_shadow((REPO / "main.py").read_text(encoding="utf-8")), [])
        workflows = REPO / ".github" / "workflows"
        for path in sorted(workflows.glob("*.yaml")):
            if path.name != shadow.SHADOW_WORKFLOW:
                with self.subTest(workflow=path.name):
                    self.assert_no_hook_in_live_workflow(path.read_text(encoding="utf-8"))
        # The shadow workflow is the only one that runs shadow.py.
        self.assertIn("shadow.py", (workflows / shadow.SHADOW_WORKFLOW).read_text(encoding="utf-8"))

    def assert_no_hook_in_live_workflow(self, body):
        """A live workflow's text names none of this shadow's names, and a line in it says shadow only of P2's."""
        self.assertEqual(names_of_this_shadow(body), [])
        # And in a live workflow a line says shadow only of P2's.
        stray = [n for n, line in enumerate(body.splitlines(), start=1)
                 if "shadow" in line.lower() and "p2" not in line.lower()]
        self.assertEqual(stray, [], "lines that say shadow and not P2")

    def test_the_workflow_check_fails_a_line_that_says_shadow_and_not_p2(self):
        # SYNTHETIC lines of a live workflow that name P2's shadow only: they pass.
        p2s = "\n".join((
            "name: SYNTHETIC live workflow",
            "      GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD: ${{ vars.GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD }}",
            "      - run: echo P2 Shadow pass",
        ))
        self.assert_no_hook_in_live_workflow(p2s)
        # Lines 4 and 5 say shadow, in any case, and name none of this shadow's names: only the stray-line rule
        # finds them.
        stray = p2s + "\n      - run: echo shadow\n      - run: echo SHADOW"
        self.assertEqual(names_of_this_shadow(stray), [])
        with self.assertRaises(AssertionError) as caught:
            self.assert_no_hook_in_live_workflow(stray)
        self.assertIn("lines that say shadow and not P2", str(caught.exception))
        self.assertIn("[4, 5]", str(caught.exception))
        # A line that names one of its modules without the word: the names rule finds it.
        with self.assertRaises(AssertionError) as caught:
            self.assert_no_hook_in_live_workflow(p2s + "\n      - run: python -m agent_loop")
        self.assertIn("agent_loop", str(caught.exception))

    def test_top_level_names_count_an_annotated_name(self):
        # SYNTHETIC source: an annotated constant is a name the module defines, as a plain one is. A bare
        # annotation gives no value, and names inside a function or a class are not at the top level.
        source = (
            'X_ENV: str = "SYNTHETIC_X"\nY_ENV = "SYNTHETIC_Y"\nZ: int\n\n\n'
            "def f():\n    W: int = 3\n\n\nclass C:\n    V = 4\n"
        )
        names = _top_level_names(ast.parse(source))
        self.assertEqual(sorted(names), ["C", "X_ENV", "Y_ENV", "f"])
        self.assertEqual(names["X_ENV"].value, "SYNTHETIC_X")
        # From a line on: only what starts there or later.
        self.assertEqual(sorted(_top_level_names(ast.parse(source), first_line=2)), ["C", "Y_ENV", "f"])

    def test_the_names_check_finds_this_shadow_and_not_p2s(self):
        # Every setting of this shadow starts with its switch's name, but for pta_readout's gate.
        gate = "GLASS_EARTH_PTA_GATE"
        settings = shadow_settings()
        self.assertLessEqual({shadow.SWITCH_ENV, shadow.PARALLEL_ENV, spend.SHADOW_DAILY_CAP_ENV}, settings)
        self.assertEqual({name for name in settings if not name.startswith(shadow.SWITCH_ENV)}, {gate})
        # The walk over the imports also follows a module asked for by its name as text.
        self.assertEqual(imported_names('import importlib\nimportlib.import_module("shadow")'), {"importlib", "shadow"})
        self.assertEqual(imported_names('keys = __import__("shadow_seal.keys")'), {"shadow_seal"})
        self.assertEqual(imported_names('mode = "shadow"\nfrom spend import ShadowAllowance'), {"spend"})
        # Its part of spend.py holds its meter and its caps, and nothing of P2's.
        section = set(spend_section_names())
        self.assertLessEqual({"ShadowSpendMeter", "ShadowCaps", "shadow_caps_from_env", "SHADOW_RUN_MODE"}, section)
        self.assertEqual({name for name in section if not hasattr(spend, name)}, set())
        # P2's shadow, as main.py and the tournament workflow name it: none of this shadow's names.
        p2s = (
            'if self.p2_numeric == "shadow":',
            "from spend import SHADOW_ALLOWANCE_ENV, SHADOW_CALL_EVENT, ShadowAllowance, shadow_day_text",
            "GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD: ${{ vars.GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD }}",
            "forecasts/p2_shadow.jsonl forecasts/p2_shadow_boxes.jsonl",
            "P2 shadow: no pass in this run",
        )
        for text in p2s:
            with self.subTest(p2=text):
                self.assertEqual(names_of_this_shadow(text), [])
        p2_names = {"SHADOW_ALLOWANCE_ENV", "SHADOW_CALL_EVENT", "ShadowAllowance", "shadow_day_text"}
        self.assertEqual(section & p2_names, set())
        # A hook to this shadow, each way one could be written: found, by the name it uses.
        parallel = f"{shadow.PARALLEL_ENV}: ${{{{ vars.{shadow.PARALLEL_ENV} }}}}"
        hooks = {
            f'os.getenv("{shadow.SWITCH_ENV}")': [shadow.SWITCH_ENV],
            parallel: [shadow.PARALLEL_ENV, shadow.SWITCH_ENV],
            f"if os.getenv('{gate}'):": [gate],
            "run: python shadow.py cards": ["shadow.py"],
            "run: bash scripts/shadow_log.sh": ["shadow_log.sh"],
            "uses: ./.github/workflows/shadow_loop.yaml": [shadow.SHADOW_WORKFLOW],
            f"ref: {shadow.LOG_BRANCH}": [shadow.LOG_BRANCH],
            'importlib.import_module("agent_loop")': ["agent_loop"],
            "from spend import ShadowSpendMeter": ["ShadowSpendMeter"],
            "caps = spend.shadow_caps_from_env()": ["shadow_caps_from_env"],
        }
        for text, named in hooks.items():
            with self.subTest(hook=text):
                self.assertEqual(names_of_this_shadow(text), sorted(named))

    def test_the_names_check_finds_this_shadow_run_by_its_module_name(self):
        # The bare name shadow is the word P2 uses too, so a text may hold it. Run as a module by its name, it is
        # a hook all the same: found on a command line, in an argument list, and through runpy. SYNTHETIC lines.
        hooks = {
            "      - run: python -m shadow cards  # P2": ["shadow"],
            'subprocess.run([sys.executable, "-m", "shadow", "cards"])': ["shadow"],
            "subprocess.run(['python', '-m', 'shadow_seal'])": ["shadow_seal"],
        }
        for text, named in hooks.items():
            with self.subTest(hook=text):
                self.assertEqual(names_of_this_shadow(text), named)
        workflow = "name: SYNTHETIC live workflow\n      - run: python -m shadow cards  # P2"
        with self.assertRaises(AssertionError) as caught:
            self.assert_no_hook_in_live_workflow(workflow)
        self.assertIn("shadow", str(caught.exception))
        runs = 'import runpy\nrunpy.run_module("shadow", run_name="__main__")'
        self.assertEqual(imported_names(runs), {"runpy", "shadow"})
        # Another module run by its name, a longer name, and P2's words: not this shadow.
        for text in ("      - run: python -m unittest discover -s tests", "python -m shadowed", "python -m p2_shadow",
                     "--p2-numeric shadow", 'if self.p2_numeric == "shadow":'):
            with self.subTest(other=text):
                self.assertEqual(names_of_this_shadow(text), [])

    def test_meter_paths_never_touch_forecasts(self):
        self.post(*lines_for("binary", "conditional"))
        ledger_before = self.ledger.read_bytes()
        self.cards([load_post("binary"), load_post("conditional")])
        self.assertEqual(self.loop(ResearchingModel()), 0)
        self.assertEqual(self.record(), 0)
        self.assertFalse(Path("forecasts").exists())
        self.assertEqual(sorted(path.name for path in Path("code/forecasts").iterdir()), ["ledger.jsonl"])
        self.assertEqual(self.ledger.read_bytes(), ledger_before)
        made = sorted(path.as_posix() for path in Path(".").rglob("*") if path.is_file())
        for path in made:
            self.assertTrue(path.startswith(("code/", "log/", "handoff/", "out/", "github_output.txt")), path)
        for path in (self.out / shadow.SPEND_FILE, self.log_dir / shadow.SPEND_FILE):
            lines = self.read_jsonl(path)
            self.assertTrue(lines)
            self.assertEqual({line["run_mode"] for line in lines}, {"shadow"})
        # The live meter's paths are never the shadow's.
        log_path, read_paths = spend.spend_log_paths(github_actions=True)
        self.assertEqual((log_path.as_posix(), [p.as_posix() for p in read_paths]),
                         ("forecasts/spend.jsonl", ["forecasts/spend.jsonl"]))
        meter = shadow_meter(log_path="out/meter.jsonl")
        self.assertEqual([p.as_posix() for p in meter.read_paths], ["out/meter.jsonl"])

    def test_new_files_have_no_em_dashes_or_key_shaped_strings(self):
        files = [
            "python_tool.py", "pta_readout.py", "agent_loop.py", "web_tools.py", "shadow.py", "shadow_seal.py",
            "scripts/pta_readout.py", "scripts/shadow_keypair.py", "scripts/shadow_log.sh",
            "scripts/shadow_smoke.py", "tests/fixtures/shadow/smoke_cards.json",
            ".github/workflows/shadow_loop.yaml", "third_party/nostreambot/NOTICE.md",
        ]
        key_shaped = re.compile(r"sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|\bsk-[A-Za-z0-9_-]{20,}")
        banned = ("genu" + "inely", "hones" + "tly")
        for name in files:
            with self.subTest(file=name):
                text = (REPO / name).read_text(encoding="utf-8")
                self.assertNotIn(EM_DASH, text)
                self.assertIsNone(key_shaped.search(text))
                for word in banned:
                    self.assertNotIn(word, text.lower())


if __name__ == "__main__":
    unittest.main()
