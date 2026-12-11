"""
The shadow's smoke test (scripts/shadow_smoke.py), on fakes only. The script
spends real money when it runs, so no test runs it for real: the loop model
is ScriptedModel, the tools are FakeToolBox, OpenRouter's key check is a
fake, and the loop runs on a virtual clock (tests/virtual_time.py).

The tests show that it refuses to start without its spend flag, with an
amount above US$3.00 (rule), with a card from Metaculus, with no public key
and with no credit floor; that its cap holds; that its records are sealed
and open with the private key; and that it makes no Metaculus or GitHub
request. Every amount is SYNTHETIC unless labelled.
"""

# First: no .env, no network, the fakes installed (tests/support.py).
from shadow_fakes import (  # isort: skip
    NOW,
    FakeToolBox,
    Reply,
    ScriptedModel,
    fetch,
    live_answer,
    parse_with_dates,
    search,
)

import asyncio
import base64
import contextlib
import copy
import functools
import importlib.util
import io
import json
import os
import sys
import unittest
import urllib.request
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from unittest import mock

import httpx
import requests
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

import run_log
import shadow
import shadow_seal
import web_tools
from agent_loop import metered_completion
from python_tool import SandboxStatus
from spend import money_display
from support import FIXTURES, REPO, OfflineTestCase
from virtual_time import VirtualTimeLoop, run_virtual

SCRIPT = REPO / "scripts" / "shadow_smoke.py"
CARDS = FIXTURES / "shadow" / "smoke_cards.json"
SMOKE_IDS = [990001, 990002]
START = 1000.0
# SYNTHETIC keys: 32 readable bytes, never a real key.
SEAL_KEY = X25519PrivateKey.from_private_bytes(b"SYNTHETIC-smoke-seal-key-tests!!")
SEAL_PUBLIC_TEXT = base64.b64encode(shadow_seal.raw_public(SEAL_KEY.public_key())).decode("ascii")
OPENROUTER_KEY = "SYNTHETIC-openrouter-key-for-the-smoke-tests"


def smoke_module():
    """scripts/shadow_smoke.py, loaded once (tests/test_shadow_workflow.py loads it the same way)."""
    if "shadow_smoke" not in sys.modules:
        spec = importlib.util.spec_from_file_location("shadow_smoke", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules["shadow_smoke"] = module
        spec.loader.exec_module(module)
    return sys.modules["shadow_smoke"]


smoke = smoke_module()


def smoke_env(**extra):
    """What the smoke job gives the script (SYNTHETIC values). A value of None leaves that setting out."""
    env = {
        shadow.CREDIT_FLOOR_ENV: "10.00",
        "OPENROUTER_API_KEY": OPENROUTER_KEY,
        "GITHUB_RUN_ID": "4242",
    }
    env.update(extra)
    return {name: value for name, value in env.items() if value is not None}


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

    def __init__(self, **kwargs):
        super().__init__(then=self._next, **kwargs)

    def _next(self, n):
        if any(message.get("role") == "tool" for message in self.requests[-1]["messages"]):
            return Reply(text="SYNTHETIC notes on what the pages said.")
        return Reply(calls=[search(), fetch()])


class Forbidden:
    """Stands in for a way out to the network: it keeps the call and raises."""

    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __call__(self, *args, **kwargs):
        self.calls.append(self.name)
        raise AssertionError(f"SYNTHETIC: the smoke test called {self.name}")


class SmokeCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.models.parse_answer = parse_with_dates
        self.shown = []
        patcher = mock.patch.object(run_log, "show", self.shown.append)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.credit_checks = []
        self.toolboxes = []

    def argv(self, *, spend="3.00", cards=CARDS, public_key=SEAL_PUBLIC_TEXT):
        args = ["--cards", str(cards), "--out", "out", "--public-key", public_key]
        if spend is not None:
            args += [smoke.SPEND_FLAG, spend]
        return args

    def smoke(self, argv=None, *, model=None, env=None):
        """The smoke test with the model, the tools and the key check faked, on a virtual clock."""
        model = model if model is not None else ResearchingModel()

        def credit_fetch(api_key):
            self.credit_checks.append(api_key)
            return {"data": {"limit": "200.00", "limit_remaining": "100.00"}}

        def factory(meter):
            def make():
                toolbox = FakeToolBox(meter)
                self.toolboxes.append(toolbox)
                return toolbox

            return make

        code = smoke.smoke_command(
            argv if argv is not None else self.argv(),
            env if env is not None else smoke_env(),
            now_utc=virtual_now,
            complete=functools.partial(metered_completion, acompletion=model),
            toolbox_factory=factory,
            credit_fetch=credit_fetch,
            python_status=SandboxStatus(on=False, why="SYNTHETIC: off in the tests"),
            runner_loop=lambda coroutine: run_virtual(coroutine, VirtualTimeLoop(start=START)),
        )
        return code, model

    def assert_not_started(self, code, model, words):
        self.assertEqual(code, 2)
        self.assertEqual(len(self.shown), 1, self.shown)
        self.assertTrue(self.shown[0].startswith("Shadow smoke: not started: "), self.shown)
        self.assertIn(words, self.shown[0])
        # Nothing was called, and nothing was written.
        self.assertEqual(model.requests, [])
        self.assertEqual(self.credit_checks, [])
        self.assertEqual(self.toolboxes, [])
        self.assertFalse(Path("out").exists())

    def smoke_cards(self):
        return json.loads(CARDS.read_text(encoding="utf-8"))["cards"]

    def cards_file(self, cards):
        path = Path("cards.json")
        path.write_text(json.dumps({"cards": cards}), encoding="utf-8")
        return path

    def out_lines(self, name):
        return self.read_jsonl(Path("out") / name)

    def spy(self):
        """What smoke_command hands shadow.run_in_shadow, and what it gets back."""
        seen = {}
        real = shadow.run_in_shadow

        def spy(environ, settings, **kwargs):
            seen.update(environ=dict(environ), settings=settings, **kwargs)
            outcomes, meter = real(environ, settings, **kwargs)
            seen.update(outcomes=outcomes, meter=meter)
            return outcomes, meter

        patcher = mock.patch.object(shadow, "run_in_shadow", spy)
        patcher.start()
        self.addCleanup(patcher.stop)
        return seen


class Refusals(SmokeCase):
    def test_refuses_without_spend_flag(self):
        code, model = self.smoke(self.argv(spend=None))
        self.assert_not_started(code, model, smoke.SPEND_FLAG)
        self.assertIn("US$3.00", self.shown[0])
        # The flag with no amount is a usage error: argparse stops with code 2.
        model = ResearchingModel()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            self.smoke(self.argv(spend=None) + [smoke.SPEND_FLAG], model=model)
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual((model.requests, self.credit_checks, self.toolboxes), ([], [], []))
        self.assertFalse(Path("out").exists())

    def test_refuses_a_flag_above_three_dollars(self):
        # (rule) two questions at the US$1.50 question cap.
        self.assertEqual(smoke.SMOKE_CAP_USD, Decimal("3.00"))
        refused = ("3.01", "3.000001", "4", "300", "1e3", "0", "0.00", "-1", "NaN", "sNaN", "Infinity", "abc", "", " ")
        for amount in refused:
            with self.subTest(amount=amount):
                self.shown.clear()
                code, model = self.smoke(self.argv(spend=amount))
                self.assert_not_started(code, model, smoke.SPEND_FLAG)
        for amount, budget in (("3.00", "3.00"), ("3", "3"), (" 0.50 ", "0.50"), ("2.999", "2.999")):
            with self.subTest(amount=amount):
                self.assertEqual(smoke.spend_limit(amount), Decimal(budget))

    def test_cards_are_not_metaculus(self):
        # The fixture: two cards with made-up ids, no post, no page and no word of Metaculus.
        cards = self.smoke_cards()
        self.assertEqual([card["id_of_question"] for card in cards], SMOKE_IDS)
        self.assertEqual(smoke.load_cards(CARDS), cards)
        self.assertNotIn("metaculus", CARDS.read_text(encoding="utf-8").casefold())
        for card in cards:
            self.assertEqual((card["id_of_post"], card["page_url"]), (None, None))
            question = shadow.question_from_card(card)
            self.assertEqual((question.id_of_post, question.page_url), (None, None))
        # A card from Metaculus, or any card with a post or a page, stops the test before anything is called.
        page = copy.deepcopy(cards[0])
        page["page_url"] = "https://www.metaculus.com/questions/601/"
        post = copy.deepcopy(cards[0])
        post["id_of_post"] = 601
        other_page = copy.deepcopy(cards[0])
        other_page["page_url"] = "https://example.org/questions/601/"
        named = copy.deepcopy(cards[1])
        named["background_info"] = "SYNTHETIC: copied from METACULUS."
        bad_sets = {
            "metaculus page": ([page, cards[1]], "mentions Metaculus"),
            "post id": ([post, cards[1]], "post id or a page address"),
            "other page": ([cards[0], other_page], "post id or a page address"),
            "named": ([cards[0], named], "mentions Metaculus"),
            "three cards": (cards + [copy.deepcopy(cards[0])], "1 to 2 cards"),
            "no cards": ([], "1 to 2 cards"),
            "not an object": ([cards[0], "SYNTHETIC"], "not an object"),
            "unreadable card": ([{"class": "SYNTHETIC"}], "cannot be read"),
        }
        for name, (bad, words) in bad_sets.items():
            with self.subTest(cards=name):
                self.shown.clear()
                code, model = self.smoke(self.argv(cards=self.cards_file(bad)))
                self.assert_not_started(code, model, words)
        with self.subTest(cards="missing file"):
            self.shown.clear()
            code, model = self.smoke(self.argv(cards=Path("missing.json")))
            self.assert_not_started(code, model, "cannot be read")

    def test_refuses_without_a_public_key_or_a_credit_floor(self):
        cases = {
            "no key": (self.argv(public_key=""), smoke_env(), "--public-key"),
            "blank key": (self.argv(public_key="  "), smoke_env(), "--public-key"),
            "not a key": (self.argv(public_key="SYNTHETIC-not-a-key"), smoke_env(), shadow_seal.PUBLIC_KEY_ENV),
            "no floor": (self.argv(), smoke_env(**{shadow.CREDIT_FLOOR_ENV: None}), shadow.CREDIT_FLOOR_ENV),
            "blank floor": (self.argv(), smoke_env(**{shadow.CREDIT_FLOOR_ENV: ""}), shadow.CREDIT_FLOOR_ENV),
        }
        for name, (argv, env, words) in cases.items():
            with self.subTest(case=name):
                self.shown.clear()
                code, model = self.smoke(argv, env=env)
                self.assert_not_started(code, model, words)


class Cap(SmokeCase):
    def test_cap_is_three_dollars(self):
        seen = self.spy()
        # SYNTHETIC costs: each research turn reports US$0.12 and asks for a page; each final turn US$0.20.
        model = ScriptedModel(
            then=lambda n: Reply(calls=[fetch(f"https://example.org/{n}")], cost="0.12"),
            final=lambda prompt, n: Reply(text=live_answer(prompt), cost="0.20"),
        )
        news = {
            web_tools.NEWS_SWITCH_ENV: "on",
            web_tools.NEWS_PRICE_ENV: "0.01",
            "ASKNEWS_CLIENT_ID": "SYNTHETIC-client",
            "ASKNEWS_SECRET": "SYNTHETIC-secret",
        }
        code, _ = self.smoke(model=model, env=smoke_env(**news))
        self.assertEqual(code, 0, self.shown)
        meter = seen["meter"]
        # (rule) the run budget is the flag's amount, at most US$3.00, with US$1.50 a question and 2 at once.
        self.assertEqual((seen["budget"], meter.cap, meter.question_cap),
                         (Decimal("3.00"), Decimal("3.00"), Decimal("1.50")))
        self.assertEqual((seen["at_once"], meter.max_questions_at_once), (2, 2))
        self.assertEqual(seen["out_dir"], Path("out"))
        # AskNews stays off, and its settings and keys never reach the loop.
        self.assertIsNone(seen["settings"].news_price_usd)
        for name in smoke.LEFT_OUT:
            self.assertNotIn(name, seen["environ"])
        # Each question ended its research for money and still gave its forecast. Both end at the same virtual
        # second, so their order is not fixed.
        self.assertEqual(
            sorted((outcome.question_ids, outcome.status, outcome.stop_reason) for outcome in seen["outcomes"]),
            [([990001], "completed", "money"), ([990002], "completed", "money")],
        )
        lines = [line for line in self.out_lines(shadow.SPEND_FILE) if line["event"] == "model_call"]
        by_question = {}
        for line in lines:
            # Each call was reserved at its worst case before it was made, and cost no more.
            self.assertGreaterEqual(Decimal(str(line["worst_case_usd"])), Decimal(str(line["cost_usd"])), line)
            cost = Decimal(str(line["cost_usd"]))
            by_question[line["question_id"]] = by_question.get(line["question_id"], Decimal(0)) + cost
        self.assertEqual(sorted(by_question), SMOKE_IDS)
        for question_id, booked in by_question.items():
            with self.subTest(question=question_id):
                self.assertGreater(booked, Decimal("0.80"))
                self.assertLessEqual(booked, Decimal("1.50"))
        total = sum(by_question.values())
        self.assertLessEqual(total, Decimal("3.00"))
        self.assertEqual(meter.spent_this_run, total)
        self.assertEqual(self.shown[-1], f"Shadow smoke: booked US${money_display(total)} of its cap of US$3.00.")

    def test_a_smaller_amount_starts_fewer_questions(self):
        seen = self.spy()
        code, _ = self.smoke(self.argv(spend="2.00"))
        self.assertEqual(code, 1)
        self.assertEqual(seen["meter"].cap, Decimal("2.00"))
        statuses = [
            (line["question_id"], line["status"], line["stop_reason"]) for line in self.out_lines(shadow.STATUS_FILE)
        ]
        # The first question holds its US$1.50 cap, so the second does not fit in US$2.00 (c).
        self.assertEqual(sorted(statuses), [(990001, "completed", "done"), (990002, "not_started", "no_budget")])
        self.assertLessEqual(seen["meter"].spent_this_run, Decimal("1.50"))
        self.assertIn("Shadow smoke: question 990002: not_started (no_budget), 0 s, US$0.0000.", self.shown)


class DryRun(SmokeCase):
    def test_dry_run_with_fakes_reaches_sealed_records(self):
        key_file = Path("seal_public.txt")
        key_file.write_text(SEAL_PUBLIC_TEXT + "\n", encoding="ascii")
        code, model = self.smoke(self.argv(public_key=str(key_file)))
        self.assertEqual(code, 0, self.shown)
        self.assertEqual(model.final_calls, 2)
        # Only the loop job's files (alerts.jsonl only when there is an alert).
        written = {path.name for path in Path("out").iterdir()}
        self.assertLessEqual(written, set(shadow.OUT_FILES))
        self.assertLessEqual({shadow.SEALED_FILE, shadow.BOXES_FILE, shadow.STATUS_FILE, shadow.SPEND_FILE}, written)
        boxes = {line["seal_sha256"]: line["box"] for line in self.out_lines(shadow.BOXES_FILE)}
        records = {}
        for line in self.out_lines(shadow.SEALED_FILE):
            record = shadow_seal.open_shadow_box(line["seal_sha256"], boxes[line["seal_sha256"]], SEAL_KEY)
            records[record["question_id"]] = record
        self.assertEqual(sorted(records), SMOKE_IDS)
        for question_id, record in records.items():
            with self.subTest(question=question_id):
                self.assertEqual((record["run_mode"], record["loop_status"], record["stop_reason"]),
                                 ("shadow", "completed", "done"))
                self.assertEqual((record["url"], record["post_id"]), (None, None))
                self.assertGreater(record["tool_calls"], 0)
        self.assertEqual(records[990001]["final_forecast"], {"probability_yes": 0.35})
        cdf = records[990002]["final_forecast"]["continuous_cdf"]
        self.assertEqual(len(cdf), 201)
        self.assertEqual(cdf, sorted(cdf))
        # The status lines hold ids, codes, times and money, and no words of the questions.
        statuses = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual(sorted((line["question_id"], line["status"], line["url"], line["run_id"]) for line in statuses),
                         [(990001, "completed", None, "4242"), (990002, "completed", None, "4242")])
        public_text = json.dumps(statuses) + json.dumps(self.out_lines(shadow.SPEND_FILE)) + "\n".join(self.shown)
        for card in self.smoke_cards():
            for words in (card["question_text"], card["resolution_criteria"], card["background_info"]):
                self.assertNotIn(words[:30], public_text)
        # One line a question, then the money.
        self.assertEqual(len(self.shown), 3, self.shown)
        for question_id in SMOKE_IDS:
            self.assertTrue(
                any(line.startswith(f"Shadow smoke: question {question_id}: completed (done), ") for line in self.shown),
                self.shown,
            )
        self.assertTrue(self.shown[-1].startswith("Shadow smoke: booked US$"), self.shown)

    def test_a_run_that_seals_nothing_does_not_pass(self):
        """
        A public key of 32 zero bytes reads as a key and cannot seal: X25519 refuses the exchange. Both
        questions are researched and forecast, no record is sealed, each ends failed (not_sealed), and the
        smoke test exits 1. Exit 0 means every question has a sealed record.
        """
        with self.assertLogs("shadow", level="ERROR"):
            code, model = self.smoke(self.argv(public_key=base64.b64encode(bytes(32)).decode("ascii")))
        self.assertEqual(code, 1, self.shown)
        self.assertEqual(model.final_calls, 2)
        for name in (shadow.SEALED_FILE, shadow.BOXES_FILE):
            self.assertFalse((Path("out") / name).exists(), name)
        statuses = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual(sorted((line["question_id"], line["status"], line["stop_reason"], line["seal_sha256"])
                                for line in statuses),
                         [(990001, "failed", "not_sealed", None), (990002, "failed", "not_sealed", None)])
        for question_id in SMOKE_IDS:
            self.assertTrue(
                any(line.startswith(f"Shadow smoke: question {question_id}: failed (not_sealed), ")
                    for line in self.shown),
                self.shown,
            )

    def test_a_403_on_every_request_does_not_pass(self):
        """
        OpenRouter refuses every request (a 403: a guardrail or a budget on the key, SYNTHETIC). Each question
        makes its research call and both tries of its forecast, ends failed (refused), and the exit code is 1.
        """
        refused = ScriptedModel(then=lambda n: Reply(error=StatusError(403)),
                                final=lambda prompt, n: Reply(error=StatusError(403)))
        with self.assertLogs(level="WARNING"):
            code, model = self.smoke(self.argv(), model=refused)
        self.assertEqual(code, 1, self.shown)
        self.assertEqual((model.research_calls, model.final_calls), (2, 4))
        for name in (shadow.SEALED_FILE, shadow.BOXES_FILE):
            self.assertFalse((Path("out") / name).exists(), name)
        for question_id in SMOKE_IDS:
            self.assertTrue(
                any(line.startswith(f"Shadow smoke: question {question_id}: failed (refused), ") for line in self.shown),
                self.shown,
            )

    def test_exit_0_does_not_show_that_research_worked(self):
        """
        What exit 0 does not show. Every research call is refused (a 403, SYNTHETIC), each forecast is still
        asked for and answered, and each record is sealed: both questions end completed (model_error) with no
        tool call, and the exit code is 0. So the status lines and the spend lines are read by hand.
        """
        code, model = self.smoke(self.argv(), model=ScriptedModel(then=lambda n: Reply(error=StatusError(403))))
        self.assertEqual(code, 0, self.shown)
        self.assertEqual((model.research_calls, model.final_calls), (2, 2))
        statuses = self.out_lines(shadow.STATUS_FILE)
        self.assertEqual(sorted((line["question_id"], line["status"], line["stop_reason"], line["tool_calls"])
                                for line in statuses),
                         [(990001, "completed", "model_error", 0), (990002, "completed", "model_error", 0)])
        self.assertEqual(sorted(line["seal_sha256"] for line in statuses),
                         sorted(line["seal_sha256"] for line in self.out_lines(shadow.SEALED_FILE)))
        for question_id in SMOKE_IDS:
            self.assertTrue(
                any(line.startswith(f"Shadow smoke: question {question_id}: completed (model_error), ")
                    for line in self.shown),
                self.shown,
            )

    def test_makes_no_metaculus_or_github_call(self):
        calls = []
        ways_out = [
            mock.patch.object(shadow, "MetaculusReader", Forbidden("MetaculusReader", calls)),
            mock.patch.object(shadow, "GitHubApi", Forbidden("GitHubApi", calls)),
            mock.patch.object(requests.Session, "request", Forbidden("requests", calls)),
            mock.patch.object(urllib.request, "urlopen", Forbidden("urlopen", calls)),
            mock.patch.object(httpx.Client, "send", Forbidden("httpx", calls)),
            mock.patch.object(httpx.AsyncClient, "send", Forbidden("httpx async", calls)),
        ]
        with contextlib.ExitStack() as stack:
            for way_out in ways_out:
                stack.enter_context(way_out)
            # The smoke job has no Metaculus token, so the test runs without one too.
            stack.enter_context(mock.patch.dict(os.environ))
            os.environ.pop("METACULUS_TOKEN", None)
            code, model = self.smoke()
        self.assertEqual(code, 0, self.shown)
        self.assertEqual(calls, [])
        # The fake Metaculus that tests/support.py puts in front of requests saw nothing either.
        self.assertEqual((self.metaculus.gets, self.metaculus.posts), ([], []))
        # The loop did run: the model, the tools and one key check a question.
        self.assertTrue(model.research_requests)
        self.assertEqual(len(self.toolboxes), 2)
        self.assertEqual(self.credit_checks, [OPENROUTER_KEY, OPENROUTER_KEY])


if __name__ == "__main__":
    unittest.main()
