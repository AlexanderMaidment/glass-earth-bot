"""
The parity switch, off (GLASS_EARTH_PARITY unset, empty or false): the bot is
byte for byte today's bot.

tests/fixtures/parity_off_golden.json was recorded by this file from the code
at 78e26fe, before any parity code existed: the first commit of the parity
branch holds this file, the golden and no source change. Each test runs the
bot on fakes and compares what it sent and wrote with the golden:

- every model request: the model, every keyword argument, and the SHA-256 of
  the messages (their full text, byte for byte);
- every Metaculus request: each GET's address and parameters, each forecast
  POST in full, and the SHA-256 of each comment's text;
- every spend line, every dry-run ledger line and every sealed record;
- the lines the run showed on the console.

Text is kept as a SHA-256 and a length, so the golden holds no question
text. Only what comes from the real clock or from a random salt is replaced
before comparing (VOLATILE_KEYS and VOLATILE_TEXT below); nothing else is.

The scenarios: the existing dry-run test's own run (tests/test_cli_dry_run.py,
one question), the same dry run over every question type, a live tournament
run as the workflow starts it, and that live run with eight questions side by
side (compared question by question, since their order then varies).

To record again, set PARITY_GOLDEN=record and run this file's tests. Do that
only on purpose: a new golden is a new claim about what today's bot is.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import forecasting_tools.ai_models.general_llm as general_llm

from spend import current_question
from support import FAKE_LEDGER_KEY_TEXT, FIXTURES, OfflineTestCase, load_fixture
from test_bot_batch import TYPICAL_COSTS, binary_post

GOLDEN = FIXTURES / "parity_off_golden.json"
RECORD = os.environ.get("PARITY_GOLDEN") == "record"

# The bot's clock in every scenario, so no prompt depends on the day it runs.
NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
OPTIONS = ["SYNTHETIC Amberflow", "SYNTHETIC Brightwater", "SYNTHETIC Coldbrook"]

# Values the real clock or a random salt gives. Their keys stay, so a field
# that appears or goes still shows.
VOLATILE_KEYS = frozenset({"recorded_at_utc", "utc_day", "salt"})
# The same, inside text: the minutes a question took, the meter's UTC day, and
# the time in the name of a dry run's report file.
VOLATILE_TEXT = (
    (re.compile(r"\*Time Spent\*: [0-9.]+ minutes"), "*Time Spent*: <minutes> minutes"),
    (re.compile(r"UTC day \d{4}-\d{2}-\d{2}"), "UTC day <day>"),
    (re.compile(r"Forecasts-for-[0-9-]+--"), "Forecasts-for-<time>--"),
)
# A ledger line's fields that hold question text: kept as a SHA-256.
TEXT_KEYS = frozenset({"title", "group_option", "final_forecast_readable", "option_labels"})


def steady(text: str) -> str:
    for pattern, replacement in VOLATILE_TEXT:
        text = pattern.sub(replacement, text)
    return text


def digest(value: Any) -> dict[str, Any]:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    text = steady(text)
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text)}


def plain(value: Any) -> Any:
    """A value as JSON holds it, with the volatile values replaced and question text as a digest."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in VOLATILE_KEYS:
                out[str(key)] = "<volatile>"
            elif key in TEXT_KEYS and item is not None:
                out[str(key)] = digest(item)
            else:
                out[str(key)] = plain(item)
        return out
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, str):
        return steady(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return repr(value)


def choice_post(n: int) -> dict:
    """A SYNTHETIC open multiple choice post with three options."""
    post = binary_post(n)
    post["title"] = post["question"]["title"] = f"SYNTHETIC: Which made-up river number {n} floods first?"
    post["question"].update(type="multiple_choice", options=list(OPTIONS), group_variable="SYNTHETIC river")
    return post


def every_type_page(slug: str, binaries: int = 2) -> dict:
    """Binary posts, one multiple choice post, and the numeric and discrete groups of the fixture."""
    posts = [binary_post(n) for n in range(1, binaries + 1)] + [choice_post(9)]
    posts += load_fixture("synthetic_group_posts.json")["results"]
    for post in posts:
        post["projects"]["tournament"][0]["slug"] = slug
    return {"next": None, "previous": None, "results": posts}


class _Recorder:
    """Stands in front of the fake model and keeps each request as it was sent, in the order sent."""

    def __init__(self, inner: Callable[..., Any]) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    async def acompletion(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        tag = current_question.get()
        self.calls.append(
            {
                "question_id": tag.question_id if tag else None,
                "model": kwargs.get("model"),
                "kwargs": plain({key: value for key, value in kwargs.items() if key != "model"}),
                "messages": digest(copy.deepcopy(messages)),
            }
        )
        return await self.inner(messages, **kwargs)


class ParityOffTests(OfflineTestCase):
    maxDiff = None

    def setUp(self):
        super().setUp()
        import main

        self.main = main
        real_now = main._utc_now
        main._utc_now = lambda: NOW
        self.addCleanup(setattr, main, "_utc_now", real_now)
        self.models.cost_by_model = dict(TYPICAL_COSTS)
        self.recorder = _Recorder(general_llm.acompletion)
        general_llm.acompletion = self.recorder.acompletion  # type: ignore[assignment]

    # ------------------------------------------------------------ what a run did

    def _posts(self) -> list[dict[str, Any]]:
        out = []
        for url, body in self.metaculus.posts:
            if url.endswith("/comments/create/"):
                kept = {key: value for key, value in body.items() if key != "text"}
                out.append({"url": url, "body": plain(kept), "text": digest(body.get("text") or "")})
            else:
                out.append({"url": url, "body": plain(body)})
        return out

    def _files(self) -> dict[str, Any]:
        """Every file the run left under forecasts/: JSON lines in full, sealed lines as their opened records."""
        found: dict[str, Any] = {}
        for path in sorted(Path("forecasts").rglob("*")):
            if not path.is_file():
                continue
            name = steady(path.as_posix())
            if name in ("forecasts/ledger.jsonl", "forecasts/sealed_boxes.jsonl"):
                continue
            if path.suffix == ".jsonl":
                found[name] = [plain(line) for line in self.read_jsonl(path)]
            else:
                # A full report or a log: its name only (it repeats the above in prose).
                found[name] = "present"
        if Path("forecasts/ledger.jsonl").exists():
            found["forecasts/ledger.jsonl (opened)"] = [plain(record) for record in self.sealed_records()]
        return found

    def capture(self, run: Callable[[], Any]) -> dict[str, Any]:
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            run()
        return {
            "model_calls": self.recorder.calls,
            "metaculus_gets": [{"url": url, "params": plain(params)} for url, params in self.metaculus.gets],
            "metaculus_posts": self._posts(),
            "files": self._files(),
            "console": [steady(line) for line in console.getvalue().splitlines()],
        }

    @staticmethod
    def by_question(captured: dict[str, Any]) -> dict[str, Any]:
        """The same, with the model calls and posts in each question's own order, whatever ran beside it."""
        calls: dict[str, list] = {}
        for call in captured["model_calls"]:
            calls.setdefault(str(call["question_id"]), []).append(call)
        posts: dict[str, list] = {}
        for post in captured["metaculus_posts"]:
            body = post["body"][0] if isinstance(post["body"], list) else post["body"]
            posts.setdefault(str(body.get("question", body.get("on_post"))), []).append(post)
        files = {}
        for name, lines in captured["files"].items():
            if isinstance(lines, list):
                lines = sorted(lines, key=lambda line: json.dumps(line, sort_keys=True))
            files[name] = lines
        return {
            "model_calls": dict(sorted(calls.items())),
            "metaculus_gets": sorted(captured["metaculus_gets"], key=lambda get: json.dumps(get, sort_keys=True)),
            "metaculus_posts": dict(sorted(posts.items())),
            "files": files,
            "console": sorted(captured["console"]),
        }

    def check(self, name: str, captured: dict[str, Any]) -> None:
        captured = json.loads(json.dumps(captured, sort_keys=True, ensure_ascii=False))
        golden = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
        if RECORD:
            golden[name] = captured
            GOLDEN.write_text(
                json.dumps(golden, sort_keys=True, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
            return
        self.assertIn(name, golden, "No golden for this scenario: record it (see the top of this file)")
        for part in captured:
            self.assertEqual(captured[part], golden[name][part], f"{name}: {part} differs from today's bot")
        self.assertEqual(sorted(captured), sorted(golden[name]))

    # ------------------------------------------------------------ the scenarios

    def dry_run_one_question(self) -> dict[str, Any]:
        """Exactly the run of tests/test_cli_dry_run.py."""
        self.set_env(OPENROUTER_API_KEY="sk-or-synthetic-cli-key")
        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page
        return self.capture(
            lambda: self.main.run(
                [
                    "--mode", "test_questions", "--dry-run", "--max-questions", "1",
                    "--daily-cap-usd", "2.00", "--high-value-reserve-usd", "0",
                ]
            )
        )

    def dry_run_every_type(self) -> dict[str, Any]:
        # A test-questions run is a side run: its part of the cap is raised so every question starts.
        self.set_env(OPENROUTER_API_KEY="sk-or-synthetic-cli-key", GLASS_EARTH_SIDE_ALLOWANCE_USD="4.00")
        self.metaculus.posts_page = every_type_page("bot-testing-area")
        return self.capture(
            lambda: self.main.run(
                ["--mode", "test_questions", "--dry-run", "--daily-cap-usd", "9.00", "--high-value-reserve-usd", "0"]
            )
        )

    def live_run(self, **settings: str) -> dict[str, Any]:
        """A live tournament run as run_bot_on_tournament.yaml starts it: every repository variable unset."""
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-batch-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_DAILY_CAP_USD="",
            GLASS_EARTH_HIGH_VALUE_RESERVE_USD="",
            GLASS_EARTH_ENSEMBLE_SIZE="",
            GLASS_EARTH_HIGH_VALUE_MODEL="",
            GLASS_EARTH_MARKET_PULSE="",
            GLASS_EARTH_ALERTS="false",
            **settings,
        )
        self.metaculus.posts_page = every_type_page("fall-futureeval-2026", binaries=3)
        return self.capture(lambda: self.main.run([]))

    # ------------------------------------------------------------ the tests

    def test_parity_off_is_byte_for_byte_todays_bot_in_the_existing_dry_run(self):
        self.check("dry_run_one_question", self.dry_run_one_question())

    def test_parity_off_is_byte_for_byte_todays_bot_on_every_question_type(self):
        self.check("dry_run_every_type", self.dry_run_every_type())

    def test_parity_off_is_byte_for_byte_todays_bot_in_a_live_run(self):
        self.check("live_run", self.live_run())

    def test_parity_off_is_byte_for_byte_todays_bot_with_eight_questions_side_by_side(self):
        self.check("live_run_eight_at_once", self.by_question(self.live_run(GLASS_EARTH_PARALLEL_QUESTIONS="8")))

    def test_parity_set_to_false_is_off(self):
        if RECORD:
            self.skipTest("recording")
        self.set_env(GLASS_EARTH_PARITY="false")
        self.check("live_run", self.live_run())

    def test_parity_set_to_nothing_is_off(self):
        # GitHub passes an unset repository variable as an empty string.
        if RECORD:
            self.skipTest("recording")
        self.set_env(GLASS_EARTH_PARITY="")
        self.check("live_run", self.live_run())
