"""
Shared fakes for the offline tests. Nothing here touches the network, reads
.env, or spends money:
- every socket connection is refused;
- litellm's acompletion is replaced by SyntheticModels, which writes canned,
  SYNTHETIC answers and token counts;
- requests.get / requests.post (the Metaculus client) are replaced by
  FakeMetaculus, which serves SYNTHETIC fixtures and records what was posted;
- credit.fetch_key_info (OpenRouter's key check) is replaced by
  FakeOpenRouterKey, which serves a SYNTHETIC report or fails;
- a publishing bot seals the ledger with FAKE_LEDGER_KEY, a SYNTHETIC key,
  and a real GLASS_EARTH_LEDGER_KEY in the environment is never seen.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import re
import socket
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Before anything imports main.py or litellm: never read a real .env.
os.environ["GLASS_EARTH_SKIP_DOTENV"] = "1"
os.environ["LITELLM_MODE"] = "PRODUCTION"
# litellm otherwise downloads its model price list when imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
for _name in (
    "METACULUS_TOKEN",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_ACTIONS",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_SHA",
    "GITHUB_SERVER_URL",
    "GITHUB_REPOSITORY",
    "GITHUB_RUN_ID",
    "GLASS_EARTH_DAILY_CAP_USD",
    "GLASS_EARTH_DAILY_CAP_UNTIL_UTC",
    "GLASS_EARTH_HIGH_VALUE_RESERVE_USD",
    "GLASS_EARTH_SIDE_ALLOWANCE_USD",
    "GLASS_EARTH_QUESTION_RESERVATION_USD",
    "GLASS_EARTH_MARKET_PULSE",
    "GLASS_EARTH_ENSEMBLE_SIZE",
    "GLASS_EARTH_HIGH_VALUE_MODEL",
    "GLASS_EARTH_LEDGER_KEY",
    "GLASS_EARTH_ALERTS",
    "GLASS_EARTH_SEASON_TOURNAMENT",
    "GLASS_EARTH_MINIBENCH_TOURNAMENT",
    "GLASS_EARTH_MARKET_PULSE_TOURNAMENT",
    "GLASS_EARTH_PRIZE_VALUES",
    "GLASS_EARTH_RUN_BUDGET_MINUTES",
    "GLASS_EARTH_FALLBACK_FORECASTER",
    "GLASS_EARTH_DEGRADE_BEFORE_SKIP",
    "GLASS_EARTH_READ_BACK",
    "GLASS_EARTH_MINIBENCH_FULL_VALUE",
    "GLASS_EARTH_PARALLEL_QUESTIONS",
    "GLASS_EARTH_MAX_FAILED_RUNS",
    "GLASS_EARTH_SECOND_LAB",
    "GLASS_EARTH_CODE_READER",
    "GLASS_EARTH_P2_NUMERIC",
    "GLASS_EARTH_P2_EVEN_FLOOR",
    "GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD",
    "GLASS_EARTH_PARITY",
    "GLASS_EARTH_PARITY_MODEL",
    "GLASS_EARTH_PARITY_MAX_USD",
    "GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD",
    "GLASS_EARTH_PARITY_NUMERIC",
    "GLASS_EARTH_PARITY_DRAWS",
    "GLASS_EARTH_PARITY_OLD_FORECAST",
    "GLASS_EARTH_ASKNEWS",
    "GLASS_EARTH_ASKNEWS_USD_PER_CALL",
    "ASKNEWS_API_KEY",
    "ASKNEWS_CLIENT_ID",
    "ASKNEWS_SECRET",
):
    os.environ.pop(_name, None)


_real_connect = socket.socket.connect


def _is_loopback(address: Any) -> bool:
    host = address[0] if isinstance(address, tuple) and address else address
    return host in ("127.0.0.1", "::1", "localhost")


def _connect_loopback_only(self: socket.socket, address: Any) -> Any:
    # asyncio on Windows connects a socket pair over loopback; nothing else.
    if not _is_loopback(address):
        raise AssertionError(f"The offline tests must not open network connections ({address})")
    return _real_connect(self, address)


def _refuse_network(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("The offline tests must not open network connections")


socket.socket.connect = _connect_loopback_only  # type: ignore[assignment]
socket.create_connection = _refuse_network  # type: ignore[assignment]

import requests  # noqa: E402
from litellm import ModelResponse  # noqa: E402
from litellm.types.utils import Choices, Message, Usage  # noqa: E402

import forecasting_tools.ai_models.general_llm as general_llm  # noqa: E402
from forecasting_tools import MetaculusClient  # noqa: E402

import credit  # noqa: E402
from spend import current_question  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE_TOKEN = "synthetic-test-token-not-real"
# SYNTHETIC ledger key: 32 readable bytes, never a real key.
FAKE_LEDGER_KEY = b"SYNTHETIC-ledger-key-for-tests!!"
FAKE_LEDGER_KEY_TEXT = base64.urlsafe_b64encode(FAKE_LEDGER_KEY).decode("ascii")

MetaculusClient._sleep_between_requests = lambda self: None  # type: ignore[assignment]


class FakeOpenRouterKey:
    """
    Replaces credit.fetch_key_info, OpenRouter's key check. It records each
    key it is given. With no report set, it fails as an unreachable endpoint
    would, so the run sees its credit as Unknown.
    """

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.report: dict[str, Any] | None = None

    def __call__(self, api_key: str) -> dict[str, Any]:
        self.keys.append(api_key)
        if self.report is None:
            raise ConnectionRefusedError("SYNTHETIC: the offline tests have no network")
        return copy.deepcopy(self.report)


# Kept for the one test that checks the real request, with urlopen replaced.
REAL_FETCH_KEY_INFO = credit.fetch_key_info
# No test can reach the real key check, even outside OfflineTestCase.
credit.fetch_key_info = FakeOpenRouterKey()  # type: ignore[assignment]


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def prompt_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


def _between(text: str, start: str, end: str) -> str:
    i = text.find(start)
    j = text.find(end, i + len(start))
    return text[i + len(start) : j] if i >= 0 and j >= 0 else text


class SyntheticModels:
    """
    Replaces litellm.acompletion. Answers by role, read from the prompt:
    research, summary, forecast or parsing. Forecast answers come from
    `forecast_answer(model, prompt, call_number)`, a function each test can
    replace. Every answer is SYNTHETIC. Each call yields to the event loop
    first, as a real call would, so calls running at the same time interleave.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.forecast_calls: list[dict[str, Any]] = []
        self.forecast_answer: Callable[[str, str, int], str] = self.default_forecast_answer
        self.report_cost = True
        # A test may set the SYNTHETIC cost each model reports, in US dollars
        # as a string, instead of the default of US$0.001 per 1,000 tokens.
        self.cost_by_model: dict[str, str] = {}
        self.fail_models: set[str] = set()
        # What the research model answers; a test may replace it.
        self.research_answer = "SYNTHETIC research: nothing decisive has happened yet."
        # Errors the next calls raise, one each, whatever their model (L4).
        self.raise_next: list[BaseException] = []

    # Synthetic token counts: 1 token per 4 characters, at least 10.
    @staticmethod
    def tokens(text: str) -> int:
        return max(10, len(text) // 4)

    @staticmethod
    def default_forecast_answer(model: str, prompt: str, n: int) -> str:
        head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
        if "Percentile 10" in prompt:
            low, high = SyntheticModels.bounds_in(prompt)
            span = high - low
            shift = (n % 3) * 0.02 * span
            points = [0.15, 0.25, 0.42, 0.58, 0.75, 0.85]
            values = [round(low + p * span + shift, 6) for p in points]
            return head + "\n".join(
                f"Percentile {pct}: {value}" for pct, value in zip([10, 20, 40, 60, 80, 90], values)
            )
        if "Option_A" in prompt:
            options = re.findall(r"'([^']+)'", _between(prompt, "The options are: [", "]"))
            shares = [[50, 30, 20], [60, 30, 10], [40, 40, 20]][n % 3]
            return head + "\n".join(f"{o}: {p}%" for o, p in zip(options, shares))
        return head + f"Probability: {[30, 35, 42][n % 3]}%"

    @staticmethod
    def bounds_in(prompt: str) -> tuple[float, float]:
        lower = re.search(r"likely not lower than ([0-9.]+)|can not be lower than ([0-9.]+)", prompt)
        upper = re.search(r"likely not higher than ([0-9.]+)|can not be higher than ([0-9.]+)", prompt)
        low = float(next(g for g in lower.groups() if g)) if lower else 0.0
        high = float(next(g for g in upper.groups() if g)) if upper else 100.0
        return low, high

    @staticmethod
    def parse_answer(prompt: str) -> str:
        text = _between(prompt, "START TEXT <><><><><><><><><><><>", "<><><><><><><><><><><> END TEXT")
        if "BinaryPrediction" in prompt:
            found = re.findall(r"Probability: (\d+(?:\.\d+)?)%", text)
            if not found:
                return "<<REQUESTED TYPE WAS NOT FOUND IN TEXT>>"
            return json.dumps({"prediction_in_decimal": float(found[-1]) / 100})
        if "PredictedOptionList" in prompt:
            options = re.findall(r"^([^:\n]+): (\d+(?:\.\d+)?)%$", text, flags=re.M)
            return json.dumps(
                {
                    "predicted_options": [
                        {"option_name": name.strip(), "probability": float(p) / 100}
                        for name, p in options
                        if not name.startswith(("Reference", "Current"))
                    ]
                }
            )
        found = re.findall(r"Percentile (\d+): (-?\d+(?:\.\d+)?)", text)
        return json.dumps([{"percentile": int(p) / 100, "value": float(v)} for p, v in found])

    async def acompletion(self, messages: list[dict[str, Any]], **kwargs: Any) -> ModelResponse:
        model = kwargs["model"]
        prompt = prompt_text(messages)
        tag = current_question.get()
        record = {
            "model": model,
            "prompt": prompt,
            "max_tokens": kwargs.get("max_tokens"),
            "question_id": tag.question_id if tag else None,
        }
        self.calls.append(record)
        await asyncio.sleep(0)
        if model in self.fail_models:
            raise RuntimeError("SYNTHETIC model failure")
        if self.raise_next:
            raise self.raise_next.pop(0)
        if "You are an assistant to a superforecaster" in prompt:
            answer = self.research_answer
        elif "Please summarize the following research" in prompt:
            answer = "SYNTHETIC research summary."
        elif "You are a data analyst helping to convert text into structured data" in prompt:
            answer = self.parse_answer(prompt)
        elif "You are a professional forecaster" in prompt:
            self.forecast_calls.append(record)
            answer = self.forecast_answer(model, prompt, len(self.forecast_calls) - 1)
        else:
            raise AssertionError(f"Unexpected prompt to {model}: {prompt[:200]}")
        prompt_tokens = self.tokens(prompt)
        completion_tokens = self.tokens(answer)
        response = ModelResponse(
            id="synthetic",
            model=model,
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content=answer, role="assistant"),
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
        if self.report_cost:
            # SYNTHETIC reported cost: US$0.001 per 1,000 tokens, unless the
            # test set one for this model. litellm carries it as a float.
            if model in self.cost_by_model:
                cost = float(self.cost_by_model[model])
            else:
                cost = (prompt_tokens + completion_tokens) / 1_000_000
            response._hidden_params = {
                "additional_headers": {"llm_provider-x-litellm-response-cost": cost}
            }
        else:
            response._hidden_params = {}
        return response


# SYNTHETIC: our own user ID, and an account detail that must never be kept or shown.
OWN_ID = 4242
ACCOUNT_DETAIL = "synthetic-account@example.invalid"


class FakeMetaculus:
    """Replaces requests.get / requests.post for the Metaculus client."""

    def __init__(self, posts_page: dict[str, Any] | None = None) -> None:
        self.posts_page = posts_page or {"next": None, "previous": None, "results": []}
        self.gets: list[tuple[str, Any]] = []
        self.posts: list[tuple[str, Any]] = []
        # Comments (tests/test_comments.py): how many of the next comment
        # posts are refused, and with which status (4xx other than 429 is
        # not retried by the library, so no test waits).
        self.fail_comment_posts = 0
        self.refuse_comments_on: set[int] = set()
        self.comment_posts_refused = 0
        self.comment_fail_status = 403
        self.comments_accepted: list[dict[str, Any]] = []
        # Read-back: whether a post shows our accepted forecast, and what the
        # comments listing answers (None: the comments accepted so far).
        self.show_my_forecasts = False
        self.comments_listing: Any = None
        self.fail_read_back_status: int | None = None
        self.own_user: Any = {"id": OWN_ID, "username": "SYNTHETIC-bot", "email": ACCOUNT_DETAIL}
        self.own_user_status = 200

    @staticmethod
    def _response(payload: Any, status: int = 200) -> requests.Response:
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(payload).encode("utf-8")
        return response

    def get(self, url: str, params: Any = None, **kwargs: Any) -> requests.Response:
        self.gets.append((url, params))
        headers = (kwargs.get("headers") or {})
        assert headers.get("Authorization") == f"Token {FAKE_TOKEN}"
        if url.endswith("/posts/"):
            return self._response(copy.deepcopy(self.posts_page))
        if url.endswith("/users/me/"):
            return self._response(self.own_user, self.own_user_status)
        if url.endswith("/comments/"):
            if (params or {}).get("author") != OWN_ID:
                # As the live site answers a listing that does not name our own user ID.
                return self._response({"detail": "SYNTHETIC: this listing requires author="}, 403)
            if self.fail_read_back_status is not None:
                return self._response({"detail": "SYNTHETIC refusal"}, self.fail_read_back_status)
            if self.comments_listing is not None:
                return self._response(copy.deepcopy(self.comments_listing))
            on_post = (params or {}).get("post")
            return self._response(
                {"results": [c for c in self.comments_accepted if c["on_post"] == on_post]}
            )
        match = re.search(r"/posts/(\d+)/$", url)
        if match:
            for post in self.posts_page["results"]:
                if post["id"] == int(match.group(1)):
                    shown = copy.deepcopy(post)
                    if self.show_my_forecasts and isinstance(shown.get("question"), dict):
                        shown["question"]["my_forecasts"] = self._my_forecasts(shown["question"]["id"])
                    return self._response(shown)
            return self._response({"detail": "not found"}, 404)
        raise AssertionError(f"Unexpected GET {url}")

    def _my_forecasts(self, question_id: int) -> dict[str, Any]:
        """Our latest accepted forecast on a binary question, as a post shows it."""
        latest = None
        for forecast in self.forecasts():
            if forecast.get("question") == question_id and "probability_yes" in forecast:
                yes = forecast["probability_yes"]
                latest = {"forecast_values": [1 - yes, yes]}
        return {"latest": latest, "history": []}

    def post(self, url: str, json: Any = None, **kwargs: Any) -> requests.Response:
        if url.endswith("/comments/create/"):
            if self.fail_comment_posts > 0 or json.get("on_post") in self.refuse_comments_on:
                self.fail_comment_posts = max(0, self.fail_comment_posts - 1)
                self.comment_posts_refused += 1
                return self._response({"detail": "SYNTHETIC refusal"}, self.comment_fail_status)
            self.comments_accepted.append(dict(json))
        self.posts.append((url, json))
        return self._response({}, 201)

    def forecasts(self) -> list[dict[str, Any]]:
        return [body[0] for url, body in self.posts if url.endswith("/questions/forecast/")]

    def comments(self) -> list[dict[str, Any]]:
        return [body for url, body in self.posts if url.endswith("/comments/create/")]


class OfflineTestCase(unittest.TestCase):
    """Runs each test in its own empty folder with fakes installed."""

    def setUp(self) -> None:
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        os.environ["METACULUS_TOKEN"] = FAKE_TOKEN
        # Degrade before skip is left at its default (on), as in production.
        # The cap tests still meet the skip itself: their questions stay
        # open for years, and the cheaper path is only for a question that
        # would close before the cap resets (tests/test_degrade.py).
        os.environ.pop("GLASS_EARTH_DEGRADE_BEFORE_SKIP", None)
        self.models = SyntheticModels()
        self._real_acompletion = general_llm.acompletion
        general_llm.acompletion = self.models.acompletion  # type: ignore[assignment]
        self.metaculus = FakeMetaculus()
        self._real_get, self._real_post = requests.get, requests.post
        requests.get = self.metaculus.get  # type: ignore[assignment]
        requests.post = self.metaculus.post  # type: ignore[assignment]
        self.openrouter_key = FakeOpenRouterKey()
        self._previous_fetch_key_info = credit.fetch_key_info
        credit.fetch_key_info = self.openrouter_key  # type: ignore[assignment]

    def tearDown(self) -> None:
        general_llm.acompletion = self._real_acompletion  # type: ignore[assignment]
        requests.get, requests.post = self._real_get, self._real_post  # type: ignore[assignment]
        credit.fetch_key_info = self._previous_fetch_key_info  # type: ignore[assignment]
        os.environ.pop("METACULUS_TOKEN", None)
        os.environ.pop("GLASS_EARTH_DEGRADE_BEFORE_SKIP", None)
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def make_meter(self, cap: str = "5.00", reserve: str = "2.00", **kwargs: Any):
        from spend import SpendMeter

        return SpendMeter(
            cap=Decimal(cap),
            reserve=Decimal(reserve),
            log_path=Path("forecasts/spend.jsonl"),
            read_paths=[Path("forecasts/spend.jsonl")],
            run_mode=kwargs.pop("run_mode", "offline-test"),
            dry_run=kwargs.pop("dry_run", False),
            **kwargs,
        )

    def make_bot(
        self,
        *,
        publish: bool,
        skip: bool = True,
        meter=None,
        run_mode: str = "offline-test",
        ensemble_size: int | None = None,
        high_value_model: bool | None = None,
        question_reservation_usd: Decimal | None = None,
    ):
        """
        A bot as main.run builds it. The settings default to the environment;
        a publishing bot seals the ledger with FAKE_LEDGER_KEY.
        """
        import main

        return main.GlassEarthBot(
            run_mode=run_mode,
            spend_meter=meter or self.make_meter(run_mode=run_mode, dry_run=not publish),
            ensemble_size=ensemble_size,
            high_value_model=high_value_model,
            question_reservation_usd=question_reservation_usd,
            ledger_key=FAKE_LEDGER_KEY if publish else None,
            research_reports_per_question=1,
            publish_reports_to_metaculus=publish,
            skip_previously_forecasted_questions=skip,
            extra_metadata_in_explanation=True,
        )

    def set_env(self, **values: str) -> None:
        """Set environment variables for this test only."""
        for name, value in values.items():
            previous = os.environ.get(name)
            os.environ[name] = value
            if previous is None:
                self.addCleanup(os.environ.pop, name, None)
            else:
                self.addCleanup(os.environ.__setitem__, name, previous)

    @staticmethod
    def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
        p = Path(path)
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def sealed_records(
        self,
        ledger: str | Path = "forecasts/ledger.jsonl",
        boxes: str | Path = "forecasts/sealed_boxes.jsonl",
    ) -> list[dict[str, Any]]:
        """
        The record of each forecast line in the public ledger, in order, from
        its box. Every forecast line must be a sealed line with only its six
        fields, whose box opens with FAKE_LEDGER_KEY and matches it.
        """
        from sealed_ledger import SEALED_LINE_FIELDS, check_record_matches, is_reveal_line, open_box

        box_for = {line["seal_sha256"]: line["box"] for line in self.read_jsonl(boxes)}
        records = []
        for line in self.read_jsonl(ledger):
            if is_reveal_line(line):
                continue
            self.assertEqual(tuple(line), SEALED_LINE_FIELDS)
            record = open_box(line["seal_sha256"], box_for[line["seal_sha256"]], FAKE_LEDGER_KEY)
            check_record_matches(line, record)
            records.append(record)
        return records
