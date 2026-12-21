"""
Parity measurement 2. (rule) Alex's ruling 7 of 21 Dec 2026: "Yes: a second
paid measurement once 4 to 6 are built, at most 20 draws and 5 USD, the same
fixtures, nothing posted. Report the cost per draw, how many hit the limit,
and the cost of a 60-question day at 3 draws and at 5." It measures what
parity's draws cost, how many end at their token limit and how long they
take, as his rulings 4 to 6 of that day built them. It keeps no forecast
value. scripts/parity_measure_report.py reads its result and prints what he
asked for.

The first measurement (ruling 33, 20 Dec 2026) booked under the label
parity_measure (FIRST_LABEL): 20 draws and US$2.9721 (m), which is every
draw it was allowed. This one has limits of its own, so it books under a
label of its own (LABEL), and the first one's lines count toward neither.

Each draw is parity's own draw (GlassEarthBot._parity_draw), as a live draw
makes it, and nothing of its request is set in this script: the parity
model, its reasoning effort (parity.DRAW_EFFORT), its token limit
(main.PARITY_DRAW_MAX_TOKENS), the 300 s timeout, the one try, the parsing
and the drop of a reply that ends at its limit or holds no answer text
(ruling 5) are the bot's own, in the bot this script builds. Each draw runs
in its own task. Every call goes through MeteredLlm into a spend log, as the
bot books, with run_mode LABEL, purpose parity_forecaster and dry_run true.
parity.read_history leaves dry-run lines out, so these never count as a
forecast day. The draws are made one at a time and not through
parity.run_draws, so neither a question's cap nor the failed draws' quarter
(ruling 8) ends a measurement: its own limits do.

The questions are saved fixtures of this repository, none under forecasts/:
binary 990001 (tests/fixtures/shadow/smoke_cards.json), binary 6001 (post
601) and multiple choice 6002 (post 602, tests/fixtures/shadow/). All three
are made up: no resolved question with saved research exists outside
forecasts/. No research is saved with them, so each prompt's research part
is empty, and a prompt is shorter than a live one (it holds no research
report). The draws take turns: 990001, 6002, 6001, 6002, and so on, so
about half are each type however early the run stops (20 draws: 10 binary,
10 multiple choice).

Hard limits, in code (rule):
- at most MAX_DRAWS draws to the parity model and MAX_USD booked, counted
  over every run booked under LABEL in the spend log. A paid run books in
  one log only, forecasts/dry_run/spend.jsonl, where a local bot run books
  and which git ignores, in the main checkout of this clone, whichever of
  its worktrees the run starts from (paid_spend_log). A paid run given any
  other --spend-log is refused before any call, and so is a run on fakes
  given that one;
- no draw starts unless what is booked under LABEL, the worst cases of the
  calls in flight and that draw's own worst case (the bot's own worst case
  for a forecast and its parsing) stay within the limit: the run stops
  there (stop_before);
- the meter refuses any call that could take what is booked under LABEL,
  with what is in flight, past the limit (MeasureMeter). Its daily cap is the
  limit too, and it counts every line of the UTC day in that log. The
  measurement's stop for a model that is down: the draws are rested when
  their last call failed and failed calls have booked 25% of that cap
  (spend.FAILED_CALL_SHARE, SpendMeter.rest_state_by_share), and a rest
  stops the run. A reply dropped at its limit is an answered call and never
  counts there.

Without --paid every model is a fake (tests/support.py: no network, no
money) and the spend log goes beside --out. With --paid the calls are real:
that run needs Alex's named yes. The key: the bot reads OPENROUTER_API_KEY
from the environment, filled from the .env of its own checkout by main.py.
This script takes that file as --env-file and reads only OPENROUTER_API_KEY
from it (dotenv_values); it loads no other name, and never prints, logs or
writes the key. Nothing is posted: the bot's Metaculus client is NoMetaculus,
whose every use raises, and any lookup of a Metaculus host raises.

From the top folder of this checkout, on fakes:

    <bot venv python> scripts\\parity_measure.py --out <folder>\\fake.json

Paid, with Alex's yes only:

    <bot venv python> scripts\\parity_measure.py --paid --env-file <bot checkout>\\.env
        --out <folder>\\parity_measure_2.json

Then, for either:

    <bot venv python> scripts\\parity_measure_report.py <that JSON>

The JSON in --out is written again after every draw. Per draw: the
fixture's question ID (fixture_id), its type, ok, failed or refused, the
failure kind (timeout, length, unparsed, api_error, other), why the reply
ended (finish_reason), whether it ended at its token limit (at_limit) and
whether the bot dropped it for that (dropped), tokens in, out and for
reasoning when reported, what was booked in US$, and seconds. Never a
forecast value. Then totals and the failure rate. With each fixture: the
worst cases the bot's gate would use for one of its draws and for today's
single forecast, which the report needs. Exit code 0: every planned draw
was made. 1: a limit, a refusal, an error or an interruption stopped the
run early. 2: refused to start; nothing was called.
"""

from __future__ import annotations

import os

# Set before anything imports litellm (main, spend, forecasting_tools). In
# its default mode litellm loads a .env file from the folders above its own,
# and for the bot's venv that is the bot checkout's .env, every name in it.
# In production mode it loads none. main.py skips its own load_dotenv, and
# litellm keeps its local price list (no fetch from the network).
os.environ["LITELLM_MODE"] = "PRODUCTION"
os.environ["GLASS_EARTH_SKIP_DOTENV"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import argparse  # noqa: E402
import asyncio  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from contextvars import ContextVar  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from decimal import Decimal, InvalidOperation  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dotenv  # noqa: E402

import main as bot_main  # noqa: E402  Before forecasting_tools: it quiets the libraries first.

import httpx  # noqa: E402
import litellm  # noqa: E402
import openai  # noqa: E402
from forecasting_tools import BinaryQuestion, MetaculusQuestion, MultipleChoiceQuestion  # noqa: E402
from forecasting_tools.ai_models import general_llm  # noqa: E402

import parity  # noqa: E402
import spend  # noqa: E402
from alerts import AlertBook  # noqa: E402
from metered_llm import CutOffAtLimit, NoAnswerText, ended_at_limit, is_empty_answer  # noqa: E402
from spend import (  # noqa: E402
    ZERO,
    ModelRested,
    SpendCapReached,
    SpendMeter,
    current_question,
    money_display,
    money_text,
    price_key,
    to_decimal,
)

# The label on every spend line of this measurement (its run_mode), and what
# its limits are counted over.
LABEL = "parity_measure_2"
# The first measurement's label (20 Dec 2026). Its lines stay where they are
# and count toward neither limit of this one.
FIRST_LABEL = "parity_measure"
# (rule) "at most 20 draws and 5 USD" (ruling 7 of 21 Dec 2026).
MAX_DRAWS = 20
MAX_USD = Decimal("5.00")
KEY_NAME = "OPENROUTER_API_KEY"

FIXTURES = ROOT / "tests" / "fixtures" / "shadow"
CARDS_FIXTURE = FIXTURES / "smoke_cards.json"
BINARY_FIXTURE = FIXTURES / "post_binary.json"
CHOICE_FIXTURE = FIXTURES / "post_multiple_choice.json"
# The questions in the order their draws take turns.
TURNS = (990001, 6002, 6001, 6002)
TYPES = ("binary", "multiple_choice")
RESEARCH = ""
RESEARCH_NOTE = (
    "none: no saved research exists outside forecasts/ for these fixtures, "
    "so each prompt's research part is empty"
)
FAILURE_KINDS = ("timeout", "length", "unparsed", "api_error", "other")
TIMEOUTS = (TimeoutError, openai.APITimeoutError, httpx.TimeoutException)
API_ERRORS = (openai.APIError, httpx.HTTPError, ConnectionError)
WITHHELD = "[key withheld]"


class StartRefused(Exception):
    """A reason not to start. Nothing has been called."""


class MetaculusRefused(RuntimeError):
    """The measurement reads nothing from Metaculus and posts nothing to it."""


class MeasurementLimitReached(SpendCapReached):
    """
    A call refused because what is booked under LABEL in the spend log, every
    run and every day, with what is in flight, could pass the limit.
    """


class NoMetaculus:
    """Stands where the bot's Metaculus client goes: every use of it raises."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        raise MetaculusRefused(f"The parity measurement makes no Metaculus call ({name})")


# ------------------------------------------------------------------ the spend log


@dataclass(frozen=True)
class LabelTotals:
    """What the spend log holds under LABEL, over every run and every day."""

    draws: int
    booked: Decimal
    unreadable: int


def read_lines(path: Path, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    """(the readable lines of a spend log from a byte offset on, how many could not be read)."""
    if not path.exists():
        return [], 0
    with open(path, "rb") as file:
        file.seek(offset)
        text = file.read().decode("utf-8", errors="replace")
    lines: list[dict[str, Any]] = []
    unreadable = 0
    for raw in text.splitlines():
        if not raw.strip():
            continue
        try:
            line = json.loads(raw)
        except json.JSONDecodeError:
            unreadable += 1
            continue
        if isinstance(line, dict):
            lines.append(line)
        else:
            unreadable += 1
    return lines, unreadable


def label_totals(path: Path, draw_model_key: str) -> LabelTotals:
    """
    Draws (calls to the parity model for parity_forecaster, whatever their
    outcome) and money booked under LABEL. A line that cannot be read, or a
    LABEL line whose money cannot be read, is counted as unreadable: the
    caller then stops.
    """
    lines, unreadable = read_lines(path)
    draws = 0
    booked = ZERO
    for line in lines:
        if line.get("run_mode") != LABEL or line.get("event") != "model_call":
            continue
        try:
            amount = to_decimal(line.get("cap_basis_usd"))
        except (TypeError, ValueError, ArithmeticError):
            unreadable += 1
            continue
        if not amount.is_finite() or amount < ZERO:
            unreadable += 1
            continue
        booked += amount
        if line.get("model") == draw_model_key and line.get("purpose") == parity.FORECASTER_PURPOSE:
            draws += 1
    return LabelTotals(draws=draws, booked=booked, unreadable=unreadable)


class MeasureMeter(SpendMeter):
    """
    The bot's meter with the measurement's limit as its daily cap, which also
    refuses any call that could take what is booked under LABEL in its log,
    every run and every day, with what is in flight, past that limit.
    """

    def __init__(
        self,
        *,
        limit: Decimal,
        log_path: Path,
        draw_model_key: str,
        clock: Callable[[], datetime],
    ) -> None:
        self.limit = limit
        self.draw_model_key = draw_model_key
        super().__init__(
            cap=limit,
            reserve=ZERO,
            log_path=log_path,
            read_paths=[log_path],
            run_mode=LABEL,
            dry_run=True,
            clock=clock,
        )

    def rest_state(self, model: str, purpose: str | None = None) -> str | None:
        """
        The rest by the meter's two shares for the draws as well. The live
        bot no longer rests a draw's model (ruling 8 of 21 Dec 2026: there
        the failed draws' quarter stops parity for the day). The
        measurement keeps this as its stop for a model that is down: calls
        that fail and book a quarter of its limit rest the draws, and the
        run stops. A draw that is dropped books answered calls, so it never
        counts here: the measurement goes on counting those.
        """
        return self.rest_state_by_share(model, purpose)

    def _ensure_affordable(self, amount: Decimal, model: str, purpose: str) -> Decimal:
        allowance = super()._ensure_affordable(amount, model, purpose)
        totals = label_totals(self.log_path, self.draw_model_key)
        if totals.unreadable or totals.booked + self.in_flight + amount > self.limit:
            self._record_refusal(amount, model, purpose)
            why = (
                "the spend log has a line that cannot be read"
                if totals.unreadable
                else f"US${money_display(totals.booked)} is booked under {LABEL}"
            )
            raise MeasurementLimitReached(
                f"Refused a {purpose} call to {price_key(model)}: it could cost up to "
                f"US${money_display(amount)}, and {why}; the limit is US${money_display(self.limit)}."
            )
        return allowance


# ------------------------------------------------------------------ the questions


@dataclass(frozen=True)
class Input:
    question: MetaculusQuestion
    kind: str
    fixture: Path


def load_inputs() -> dict[int, Input]:
    """The three fixture questions by question ID. Nothing here comes from under forecasts/."""
    cards = json.loads(CARDS_FIXTURE.read_text(encoding="utf-8"))["cards"]
    card = next(card for card in cards if card.get("id_of_question") == 990001)
    if card.get("class") != BinaryQuestion.__name__:
        raise ValueError("Fixture 990001 is no longer a binary question")
    values = {key: value for key, value in card.items() if key != "class"}
    values["api_json"] = {}
    inputs = {
        990001: Input(BinaryQuestion.model_validate(values), "binary", CARDS_FIXTURE),
        6001: Input(
            BinaryQuestion.from_metaculus_api_json(json.loads(BINARY_FIXTURE.read_text(encoding="utf-8"))),
            "binary",
            BINARY_FIXTURE,
        ),
        6002: Input(
            MultipleChoiceQuestion.from_metaculus_api_json(json.loads(CHOICE_FIXTURE.read_text(encoding="utf-8"))),
            "multiple_choice",
            CHOICE_FIXTURE,
        ),
    }
    for question_id, item in inputs.items():
        if item.question.id_of_question != question_id:
            raise ValueError(f"Fixture {item.fixture.name} no longer holds question {question_id}")
        if "forecasts" in item.fixture.relative_to(ROOT).parts:
            raise ValueError("The measurement takes no input from under forecasts/")
        if not parity.takes_parity(item.question):
            raise ValueError(f"Question {question_id} is not a type parity forecasts")
    return inputs


def schedule(draws: int) -> list[int]:
    """The question ID of each draw, in order: they take turns (TURNS)."""
    return [TURNS[number % len(TURNS)] for number in range(draws)]


# ------------------------------------------------------------------ the bot


def build_bot(meter: SpendMeter, clock: Callable[[], datetime], alerts_path: Path) -> bot_main.GlassEarthBot:
    """
    The bot with parity on at its default model and effort, every other
    setting given here rather than read from the environment, posting
    nothing and holding no Metaculus client.
    """
    bot = bot_main.GlassEarthBot(
        run_mode=LABEL,
        spend_meter=meter,
        ensemble_size=1,
        high_value_model=False,
        question_reservation_usd=spend.QUESTION_RESERVATION_USD,
        ledger_key=None,
        alerts=AlertBook(
            path=alerts_path, run_mode=LABEL, dry_run=True, github_actions=False, enabled=True, clock=clock
        ),
        run_budget=None,
        fallback_forecaster=None,
        degrade_before_skip=False,
        read_back=False,
        second_lab=False,
        connection_retry=False,
        clock=clock,
        parallel_questions=1,
        max_failed_runs=None,
        parity_settings=parity.ParitySettings(on=True),
        asknews=None,
        metaculus_client=NoMetaculus(),
        research_reports_per_question=1,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
    )
    if not bot.parity.on or bot._parity_llm is None:
        raise RuntimeError("Parity did not come on for the measurement")
    return bot


def draw_worst_case(bot: bot_main.GlassEarthBot, question: MetaculusQuestion) -> Decimal:
    """
    One draw with its parsing at its worst case, as the bot counts one
    (GlassEarthBot._forecast_worst). It counts a full research report; the
    research here is empty, so it never counts less than the prompt holds.
    """
    return bot._forecast_worst(question, bot.parity.model, bot_main.PARITY_DRAW_MAX_TOKENS)


def single_worst_case(bot: bot_main.GlassEarthBot, question: MetaculusQuestion) -> Decimal:
    """
    Today's single forecast with its parsing at its worst case, as the bot
    counts it when it plans a question (GlassEarthBot._parity_plan_for): the
    default forecaster at today's token limit. No such call is made here;
    the report needs the figure for the room the gate keeps (ruling 6).
    """
    return bot._forecast_worst(question, bot_main.DEFAULT_FORECASTER, bot_main.FORECASTER_MAX_TOKENS)


def stop_before(totals: LabelTotals, in_flight: Decimal, worst: Decimal, limit: Decimal) -> str | None:
    """
    Why the next draw may not start, or None when it may. (rule) "at most 20
    draws and 5 USD": no draw starts once MAX_DRAWS are booked under LABEL,
    nor when what is booked under LABEL, the worst cases of the calls in
    flight and this draw's own worst case would pass the limit. A spend log
    with a line that cannot be read stops the run too: its count is unknown.
    """
    if totals.unreadable:
        return "unreadable spend log"
    if totals.draws >= MAX_DRAWS:
        return "draw limit"
    if totals.booked + in_flight + worst > limit:
        return "money limit"
    return None


# ------------------------------------------------------------------ watching the calls

# The calls of the draw running now: set in its task, so its parsing is seen too.
_calls: ContextVar[list[dict[str, Any]] | None] = ContextVar("parity_measure_calls", default=None)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def response_facts(response: Any, max_tokens: Any = None) -> dict[str, Any]:
    """
    What the measurement keeps of a reply: why it ended, whether that was at
    the request's token limit as the bot tells it (metered_llm.ended_at_limit),
    and its tokens. Never its text.
    """
    facts: dict[str, Any] = {
        "finish_reason": None,
        "at_limit": None,
        "input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "empty_answer": None,
    }
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        facts["at_limit"] = ended_at_limit(response, max_tokens)
    try:
        reason = response.choices[0].finish_reason
        facts["finish_reason"] = reason if isinstance(reason, str) else None
    except (AttributeError, IndexError, TypeError):
        pass
    usage = getattr(response, "usage", None)
    facts["input_tokens"] = _count(getattr(usage, "prompt_tokens", None))
    facts["output_tokens"] = _count(getattr(usage, "completion_tokens", None))
    details = getattr(usage, "completion_tokens_details", None)
    facts["reasoning_tokens"] = _count(getattr(details, "reasoning_tokens", None))
    facts["empty_answer"] = is_empty_answer(response)
    return facts


def observe(inner: Callable[..., Any], draw_model: str) -> Callable[..., Any]:
    """
    litellm's acompletion as the bot calls it, with a note of each call for
    the draw running: draw call or parsing, how it ended, its tokens and its
    seconds. The request is passed on as it is.
    """

    async def acompletion(*args: Any, **kwargs: Any) -> Any:
        calls = _calls.get()
        loop = asyncio.get_running_loop()
        record: dict[str, Any] = {
            "role": "draw" if kwargs.get("model") == draw_model else "parser",
            "error_type": None,
            "timeout": False,
            "finish_reason": None,
            "at_limit": None,
            "input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "empty_answer": None,
        }
        started = loop.time()
        try:
            response = await inner(*args, **kwargs)
        except BaseException as error:
            record["error_type"] = type(error).__name__
            record["timeout"] = bot_main._caused_by(error, TIMEOUTS)
            raise
        else:
            record.update(response_facts(response, kwargs.get("max_tokens")))
            return response
        finally:
            record["seconds"] = loop.time() - started
            if calls is not None:
                calls.append(record)

    return acompletion


def refusal_of(error: BaseException) -> str | None:
    """The limit that refused a call, or None when the error is something else."""
    if bot_main._caused_by(error, MeasurementLimitReached):
        return "measurement limit"
    return bot_main._meter_refusal(error)


def judge(error: BaseException | None, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """
    A draw's outcome from what it raised and its calls. Failure kinds:
    timeout and api_error at the draw call or the parsing, length (the draw
    call ended at its token limit: the bot drops such a draw whatever it
    wrote, ruling 5 of 21 Dec 2026), unparsed (an answer came back that
    could not be read, or a reply with no answer text), other (an error
    before any model call). at_limit is what the reply itself shows, dropped
    is what the bot did with it (CutOffAtLimit): since ruling 5 the two agree.
    """
    draw_calls = [call for call in calls if call["role"] == "draw"]
    call = draw_calls[0] if draw_calls else None
    row: dict[str, Any] = {
        "outcome": "ok",
        "failure": None,
        "stage": None,
        "error_type": None,
        "refused_by": None,
        "draw_call_made": call is not None,
        "finish_reason": call["finish_reason"] if call else None,
        "at_limit": call["at_limit"] if call else None,
        "dropped": error is not None and bot_main._caused_by(error, CutOffAtLimit),
        "empty_answer": call["empty_answer"] if call else None,
        "input_tokens": call["input_tokens"] if call else None,
        "output_tokens": call["output_tokens"] if call else None,
        "reasoning_tokens": call["reasoning_tokens"] if call else None,
        "parser_calls": sum(1 for item in calls if item["role"] == "parser"),
        "draw_call_seconds": round(call["seconds"], 3) if call else None,
    }
    if error is None:
        return row
    row["error_type"] = type(error).__name__
    refusal = refusal_of(error)
    if refusal is not None:
        row.update(outcome="refused", refused_by=refusal, stage="parser" if call else "draw")
        return row
    row["outcome"] = "failed"
    if call is None:
        row.update(failure="other", stage="before the call")
    elif call["error_type"] is not None:
        row.update(
            failure="timeout" if call["timeout"] else "api_error", stage="draw", error_type=call["error_type"]
        )
    elif call["finish_reason"] == "length" or bot_main._caused_by(error, CutOffAtLimit):
        row.update(failure="length", stage="draw")
    elif bot_main._caused_by(error, TIMEOUTS):
        row.update(failure="timeout", stage="parser")
    elif bot_main._caused_by(error, API_ERRORS):
        row.update(failure="api_error", stage="parser")
    else:
        no_answer = call["empty_answer"] or bot_main._caused_by(error, NoAnswerText)
        row.update(failure="unparsed", stage="draw" if no_answer else "parser")
    return row


# ------------------------------------------------------------------ guards


@contextlib.contextmanager
def key_from(env_file: Path) -> Iterator[str]:
    """
    OPENROUTER_API_KEY from the env file, put where litellm reads it for the
    run and taken away after. No other name in the file is loaded.
    """
    values = dotenv.dotenv_values(env_file)
    key = values.get(KEY_NAME)
    values.clear()
    if not isinstance(key, str) or not key.strip():
        raise StartRefused(f"{env_file} holds no {KEY_NAME}")
    before = os.environ.get(KEY_NAME)
    os.environ[KEY_NAME] = key
    try:
        yield key
    finally:
        if before is None:
            os.environ.pop(KEY_NAME, None)
        else:
            os.environ[KEY_NAME] = before


class _Withheld:
    """A console stream that never shows the key, whoever writes to it."""

    def __init__(self, stream: Any, secret: str) -> None:
        self._stream = stream
        self._secret = secret

    def write(self, text: Any) -> int:
        text = str(text)
        if self._secret and self._secret in text:
            text = text.replace(self._secret, WITHHELD)
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@contextlib.contextmanager
def withheld(secret: str) -> Iterator[None]:
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Withheld(out, secret), _Withheld(err, secret)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = out, err


@contextlib.contextmanager
def no_metaculus() -> Iterator[None]:
    """Any lookup of a Metaculus host raises, whichever library makes it."""
    real = socket.getaddrinfo

    def guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode("ascii", "replace") if isinstance(host, (bytes, bytearray)) else str(host or "")
        if "metaculus" in name.lower():
            raise MetaculusRefused("The parity measurement makes no Metaculus request")
        return real(host, *args, **kwargs)

    socket.getaddrinfo = guarded  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = real  # type: ignore[assignment]


@contextlib.contextmanager
def observed_models(inner: Callable[..., Any], draw_model: str) -> Iterator[None]:
    before = general_llm.acompletion
    general_llm.acompletion = observe(inner, draw_model)  # type: ignore[assignment]
    try:
        yield
    finally:
        general_llm.acompletion = before  # type: ignore[assignment]


@contextlib.contextmanager
def quiet_litellm() -> Iterator[None]:
    """No help text from litellm on an error: the console shows this script's lines."""
    before = litellm.suppress_debug_info
    litellm.suppress_debug_info = True
    try:
        yield
    finally:
        litellm.suppress_debug_info = before


def fake_models() -> Any:
    """The offline tests' fake models. Importing them blocks the network for this process."""
    tests = str(ROOT / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import support  # noqa: PLC0415

    return support.SyntheticModels()


# ------------------------------------------------------------------ the run


@dataclass(frozen=True)
class Settings:
    paid: bool
    env_file: Path | None
    out: Path
    spend_log: Path
    alerts: Path
    draws: int
    limit: Decimal


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parity measurement 2 (ruling 7 of 21 Dec 2026): parity's draws on saved fixtures, nothing posted."
    )
    parser.add_argument("--paid", action="store_true", help="real model calls; only with Alex's named yes")
    parser.add_argument("--env-file", type=Path, default=None, help=f"with --paid: the bot's .env; only {KEY_NAME} is read")
    parser.add_argument("--out", type=Path, required=True, help="the JSON result, a new file")
    parser.add_argument(
        "--spend-log",
        type=Path,
        default=None,
        help="on fakes: the spend log to book in and count from (default: a new file beside --out), never the paid one; "
        "a paid run books in forecasts/dry_run/spend.jsonl of the main checkout of this clone, and no other",
    )
    parser.add_argument("--draws", default=str(MAX_DRAWS), help=f"draws in this run, 1 to {MAX_DRAWS}")
    parser.add_argument("--max-usd", default=money_text(MAX_USD), help=f"the limit on all booked under {LABEL}, at most {MAX_USD}")
    return parser.parse_args(argv)


def paid_spend_log(root: Path = ROOT) -> Path:
    """
    The one spend log every paid run books in and counts its limits from:
    forecasts/dry_run/spend.jsonl, where a local bot run books, in the main
    checkout of the clone that holds root (the folder of its .git). The bot
    has a worktree for each branch, and a paid run from any of them books
    there, so the limits count every paid run from every checkout of this
    clone. check() refuses a paid run given any other log. A run from
    another clone would count its own log: make every paid run from one
    clone. StartRefused when git cannot say where that main checkout is.
    """
    # Settings that would point git at another repository than root's.
    env = {name: value for name, value in os.environ.items() if name not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=20, check=False, env=env,
        )
        found = done.stdout.strip() if done.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        found = ""
    common = (root / found).resolve() if found else None
    if common is None or common.name != ".git":
        raise StartRefused(
            f"git cannot say which checkout holds the .git of {root}, so the one spend log of paid runs is unknown"
        )
    return (common.parent / spend.spend_log_paths(github_actions=False)[0]).resolve()


def _same_path(first: Path, second: Path) -> bool:
    return os.path.normcase(str(first)) == os.path.normcase(str(second))


def check(args: argparse.Namespace) -> Settings:
    try:
        draws = int(args.draws)
    except ValueError:
        raise StartRefused(f"--draws must be a whole number from 1 to {MAX_DRAWS}") from None
    if not 1 <= draws <= MAX_DRAWS:
        raise StartRefused(f"--draws must be a whole number from 1 to {MAX_DRAWS}")
    try:
        limit = Decimal(str(args.max_usd))
    except InvalidOperation:
        raise StartRefused(f"--max-usd must be an amount above 0 and at most {MAX_USD}") from None
    if not limit.is_finite() or not ZERO < limit <= MAX_USD:
        raise StartRefused(f"--max-usd must be an amount above 0 and at most {MAX_USD}")
    if args.paid and args.env_file is None:
        raise StartRefused(f"--paid needs --env-file, the bot's .env, for {KEY_NAME}")
    if not args.paid and args.env_file is not None:
        raise StartRefused("--env-file goes with --paid only: a run on fakes reads no key")
    if args.env_file is not None and not args.env_file.is_file():
        raise StartRefused(f"{args.env_file} is not a file")
    out = args.out.resolve()
    if out.exists():
        raise StartRefused(f"{out} exists: give a new --out")
    if args.paid:
        spend_log = paid_spend_log()
        if args.spend_log is not None and not _same_path(args.spend_log.resolve(), spend_log):
            raise StartRefused(
                f"a paid run books in {spend_log} and in no other spend log, so that every paid run counts "
                f"against the same {MAX_DRAWS} draws and US${MAX_USD}: give no --spend-log"
            )
    elif args.spend_log is not None:
        spend_log = args.spend_log.resolve()
        try:
            paid_log = paid_spend_log()
        except StartRefused:
            # Where git cannot say, no paid run can book there either.
            paid_log = None
        if paid_log is not None and _same_path(spend_log, paid_log):
            raise StartRefused(
                f"{spend_log} is the spend log of paid runs: a run on fakes would book made-up draws there, "
                f"counted toward the {MAX_DRAWS} draws and US${MAX_USD}; give another --spend-log"
            )
    else:
        spend_log = out.with_name(out.stem + ".spend.jsonl")
        if spend_log.exists():
            raise StartRefused(f"{spend_log} exists: give a new --out or a --spend-log")
    return Settings(
        paid=bool(args.paid),
        env_file=args.env_file.resolve() if args.env_file is not None else None,
        out=out,
        spend_log=spend_log,
        alerts=out.with_name(out.stem + ".alerts.jsonl"),
        draws=draws,
        limit=limit,
    )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.strip()
    return text if done.returncode == 0 and text else None


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(part, path)


def _label(kind: str) -> str:
    return kind.replace("_", " ")


def summarize(draws: list[dict[str, Any]], *, planned: int, booked_before: Decimal, booked_after: Decimal) -> dict[str, Any]:
    ok = [row for row in draws if row["outcome"] == "ok"]
    failed = [row for row in draws if row["outcome"] == "failed"]
    judged = len(ok) + len(failed)
    made = [row for row in draws if row["draw_call_made"]]
    seconds = sorted(row["seconds"] for row in made)
    reasoning = [row["reasoning_tokens"] for row in draws if row["reasoning_tokens"] is not None]
    booked = booked_after - booked_before
    return {
        "draws_planned": planned,
        "draws_made": len(made),
        "ok": len(ok),
        "failed": len(failed),
        "refused": sum(1 for row in draws if row["outcome"] == "refused"),
        "failure_rate": round(len(failed) / judged, 4) if judged else None,
        "failures": {kind: sum(1 for row in failed if row["failure"] == kind) for kind in FAILURE_KINDS},
        # Replies that ended at their token limit, and those the bot dropped for it (ruling 5).
        "ended_at_limit": sum(1 for row in draws if row["at_limit"]),
        "dropped_at_limit": sum(1 for row in draws if row["dropped"]),
        "ok_that_hit_max_tokens": sum(1 for row in ok if row["finish_reason"] == "length"),
        "booked_usd": money_text(booked),
        "booked_under_label_usd": money_text(booked_after),
        "mean_booked_per_draw_made_usd": money_display(booked / len(made)) if made else None,
        "input_tokens": sum(row["input_tokens"] or 0 for row in draws),
        "output_tokens": sum(row["output_tokens"] or 0 for row in draws),
        "reasoning_tokens": sum(reasoning) if reasoning else None,
        "reasoning_tokens_reported_by_draws": len(reasoning),
        "seconds": (
            {"min": seconds[0], "median": round(statistics.median(seconds), 3), "max": seconds[-1]}
            if seconds
            else None
        ),
        "by_type": {
            kind: {
                "made": sum(1 for row in made if row["type"] == kind),
                "ok": sum(1 for row in ok if row["type"] == kind),
                "failed": sum(1 for row in failed if row["type"] == kind),
            }
            for kind in TYPES
        },
    }


async def run_one(bot: bot_main.GlassEarthBot, question: MetaculusQuestion, number: int) -> tuple[BaseException | None, list[dict[str, Any]], float]:
    """
    One draw as a live run makes it (parity.run_draws): in its own task, under
    its question's tag. The prediction is dropped here: no forecast value is kept.
    """
    calls: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    started = loop.time()
    tag_token = current_question.set(bot_main._question_tag(question))
    calls_token = _calls.set(calls)
    try:
        task = asyncio.ensure_future(bot._parity_draw(question, RESEARCH, number))
    finally:
        _calls.reset(calls_token)
        current_question.reset(tag_token)
    error: BaseException | None = None
    try:
        await task
    except Exception as failure:  # noqa: BLE001  Every failure is the measurement's data.
        error = failure
    return error, calls, loop.time() - started


async def measure(
    *,
    bot: bot_main.GlassEarthBot,
    inputs: dict[int, Input],
    settings: Settings,
    record: dict[str, Any],
    clock: Callable[[], datetime],
    say: Callable[[str], None],
) -> str | None:
    """The planned draws one at a time, each after the limits' check. Returns what stopped them, or None."""
    draw_key = price_key(bot.parity.model)
    plan = schedule(settings.draws)
    numbers: dict[int, int] = {}
    stopped_by: str | None = None
    for item in inputs.values():
        notepad = await bot._initialize_notepad(item.question)
        async with bot._note_pad_lock:
            bot._note_pads.append(notepad)
    try:
        for index, question_id in enumerate(plan, start=1):
            item = inputs[question_id]
            totals = label_totals(settings.spend_log, draw_key)
            worst = draw_worst_case(bot, item.question)
            in_flight = bot.meter.in_flight
            stopped_by = stop_before(totals, in_flight, worst, settings.limit)
            if stopped_by is not None:
                say(
                    f"Stopped before draw {index}: "
                    + {
                        "unreadable spend log": "the spend log has a line that cannot be read.",
                        "draw limit": f"{totals.draws} draws are booked under {LABEL}, the limit is {MAX_DRAWS}.",
                        "money limit": (
                            f"US${money_display(totals.booked)} booked under {LABEL}, US${money_display(in_flight)} "
                            f"in flight and this draw's worst case US${money_display(worst)} would pass "
                            f"US${money_display(settings.limit)}."
                        ),
                    }[stopped_by]
                )
                break
            numbers[question_id] = numbers.get(question_id, 0) + 1
            offset = settings.spend_log.stat().st_size if settings.spend_log.exists() else 0
            error, calls, seconds = await run_one(bot, item.question, numbers[question_id])
            new_lines, _ = read_lines(settings.spend_log, offset)
            booked_lines = [
                line for line in new_lines if line.get("run_mode") == LABEL and line.get("event") == "model_call"
            ]
            draw_line = next((line for line in booked_lines if line.get("model") == draw_key), None)
            row: dict[str, Any] = {
                "draw": index,
                # The saved fixture the draw was made on, by its question ID.
                "fixture_id": question_id,
                "question_id": question_id,
                "post_id": item.question.id_of_post,
                "type": item.kind,
                **judge(error, calls),
                "worst_case_usd": money_text(worst),
                "booked_under_label_before_usd": money_text(totals.booked),
                "booked_usd": money_text(
                    sum((to_decimal(line.get("cap_basis_usd", "0")) for line in booked_lines), ZERO)
                ),
                "draw_call_booked_usd": draw_line["cap_basis_usd"] if draw_line else None,
                "draw_call_cost_source": draw_line.get("cost_source") if draw_line else None,
                "seconds": round(seconds, 3),
            }
            record["draws"].append(row)
            record["finished_at_utc"] = _stamp(clock())
            write_json(settings.out, record)
            say(draw_text(row, len(plan)))
            if row["outcome"] == "refused":
                stopped_by = row["refused_by"]
                say(f"The run stops: the {row['refused_by']} refused a call.")
                break
    finally:
        for item in inputs.values():
            await bot._remove_notepad(item.question)
    return stopped_by


def draw_text(row: dict[str, Any], planned: int) -> str:
    head = f"Draw {row['draw']} of {planned}, question {row['question_id']}, {_label(row['type'])}:"
    money = f"booked US${money_display(Decimal(row['booked_usd']))}"
    if row["outcome"] == "ok":
        cut = " (it ended at max_tokens)" if row["finish_reason"] == "length" else ""
        return f"{head} ok{cut} in {row['seconds']:.1f} s, {money}."
    if row["outcome"] == "refused":
        return f"{head} refused by the {row['refused_by']}, {money}."
    return (
        f"{head} failed ({_label(row['failure'])} at the {row['stage']}, {row['error_type']}) "
        f"in {row['seconds']:.1f} s, {money}."
    )


def summary_text(totals: dict[str, Any], stopped_by: str | None, out: Path) -> str:
    kinds = ", ".join(f"{count} {_label(kind)}" for kind, count in totals["failures"].items() if count)
    rate = totals["failure_rate"]
    text = (
        f"Made {totals['draws_made']} of {totals['draws_planned']} draws: {totals['ok']} ok, {totals['failed']} failed"
        + (f" ({kinds})" if kinds else "")
        + (f", failure rate {rate:.4f}" if rate is not None else "")
        + f". Booked US${money_display(Decimal(totals['booked_usd']))} in this run, "
        f"US${money_display(Decimal(totals['booked_under_label_usd']))} under {LABEL} in all."
    )
    if stopped_by is not None:
        text += f" Stopped by: {stopped_by}."
    return f"{text} Results: {out}"


def main(
    argv: list[str] | None = None,
    *,
    acompletion: Callable[..., Any] | None = None,
    clock: Callable[[], datetime] | None = None,
    runner: Callable[[Any], Any] | None = None,
    console_logging: bool = False,
) -> int:
    args = parse_args(argv)
    try:
        settings = check(args)
    except StartRefused as refusal:
        print(f"Refused to start: {refusal}.")
        return 2
    clock = clock or _utc_now
    runner = runner or asyncio.run
    with contextlib.ExitStack() as stack:
        if settings.paid:
            assert settings.env_file is not None
            try:
                key = stack.enter_context(key_from(settings.env_file))
            except StartRefused as refusal:
                print(f"Refused to start: {refusal}.")
                return 2
            stack.enter_context(withheld(key))
            stack.enter_context(quiet_litellm())
            inner = acompletion or general_llm.acompletion
        else:
            inner = acompletion or fake_models().acompletion
        if console_logging:
            logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", force=True)
        stack.enter_context(no_metaculus())
        draw_key = price_key(parity.ParitySettings(on=True).model)
        start = label_totals(settings.spend_log, draw_key)
        if start.unreadable:
            print(f"Refused to start: {settings.spend_log} has a line that cannot be read.")
            return 2
        try:
            meter = MeasureMeter(limit=settings.limit, log_path=settings.spend_log, draw_model_key=draw_key, clock=clock)
        except spend.SpendRecordUnreadable as refusal:
            print(f"Refused to start: {refusal}")
            return 2
        bot = build_bot(meter, clock, settings.alerts)
        stack.enter_context(observed_models(inner, bot._parity_llm.litellm_kwargs["model"]))
        inputs = load_inputs()
        plan = schedule(settings.draws)
        record: dict[str, Any] = {
            "what": (
                "Parity measurement 2 (ruling 7 of 21 Dec 2026): parity's draws on saved fixtures, "
                "nothing posted, no forecast value kept."
            ),
            "paid": settings.paid,
            "label": LABEL,
            "first_measurement_label": FIRST_LABEL,
            "code_commit": code_commit(),
            "model": bot.parity.model,
            "effort": bot.parity.effort,
            "request": {
                "max_tokens": bot._parity_llm.max_output_tokens,
                "timeout_s": bot._parity_llm.litellm_kwargs.get("timeout"),
                "tries": bot._parity_llm.allowed_tries,
                "retry_waits_s": list(bot._parity_llm.retry_waits),
                "extra_body": bot._parity_llm.litellm_kwargs.get("extra_body"),
            },
            "booked_as": {"run_mode": LABEL, "purpose": parity.FORECASTER_PURPOSE, "dry_run": True},
            "rested_as": spend.rest_key(bot.parity.model, parity.FORECASTER_PURPOSE),
            # What the bot's gate works with for a live question (parity.Gate), for the report.
            "gate": {
                "question_cap_usd": money_text(bot.parity.max_usd),
                # A high-value question's cap (answer 6 of 21 Dec 2026, evening).
                "high_value_question_cap_usd": money_text(bot.parity.high_value_max_usd),
                "draws_a_question": parity.DRAWS,
                "draws_needed": parity.MIN_DRAWS,
            },
            "limits": {
                "draws": MAX_DRAWS,
                "usd": money_text(settings.limit),
                "counted_over": f"every run booked under {LABEL} in the spend log",
            },
            "spend_log": str(settings.spend_log),
            "inputs": [
                {
                    "question_id": question_id,
                    "post_id": item.question.id_of_post,
                    "type": item.kind,
                    "fixture": item.fixture.relative_to(ROOT).as_posix(),
                    "draws_planned": plan.count(question_id),
                    "worst_case_usd": money_text(draw_worst_case(bot, item.question)),
                    "single_forecast_worst_case_usd": money_text(single_worst_case(bot, item.question)),
                }
                for question_id, item in inputs.items()
            ],
            "research": RESEARCH_NOTE,
            "started_at_utc": _stamp(clock()),
            "finished_at_utc": None,
            "booked_under_label_before_usd": money_text(start.booked),
            "draws_under_label_before": start.draws,
            "draws": [],
            "stopped_by": None,
            "alerts": [],
            "totals": None,
        }
        write_json(settings.out, record)
        print(
            f"Parity measurement ({'paid' if settings.paid else 'on fakes'}): {settings.draws} draws planned, "
            f"{bot.parity.model_label} at effort {bot.parity.effort}. Limits: {MAX_DRAWS} draws and "
            f"US${money_display(settings.limit)} booked under {LABEL} in {settings.spend_log}, where "
            f"{start.draws} draws and US${money_display(start.booked)} are booked already."
        )
        stopped_by: str | None = "error"
        try:
            stopped_by = runner(
                measure(bot=bot, inputs=inputs, settings=settings, record=record, clock=clock, say=print)
            )
        except KeyboardInterrupt:
            stopped_by = "interrupted"
            print("Interrupted.")
        except Exception:  # noqa: BLE001  Said here, while the console still withholds the key.
            traceback.print_exc()
        finally:
            end = label_totals(settings.spend_log, draw_key)
            record["stopped_by"] = stopped_by
            record["finished_at_utc"] = _stamp(clock())
            record["alerts"] = [alert.kind for alert in bot.alerts.alerts]
            record["totals"] = summarize(
                record["draws"], planned=settings.draws, booked_before=start.booked, booked_after=end.booked
            )
            write_json(settings.out, record)
        print(summary_text(record["totals"], stopped_by, settings.out))
    return 0 if stopped_by is None else 1


if __name__ == "__main__":
    sys.exit(main(console_logging=True))
