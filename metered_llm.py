"""
A GeneralLlm whose every call goes through the SpendMeter (see spend.py).

Before each call it works out the most the call could cost and asks the meter
for room under the daily cap; the meter refuses (SpendCapReached) if there is
none. After the call it records the cost against the current question.

Two guards on every call (L4):
- With the bot's GLASS_EARTH_CONNECTION_RETRY on (off by default), a dropped
  connection, with no answer and no status from the provider, is tried again
  after 5 and then 20 seconds (CONNECTION_RETRY_WAITS) before the call counts
  as failed. Each try is metered on its own, and a failed one is booked at its
  worst case, so in an outage the retries reach the meter's failed-call share
  (spend.py) sooner. A timeout is not tried again here: it has already waited
  its full time.
- An empty answer is logged and counted for its model (AnswerWatch). Three in
  a row from one model (EMPTY_ANSWER_ALERT_AFTER) raise the bot's alert; an
  answer with text starts the count again.

One more, for a model built with whole_answers_only (parity's draws, and no
other model): a reply that ended at its output limit, or that holds no answer
text, is an error (CutOffAtLimit, NoAnswerText), raised after the call is
booked, so its money stays booked and nothing of the reply is read. (rule)
Alex's ruling 5 of 21 Dec 2026: "Drop draws that end at the limit. Never read
cut-off reasoning as an answer." Without it, forecasting-tools answers from a
reply's reasoning text when its answer is empty: on 20 Dec 2026 four paid
draws that ended at their limit were read that way (m,
research/bot/PARITY_MEASURE_2026-12-20.md in the desk).

The same holds for one model, in the code running now, named by
whole_answers_from: parity's unposted single forecast names the model it asks
(main.py, _parity_old_forecast). (rule) Alex's answer 4 of 21 Dec 2026,
evening: "Yes: drop a cut-off reply for the unposted single forecast too.
That question then has no pair." A reply dropped this way is never asked
again: forecasting-tools' own second try (allowed_tries) is not made for it,
while any other error keeps its tries.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextvars import ContextVar
from decimal import Decimal
from typing import Any, Callable

import httpx
import openai
import tenacity
from forecasting_tools import GeneralLlm

from spend import (
    SpendMeter,
    estimate_tokens,
    price_for,
    usage_from_response,
    worst_case_call_cost,
)

logger = logging.getLogger(__name__)

# Waits, in seconds, before each new try after a dropped connection (L4).
CONNECTION_RETRY_WAITS = (5.0, 20.0)
# Empty answers in a row from one model that raise the alert (L4).
EMPTY_ANSWER_ALERT_AFTER = 3
# How a retry waits. Tests replace it with a fake clock.
nap: Callable[[float], Any] = asyncio.sleep


def _chain(error: BaseException) -> list[BaseException]:
    """The error and what caused it, at most 10 deep."""
    found: list[BaseException] = []
    item: BaseException | None = error
    while item is not None and len(found) < 10 and all(item is not seen for seen in found):
        found.append(item)
        item = item.__cause__ or item.__context__
    return found


def is_dropped_connection(error: BaseException) -> bool:
    """
    Whether a call failed because its connection dropped or never opened, so
    no answer and no status came back (L4). A timeout is not one.
    """
    chain = _chain(error)
    if any(isinstance(e, (TimeoutError, openai.APITimeoutError, httpx.TimeoutException)) for e in chain):
        return False
    return any(isinstance(e, (openai.APIConnectionError, httpx.TransportError, ConnectionError)) for e in chain)


class CutOffAtLimit(RuntimeError):
    """A reply ended at its output limit, so nothing of it is used (MeteredLlm, whole_answers_only)."""


class NoAnswerText(RuntimeError):
    """A reply holds no answer text, and its reasoning text is not read as one (MeteredLlm, whole_answers_only)."""


# The errors of a reply dropped whole (whole_answers_only, whole_answers_from).
DROPPED_REPLIES: tuple[type[RuntimeError], ...] = (CutOffAtLimit, NoAnswerText)


def dropped_reply(error: BaseException) -> str | None:
    """
    The type of a reply dropped whole, when it is this error or caused it
    (DROPPED_REPLIES), also inside an exception group, as main._caused_by
    looks; else None.
    """
    for item in _chain(error):
        if isinstance(item, DROPPED_REPLIES):
            return type(item).__name__
        if isinstance(item, BaseExceptionGroup):
            for inner in item.exceptions:
                found = dropped_reply(inner)
                if found is not None:
                    return found
    return None


def ended_at_limit(response: Any, max_tokens: int) -> bool:
    """
    Whether a reply ended at its output limit: its finish reason says so
    ("length"), or its output tokens, the thinking included, reached
    max_tokens.
    """
    try:
        if response.choices[0].finish_reason == "length":
            return True
    except (AttributeError, IndexError, TypeError):
        pass
    written = getattr(getattr(response, "usage", None), "completion_tokens", None)
    return isinstance(written, int) and not isinstance(written, bool) and written >= max_tokens


def has_answer_text(response: Any) -> bool:
    """Whether a reply's own answer holds text. Its reasoning text does not count."""
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return False
    return isinstance(content, str) and bool(content.strip())


def is_empty_answer(response: Any) -> bool:
    """Whether a model's reply holds no answer text."""
    try:
        message = response.choices[0].message
        content = message.content
    except (AttributeError, IndexError, TypeError):
        return False
    if content is None:
        # The library answers from the reasoning text when there is no content.
        reasoning = getattr(message, "reasoning_content", None)
        return not (isinstance(reasoning, str) and reasoning.strip())
    return isinstance(content, str) and not content.strip()


class AnswerWatch:
    """Empty answers, counted per model across a run (L4)."""

    def __init__(self, on_streak: Callable[[str, str, int], None] | None = None) -> None:
        self.on_streak = on_streak
        self.in_a_row: dict[str, int] = {}
        self.total = 0

    def note(self, model: str, purpose: str, empty: bool) -> None:
        if not empty:
            self.in_a_row[model] = 0
            return
        self.total += 1
        streak = self.in_a_row.get(model, 0) + 1
        self.in_a_row[model] = streak
        logger.warning(f"Empty answer from {model} ({purpose}): {streak} in a row, {self.total} in this run")
        if streak == EMPTY_ANSWER_ALERT_AFTER and self.on_streak is not None:
            self.on_streak(model, purpose, streak)


def _prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    try:
        return json.dumps(prompt, default=str)
    except (TypeError, ValueError):
        return str(prompt)


# The purpose the calls made now are booked under, when it is not the model's
# own: a parity draw's parsing is booked as part of the draw, and the unposted
# single forecast under its own name (parity.py). Unset, nothing changes.
booked_as: ContextVar[str | None] = ContextVar("booked_as", default=None)

# The model whose replies, in the code running now, are dropped whole as for
# whole_answers_only: parity's unposted single forecast sets it to the model
# it asks (main.py, _parity_old_forecast). Its parsing is another model, so
# it is read as before. Unset, nothing changes.
whole_answers_from: ContextVar[Any] = ContextVar("whole_answers_from", default=None)


class MeteredLlm(GeneralLlm):
    def __init__(
        self,
        model: str,
        *,
        purpose: str,
        meter: SpendMeter,
        max_tokens: int,
        max_searches: int = 0,
        search_context_tokens: int = 0,
        watch: AnswerWatch | None = None,
        retry_waits: tuple[float, ...] = (),
        whole_answers_only: bool = False,
        **kwargs: Any,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("Every metered model needs a positive max_tokens")
        price_for(model)  # fail at start-up, not mid-run, for an unpriced model
        super().__init__(model=model, max_tokens=max_tokens, **kwargs)
        self._purpose = purpose
        self.meter = meter
        self.max_output_tokens = max_tokens
        self.max_searches = max_searches
        self.search_context_tokens = search_context_tokens
        self.watch = watch
        # Waits before each new try after a dropped connection; none: no new try.
        self.retry_waits = tuple(retry_waits)
        # True: a reply cut off at the output limit, or with no answer text,
        # is an error once it is booked (ruling 5 of 21 Dec 2026, at the top).
        self.whole_answers_only = whole_answers_only

    @property
    def purpose(self) -> str:
        return booked_as.get() or self._purpose

    def whole_answers_now(self) -> bool:
        """Whether a reply of this model, asked now, is dropped when cut off or with no answer text."""
        return self.whole_answers_only or whole_answers_from.get() is self

    def worst_case_for_prompt(self, prompt: Any) -> Decimal:
        prompt_tokens = estimate_tokens(_prompt_text(prompt)) + self.search_context_tokens
        return worst_case_call_cost(
            self.model, prompt_tokens, self.max_output_tokens, self.max_searches
        )

    async def invoke(self, prompt: Any, system_prompt: str | None = None) -> str:
        # Checked here as well as per attempt, so a refusal is immediate rather
        # than waiting through the retry back-off.
        full_prompt = prompt if system_prompt is None else [system_prompt, prompt]
        self.meter.ensure_affordable(
            self.worst_case_for_prompt(full_prompt), self.model, self.purpose
        )
        return await super().invoke(prompt, system_prompt)

    async def _invoke_with_request_cost_time_and_token_limits_and_retry(self, prompt: Any) -> Any:
        if not self.whole_answers_now():
            return await super()._invoke_with_request_cost_time_and_token_limits_and_retry(prompt)

        # forecasting-tools' own tries, as RetryableModel._retry_according_to_model_allowed_tries sets
        # them in forecasting-tools 0.3.5, with one change: a reply dropped whole is not asked again.
        # Like tenacity's default there, only an Exception is tried again: a cancelled call
        # (asyncio.CancelledError, a BaseException) ends at once and is not made again.
        @tenacity.retry(
            wait=tenacity.wait_random_exponential(exp_base=2, multiplier=10, min=5, max=60),
            reraise=True,
            stop=tenacity.stop_after_attempt(self.allowed_tries),
            retry=tenacity.retry_if_exception_type(Exception) & tenacity.retry_if_not_exception_type(DROPPED_REPLIES),
        )
        async def a_try() -> Any:
            return await self._mockable_direct_call_to_model(prompt)

        return await a_try()

    async def _call_litellm(self, prompt: Any) -> Any:
        waits = list(self.retry_waits)
        while True:
            reservation = self.meter.reserve_call(
                self.worst_case_for_prompt(prompt), self.model, self.purpose
            )
            try:
                response = await super()._call_litellm(prompt)
            except BaseException as error:
                self.meter.settle_failed(reservation, type(error).__name__)
                if waits and isinstance(error, Exception) and is_dropped_connection(error):
                    wait = waits.pop(0)
                    logger.warning(
                        f"{self.model} ({self.purpose}): the connection dropped ({type(error).__name__}); "
                        f"trying again in {wait:.0f} s"
                    )
                    await nap(wait)
                    continue
                raise
            self.meter.settle(reservation, usage_from_response(response))
            if self.watch is not None:
                self.watch.note(self.model, self.purpose, is_empty_answer(response))
            if self.whole_answers_now():
                # Booked above at what it cost. The messages hold no model output.
                if ended_at_limit(response, self.max_output_tokens):
                    raise CutOffAtLimit(
                        f"{self.model} ({self.purpose}): the reply ended at its limit of "
                        f"{self.max_output_tokens} output tokens, so it is not used"
                    )
                if not has_answer_text(response):
                    raise NoAnswerText(
                        f"{self.model} ({self.purpose}): the reply holds no answer text, "
                        "and its reasoning text is not read as one"
                    )
            return response
