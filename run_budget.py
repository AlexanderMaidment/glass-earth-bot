"""
How long one run may keep starting questions.

The forecast workflow gives the "Run bot" step a time limit (timeout-minutes
in run_bot_on_tournament.yaml). A step that reaches it is killed where it
stands: the question in hand is lost, and so is the end of the run, where the
alerts are counted. So the run stops itself first: once it has been going for
GLASS_EARTH_RUN_BUDGET_MINUTES (default 30), it starts no new question. The
questions left are said in the run, one line each and one alert for the run,
and the next run, 20 minutes later, takes them, closing soonest first.

The budget must stay below the step's time limit by more than one question
takes, so a question started just inside the budget can finish. A value the
bot cannot use stops the run before it spends, like every other setting.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

RUN_BUDGET_ENV = "GLASS_EARTH_RUN_BUDGET_MINUTES"
DEFAULT_RUN_BUDGET_MINUTES = 30
MAX_RUN_BUDGET_MINUTES = 300
# Minutes past the budget after which a failed forecast gets no further try.
RETRY_GRACE_MINUTES = 5


class RunBudgetSettingError(ValueError):
    """GLASS_EARTH_RUN_BUDGET_MINUTES has a value the bot cannot use, so the run stops."""


def run_budget_minutes_from_env(override: str | None = None) -> int:
    """Whole minutes a run may keep starting questions, from the environment or the default (30)."""
    raw = override if override is not None else os.getenv(RUN_BUDGET_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "":
        return DEFAULT_RUN_BUDGET_MINUTES
    text = raw.strip()
    if not re.fullmatch(r"[0-9]+", text) or not 1 <= int(text) <= MAX_RUN_BUDGET_MINUTES:
        raise RunBudgetSettingError(
            f"{RUN_BUDGET_ENV} must be a whole number of minutes from 1 to {MAX_RUN_BUDGET_MINUTES}, "
            f"but it is {raw!r}. Leave it unset for the default of {DEFAULT_RUN_BUDGET_MINUTES}."
        )
    return int(text)


PARALLEL_ENV = "GLASS_EARTH_PARALLEL_QUESTIONS"
DEFAULT_PARALLEL_QUESTIONS = 1
MAX_PARALLEL_QUESTIONS = 8
MAX_FAILED_RUNS_ENV = "GLASS_EARTH_MAX_FAILED_RUNS"
MAX_FAILED_RUNS_LIMIT = 20
# What the limit counts: a question's question_failed lines of the last
# FAILED_RUNS_WINDOW, leaving out those whose error names an outage (the
# network or the provider down, a model rested, the cap reached). An outage
# fails every question, and must not give them all up.
FAILED_RUNS_WINDOW = timedelta(hours=24)
OUTAGE_ERRORS = frozenset(
    {
        "APIConnectionError", "APIError", "APIStatusError", "APITimeoutError", "BadGatewayError",
        "CancelledError", "ClientConnectorError", "ConnectError", "ConnectTimeout", "ConnectionError",
        "ConnectionResetError", "InternalServerError", "ModelRested", "PoolTimeout", "RateLimitError",
        "ReadTimeout", "RemoteProtocolError", "ServerDisconnectedError", "ServiceUnavailableError",
        "SpendCapReached", "Timeout", "TimeoutError", "WriteTimeout",
    }
)


def parallel_questions_from_env(override: str | None = None) -> int:
    """
    How many questions one run forecasts at once (GLASS_EARTH_PARALLEL_QUESTIONS):
    1 to 8, default 1, which is one at a time as before. Above 1 each running
    question holds its reservation of the cap (spend.py), soonest close first.
    """
    raw = override if override is not None else os.getenv(PARALLEL_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_PARALLEL_QUESTIONS
    text = raw.strip()
    if not re.fullmatch(r"[0-9]+", text) or not 1 <= int(text) <= MAX_PARALLEL_QUESTIONS:
        raise RunBudgetSettingError(
            f"{PARALLEL_ENV} must be a whole number from 1 to {MAX_PARALLEL_QUESTIONS}, but it is {raw!r}. "
            f"Leave it unset for one question at a time."
        )
    return int(text)


def max_failed_runs_from_env(override: str | None = None) -> int | None:
    """
    In how many runs a failing question is tried before it is given up
    (GLASS_EARTH_MAX_FAILED_RUNS): a whole number from 1 to 20, or unset for
    no limit, as before. A question given up raises question_given_up.
    """
    raw = override if override is not None else os.getenv(MAX_FAILED_RUNS_ENV)
    if raw is None or raw.strip() == "":
        return None
    text = raw.strip()
    if not re.fullmatch(r"[0-9]+", text) or not 1 <= int(text) <= MAX_FAILED_RUNS_LIMIT:
        raise RunBudgetSettingError(
            f"{MAX_FAILED_RUNS_ENV} must be a whole number from 1 to {MAX_FAILED_RUNS_LIMIT}, but it is {raw!r}. "
            "Leave it unset for no limit."
        )
    return int(text)


# The minutes past each hour, UTC, at which the forecast workflow is scheduled to start a run
# (run_bot_on_tournament.yaml, cron "7,27,47 * * * *"; a test keeps the two the same).
FORECAST_START_MINUTES = (7, 27, 47)


def next_forecast_start(after: datetime) -> datetime:
    """The first scheduled start of a forecast run (FORECAST_START_MINUTES, UTC) later than this moment."""
    if after.tzinfo is None:
        raise ValueError("next_forecast_start needs a time with its zone")
    moment = after.astimezone(timezone.utc)
    hour = moment.replace(minute=0, second=0, microsecond=0)
    for hours in (0, 1):
        for minute in FORECAST_START_MINUTES:
            start = hour + timedelta(hours=hours, minutes=minute)
            if start > moment:
                return start
    raise AssertionError("A scheduled start always comes within the hour")


class RunBudget:
    """Counts from when it is made; used_up() is true once the minutes have passed."""

    def __init__(self, minutes: int, clock: Callable[[], float] = time.monotonic) -> None:
        if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 1:
            raise RunBudgetSettingError(f"The run budget must be a whole number of minutes, not {minutes!r}")
        self.minutes = minutes
        self._clock = clock
        self._started = clock()

    def used_up(self) -> bool:
        return self._clock() - self._started >= self.minutes * 60

    def no_time_for_another_try(self) -> bool:
        """
        True once the run is RETRY_GRACE_MINUTES past its budget. A question
        in hand then finishes on the try it is on: a forecast that fails is
        not tried again and the fallback forecaster is not called, so the
        question fails, with its alert, and the next run takes it. Without
        this, two more tries on a model that hangs could carry the run into
        the workflow's time limit, which kills it where it stands.
        """
        return self._clock() - self._started >= (self.minutes + RETRY_GRACE_MINUTES) * 60

    def describe(self) -> str:
        return (
            f"Run budget: this run starts no new question after {self.minutes} minutes "
            f"({RUN_BUDGET_ENV}); the next run takes what is left."
        )
