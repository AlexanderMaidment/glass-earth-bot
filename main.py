import argparse
import asyncio
import copy
import logging
import math
import os
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from contextvars import Context, ContextVar, copy_context
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Sequence

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    QuestionState,
    ReasonedPrediction,
    SmartSearcher,
    DataOrganizer,
    ForecastReport,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions
from forecasting_tools.data_models.markdown_tree import MarkdownTree

# Imported as a module: run() looks up credit.fetch_key_info when it runs, so
# the offline tests can replace it and never reach the network.
import credit
from alerts import AlertBook, alerts_enabled_from_env
from watchdog import WatchedQuestion, overdue
from guardrails import (
    BINARY_MAX,
    BINARY_MIN,
    NUMERIC_LOWER_TAIL_WEIGHT,
    NUMERIC_UNIFORM_WEIGHT,
    NUMERIC_UPPER_TAIL_WEIGHT,
    apply_guardrails,
    guard_binary,
    guard_option_list,
    multiple_choice_floor,
)
from comments import (
    MAX_WAIT,
    MAX_WAITING_PER_RUN,
    PENDING_FILE,
    PendingComments,
    comment_in_listing,
    forecast_values_in_post,
    open_comment,
    read_back_from_env,
    same_forecast,
    sent_values,
    waited_too_long,
)
from comments import describe as describe_read_back
from ledger import (
    DRY_RUN_LEDGER_PATH,
    DRY_RUN_SHADOW_PATH,
    LEDGER_PATH,
    SEALED_BOXES_PATH,
    SHADOW_BOXES_PATH,
    SHADOW_LEDGER_PATH,
    ForecastLedger,
    LedgerClient,
    forecast_as_json,
    ledger_entry,
    payload_for,
)
import asknews_source
import parity
from metered_llm import CONNECTION_RETRY_WAITS, AnswerWatch, MeteredLlm, booked_as, dropped_reply, whole_answers_from
import numeric
import p2_numeric as p2
from guardrails import P2_TAIL_FLOOR
from plain_reading import NotRead, code_reader_from_env, code_reader_text, final_options, final_probability
from option_parsing import (
    RawPredictedOptionList,
    agreed_reading,
    option_list_from_raw,
    refuse_flat_options,
)
from reforecast import forecast_due, latest, policy_for
from routing import (
    DEFAULT_FORECASTER,
    ENSEMBLE_SIZE_ENV,
    DEGRADE_ENV,
    DEGRADED_RESERVATION_SHARE,
    FALLBACK_FORECASTER_ENV,
    check_fallback_forecaster,
    degrade_from_env,
    fallback_forecaster_from_env,
    HIGH_VALUE_FORECASTER,
    HIGH_VALUE_MODEL_ENV,
    Route,
    check_ensemble_size,
    choose_route,
    ensemble_size_from_env,
    high_value_model_from_env,
    is_high_value,
    lifted_to_full_value,
    prize_value_usd,
)
from run_budget import (
    FAILED_RUNS_WINDOW,
    MAX_FAILED_RUNS_ENV,
    MAX_PARALLEL_QUESTIONS,
    OUTAGE_ERRORS,
    PARALLEL_ENV,
    RunBudget,
    max_failed_runs_from_env,
    next_forecast_start,
    parallel_questions_from_env,
    run_budget_minutes_from_env,
)
from run_log import (
    DETAILS,
    LOG_FORMAT,
    counts_line,
    done,
    error_kind,
    failed,
    note,
    public_exit,
    question_line,
    quiet_wanted,
    show,
    skipped,
    start_quiet,
)
from season import (
    MARKET_PULSE_ENV,
    PRIZES_ENV,
    SEASON_ENV,
    Season,
    listing_test,
    market_pulse_on,
    season_from_env,
)
from season import describe as describe_season
from season import switch_setting
from sealed_ledger import (
    KEY_ENV,
    LedgerKeyError,
    PostStatuses,
    SealError,
    append_json_line,
    check_ledger_key,
    is_reveal_line,
    ledger_key_from_env,
    metaculus_post_statuses,
    read_json_lines,
    reveal_closed_questions,
    seal_entry,
    utc_text,
)
from spend import (
    PRICES_RETRIEVED_AT_UTC,
    QUESTION_RESERVATION_ENV,
    REST_MINUTES,
    RESTED_FOR_THE_DAY,
    SHADOW_ALLOWANCE_ENV,
    SHADOW_CALL_EVENT,
    ZERO,
    ModelRested,
    QuestionTag,
    ShadowAllowance,
    ShadowAllowanceReached,
    SpendCapReached,
    SpendMeter,
    current_draw,
    current_question,
    daily_cap_setting_from_env,
    estimate_tokens,
    live_forecast_run_spent_between,
    money_display,
    money_text,
    question_reservation_from_env,
    shadow_day_text,
    side_allowance_from_env,
    spend_log_paths,
    utc_day,
    worst_case_call_cost,
)

# The offline tests set GLASS_EARTH_SKIP_DOTENV=1 so that they never read the
# real keys in .env.
if os.getenv("GLASS_EARTH_SKIP_DOTENV") != "1":
    dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# Glass Earth forecasters. Each question gets the bot's ensemble size of
# independent forecasts from one model, and the median is submitted; with one
# forecast (the default), that forecast is submitted. routing.py picks the
# model: Claude Opus 5.5, or Claude Fable 5.1 for high-value questions when
# Fable is switched on and the daily cap allows (DEFAULT_FORECASTER and
# HIGH_VALUE_FORECASTER). GLASS_EARTH_ENSEMBLE_SIZE (1 to 5, default 1) and
# GLASS_EARTH_HIGH_VALUE_MODEL (true or false, default false) change both
# without editing code; see routing.py.
# Model IDs and prices are from OpenRouter's public model list
# (https://openrouter.ai/api/v1/models), read on 2026-11-03; see spend.py.
# The most a forecaster may write per call, its thinking included. This also
# bounds the worst-case cost that the daily cap counts.
FORECASTER_MAX_TOKENS = 10000
# ":online" adds OpenRouter's web search, which uses OpenAI's own search for
# OpenAI models. The template's default researcher is no longer on OpenRouter.
RESEARCH_MODEL = "openrouter/openai/gpt-6.1-terra:online"
RESEARCH_MAX_TOKENS = 6000
# Assumptions for the worst case only, since OpenRouter reports neither: at
# most 5 searches per research call, adding at most 20,000 prompt tokens.
RESEARCH_MAX_SEARCHES = 5
RESEARCH_SEARCH_CONTEXT_TOKENS = 20000
# A cheap model that summarises the research and reads the final numbers out
# of each forecast.
HELPER_MODEL = "openrouter/openai/gpt-6-luna"
HELPER_MAX_TOKENS = 4000
# Worst-case planning: the prompt text around the research in a forecast
# prompt, and how many tries structure_output may make per sample.
FORECAST_TEMPLATE_TOKENS = 1500
STRUCTURE_OUTPUT_TRIES = 3

# The ensemble member that the current forecast task belongs to. Each member
# runs in its own asyncio task, so setting this affects only that member.
_ensemble_member: ContextVar[int] = ContextVar("ensemble_member", default=1)
# The route (model) chosen for the question being forecast, and why it is
# being forecast now.
_current_route: ContextVar[Route | None] = ContextVar("current_route", default=None)
_forecast_reason: ContextVar[str | None] = ContextVar("forecast_reason", default=None)
_MODEL_MARKER = "Model: "
# A forecast can fail after its research is paid for: the model errors,
# returns nothing, or writes an answer the parser cannot read. The question
# then got no forecast at all (plan C6). Each forecast is now tried this many
# times with its model, on the same research, inside the same attempt at the
# question. The cap is never retried past: SpendCapReached ends the question.
MAIN_FORECAST_ATTEMPTS = 2
# GlassEarthBot's default for its fallback forecaster: read the setting.
FALLBACK_FROM_ENV = "from the environment"
# Degrade before skip (routing.py): the research model of the cheaper path.
# Research still happens: a question is never forecast without it.
DEGRADED_RESEARCH_MODEL = "openrouter/openai/gpt-6-luna:online"
# Whether the question being forecast is on the cheaper path.
_degraded: ContextVar[bool] = ContextVar("degraded", default=False)
# L4, off by default: research, parsing and the cheaper path are all one lab
# (OpenAI) today. With GLASS_EARTH_SECOND_LAB true, a research call that fails
# is made again by Claude Sonnet 5.5 with its own web search, and a parse that
# fails by Claude Haiku 5.5: on failure only, metered like every other call.
# The research keeps the ":online" suffix: OpenRouter's newer web search tool
# needs its Responses API, a call path not yet built or checked.
SECOND_LAB_ENV = "GLASS_EARTH_SECOND_LAB"
SECOND_RESEARCH_MODEL = "openrouter/anthropic/claude-sonnet-5.5:online"
SECOND_PARSER_MODEL = "openrouter/anthropic/claude-haiku-5.5"


def second_lab_from_env(override: str | None = None) -> bool:
    """GLASS_EARTH_SECOND_LAB: true or false, unset is false (L4)."""
    raw = override if override is not None else os.getenv(SECOND_LAB_ENV)
    return switch_setting(raw, SECOND_LAB_ENV)


def second_lab_text(on: bool) -> str:
    if on:
        return (
            f"Second lab: on ({SECOND_LAB_ENV}): research that fails goes to {SECOND_RESEARCH_MODEL}, "
            f"a parse that fails to {SECOND_PARSER_MODEL}."
        )
    return f"Second lab: off ({SECOND_LAB_ENV}). Research and parsing have no other lab to turn to."


# L4: a dropped connection tried again after 5 and 20 s (metered_llm.py). Off
# by default: each try books a failed call at its worst case, so in an outage
# the retries rest a model sooner (spend.py, FAILED_CALL_SHARE).
CONNECTION_RETRY_ENV = "GLASS_EARTH_CONNECTION_RETRY"


def connection_retry_from_env(override: str | None = None) -> bool:
    """GLASS_EARTH_CONNECTION_RETRY: true or false, unset is false (L4)."""
    raw = override if override is not None else os.getenv(CONNECTION_RETRY_ENV)
    return switch_setting(raw, CONNECTION_RETRY_ENV)


def connection_retry_text(on: bool) -> str:
    if on:
        waits = " and ".join(f"{wait:.0f}" for wait in CONNECTION_RETRY_WAITS)
        return (
            f"Connection retry: on ({CONNECTION_RETRY_ENV}): a dropped connection is tried again after "
            f"{waits} seconds; each try that fails is booked at its worst case."
        )
    return f"Connection retry: off ({CONNECTION_RETRY_ENV}). A dropped connection fails its try, as before."


def parallel_text(at_once: int, max_failed_runs: int | None) -> str:
    """The two L2 settings in one line, for the run log (no question content)."""
    if at_once == 1:
        line = f"Questions at once: 1, one at a time ({PARALLEL_ENV})."
    else:
        line = f"Questions at once: up to {at_once}, soonest close first ({PARALLEL_ENV})."
    if max_failed_runs is None:
        return f"{line} A question that fails is tried again in every run ({MAX_FAILED_RUNS_ENV})."
    runs = "run" if max_failed_runs == 1 else "runs"
    return (
        f"{line} A question that failed in {max_failed_runs} {runs} in the last 24 hours, not for an "
        f"outage, is not tried again ({MAX_FAILED_RUNS_ENV})."
    )


# The model making the current forecast when it is not the route's own.
_forecaster_override: ContextVar[GeneralLlm | None] = ContextVar("forecaster_override", default=None)
# Parity (parity.py): what the question being forecast gets, decided when it
# starts. None with the switch off and for a question that keeps today's path.
_parity_plan: ContextVar[parity.Plan | None] = ContextVar("parity_plan", default=None)
# The most output one parity draw may write, its thinking included. (rule)
# Alex's ruling 4 of 21 Dec 2026: "Lower the draws' effort to high (what the
# template's evidence used) and set max_tokens to 16,000." It is the draws'
# own limit: today's single call keeps FORECASTER_MAX_TOKENS and asks for no
# reasoning effort. Every worst case of a draw follows from it
# (_forecast_worst), so the plan, the gate and the measurement use it too.
PARITY_DRAW_MAX_TOKENS = 16000


def _caused_by(error: BaseException, kind: type[BaseException]) -> bool:
    """Whether an error of this kind is this error or anywhere in what caused it."""
    seen = 0
    item: BaseException | None = error
    while item is not None and seen < 10:
        if isinstance(item, kind):
            return True
        if isinstance(item, BaseExceptionGroup) and any(_caused_by(inner, kind) for inner in item.exceptions):
            return True
        item, seen = item.__cause__ or item.__context__, seen + 1
    return False


def _caused_by_cap(error: BaseException) -> bool:
    """Whether the daily cap's refusal is this error or anywhere in what caused it."""
    return _caused_by(error, SpendCapReached)


def _meter_refusal(error: BaseException) -> str | None:
    """The name of the meter's limit that refused a call, or None when the error is something else."""
    if _caused_by(error, ModelRested):
        return "model rest"
    if _caused_by(error, SpendCapReached):
        return "daily cap"
    return None


class EmptyForecast(RuntimeError):
    """The forecaster returned no text."""


def _model_label(model: str) -> str:
    return model.removeprefix("openrouter/")


def _percent(fraction: float) -> str:
    """0.02 as "2%", 0.008333 as "0.83%", for the comment."""
    return f"{round(fraction * 100, 2):g}%"


def _numeric_guardrail_text(open_lower: bool, open_upper: bool) -> str:
    """The numeric guardrail (guardrails.py) in words, for the comment."""
    text = f", with {_percent(NUMERIC_UNIFORM_WEIGHT)} of the probability spread evenly over the range"
    tails = []
    if open_lower:
        tails.append(f"{_percent(NUMERIC_LOWER_TAIL_WEIGHT)} below it")
    if open_upper:
        tails.append(f"{_percent(NUMERIC_UPPER_TAIL_WEIGHT)} above it")
    if tails:
        text += " and at least " + " and ".join(tails)
    return text


def _member_label(model: str, member: int, ensemble_size: int) -> str:
    if ensemble_size == 1:
        return _model_label(model)
    return f"{_model_label(model)} (member {member} of {ensemble_size})"


def setup_text(ensemble_size: int, high_value_model: bool) -> str:
    """The forecasting setup in one line, for the run log."""
    forecasts = "1 forecast" if ensemble_size == 1 else f"{ensemble_size} forecasts (median submitted)"
    fable = "on, while the cap has room" if high_value_model else "off"
    return (
        f"Setup: {forecasts} per question from {_model_label(DEFAULT_FORECASTER)} "
        f"({ENSEMBLE_SIZE_ENV}); {_model_label(HIGH_VALUE_FORECASTER)} for high-value "
        f"questions is {fable} ({HIGH_VALUE_MODEL_ENV})."
    )


def fallback_text(fallback_forecaster: str | None) -> str:
    """The retries and the fallback forecaster in one line, for the run log."""
    tries = f"Each forecast gets {MAIN_FORECAST_ATTEMPTS} tries on its research"
    if fallback_forecaster is None:
        return f"Fallback forecaster: off ({FALLBACK_FORECASTER_ENV}). {tries}."
    return (
        f"Fallback forecaster: {_model_label(fallback_forecaster)} ({FALLBACK_FORECASTER_ENV}). "
        f"{tries}, then one from the fallback."
    )


def degrade_text(degrade: bool, fallback_forecaster: str | None, question_reservation_usd: Decimal) -> str:
    """Degrade before skip in one line, for the run log."""
    if not degrade or fallback_forecaster is None:
        why = DEGRADE_ENV if not degrade else f"the fallback forecaster is off ({FALLBACK_FORECASTER_ENV})"
        return f"Degrade before skip: off ({why}). A question the cap has no room for is skipped."
    return (
        f"Degrade before skip: on ({DEGRADE_ENV}). A question the cap has no room for is forecast on the "
        f"cheaper path (research by {_model_label(DEGRADED_RESEARCH_MODEL)}, forecast by "
        f"{_model_label(fallback_forecaster)}) when US${money_text(question_reservation_usd * DEGRADED_RESERVATION_SHARE)} "
        "per forecast fits, and skipped only when that does not."
    )


def reservation_text(question_reservation_usd: Decimal, ensemble_size: int) -> str:
    """What an Opus question needs left of the cap to start, in one line for the run log."""
    return (
        f"An Opus question needs US${money_text(question_reservation_usd * ensemble_size)} left "
        f"of the cap to start: US${money_text(question_reservation_usd)} per forecast "
        f"({QUESTION_RESERVATION_ENV}), 4 times that for a conditional question."
    )


def _question_for_prompt(question: MetaculusQuestion) -> str:
    """
    The question as the models see it. A group sub-question carries its own
    label (a company, a date range, a measure), which its title may not
    mention, so the label is stated here.
    """
    text = question.question_text
    option = question.group_question_option
    if option:
        text += (
            "\n\nThis is one sub-question of a group of related questions. "
            f'This sub-question is only about: "{option}". '
            f'Forecast "{option}" alone, not the other sub-questions of the group.'
        )
    dates = []
    if question.close_time is not None:
        dates.append(f"It closes for forecasting on {question.close_time.strftime('%Y-%m-%d %H:%M')} UTC")
    if question.scheduled_resolution_time is not None:
        dates.append(
            f"it is scheduled to resolve on {question.scheduled_resolution_time.strftime('%Y-%m-%d %H:%M')} UTC"
        )
    if dates:
        text += "\n\n" + ", and ".join(dates) + "."
    return text


# Printed for a question field Metaculus left empty, such as a missing unit.
NOT_STATED = "not stated"
# A research sentence holding a Metaculus address is dropped before any model
# reads the research (R1a): the forecast must not lean on Metaculus's own
# forecast for the question.
_METACULUS_ADDRESS = re.compile(r"metaculus\.com", re.IGNORECASE)
# Where a sentence ends inside a line: after . ! or ? and a space (an address
# holds no space, so it is never split).
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _stated(text: str | None) -> str:
    """A question field as the prompts print it: its text, or "not stated"."""
    return text.strip() if isinstance(text, str) and text.strip() else NOT_STATED


def _criteria_for_prompt(question: MetaculusQuestion) -> str:
    """
    The resolution criteria and the fine print, as every prompt holds them
    (R1a), with the reminder that the criteria are not yet satisfied: without
    it a model may treat the question as decided.
    """
    return (
        "This question's outcome will be determined by the specific criteria below. "
        "These criteria have not yet been satisfied:\n"
        f"{_stated(question.resolution_criteria)}\n\n"
        f"Fine print:\n{_stated(question.fine_print)}"
    )


def _today_for_prompt(now: datetime) -> str:
    """Today's date in UTC, for every prompt (R1a). The runner's own clock zone does not count."""
    return f"Today is {now.astimezone(timezone.utc).strftime('%Y-%m-%d')} (UTC)."


def _unit_for_prompt(question: MetaculusQuestion) -> str:
    return _stated(getattr(question, "unit_of_measure", None))


def _bound_messages(question: NumericQuestion | DateQuestion) -> tuple[str, str]:
    """The upper and lower bound in words, with the unit; a missing unit says so."""
    if isinstance(question, NumericQuestion):
        upper_bound_number = (
            question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
        )
        lower_bound_number = (
            question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
        )
        unit = _unit_for_prompt(question)
        unit_text = f" (unit {NOT_STATED})" if unit == NOT_STATED else f" {unit}"
    elif isinstance(question, DateQuestion):
        upper_bound_number = question.upper_bound.date().isoformat()
        lower_bound_number = question.lower_bound.date().isoformat()
        unit_text = ""
    else:
        raise ValueError(f"No bounds on a {type(question).__name__}")
    if question.open_upper_bound:
        upper = f"The question creator thinks the number is likely not higher than {upper_bound_number}{unit_text}."
    else:
        upper = f"The outcome can not be higher than {upper_bound_number}{unit_text}."
    if question.open_lower_bound:
        lower = f"The question creator thinks the number is likely not lower than {lower_bound_number}{unit_text}."
    else:
        lower = f"The outcome can not be lower than {lower_bound_number}{unit_text}."
    return upper, lower


def _without_metaculus_lines(research: str) -> tuple[str, int]:
    """
    The research without its sentences that hold a metaculus.com address,
    and how many went. A line keeps its other sentences; a line left with
    none goes.
    """
    kept: list[str] = []
    dropped = 0
    for line in research.split("\n"):
        if not _METACULUS_ADDRESS.search(line):
            kept.append(line)
            continue
        sentences = _SENTENCE_END.split(line)
        left = [sentence for sentence in sentences if not _METACULUS_ADDRESS.search(sentence)]
        dropped += len(sentences) - len(left)
        if any(sentence.strip() for sentence in left):
            kept.append(" ".join(left))
    return "\n".join(kept), dropped


def _question_tag(question: MetaculusQuestion) -> QuestionTag:
    return QuestionTag(
        question_id=question.id_of_question,
        post_id=question.id_of_post,
        url=question.page_url,
    )


def _on_parity_path() -> bool:
    """
    Whether the code running now is a parity draw or parity's unposted single
    forecast: their calls, and only theirs, are booked under parity's two
    purposes (booked_as, set in _parity_draw and _parity_old_forecast).
    Today's single call, posted or as the fall-back from parity, is not.
    """
    return booked_as.get() in (parity.FORECASTER_PURPOSE, parity.OLD_FORECAST_PURPOSE)


class _ParityLogFilter(logging.Filter):
    """
    Today's forecast code logs each forecast in two lines: its text
    ("Reasoning for URL ..."), then its value ("Forecasted URL ... with
    prediction: ..."). On the parity path each of the two says only that
    it happened: a draw's text ends in its value. (rule) Alex's ruling 10 of
    21 Dec 2026 keeps parity's lines "as long as they never show a
    probability or a draw's value". The text and the value stay in the
    sealed record, and a posted forecast's in its comment.

    A filter on this module's logger, so the forecast functions themselves
    are as they were, for every question type, and off the parity path
    every line is written as before. It never drops a line.
    """

    REASONING = "Reasoning for URL "
    FORECAST = "Forecasted URL "

    def filter(self, record: logging.LogRecord) -> bool:
        if not _on_parity_path():
            return True
        try:
            text = record.getMessage()
        except Exception:
            # A line that cannot be put together is not one to pass on from here.
            text, record.msg, record.args = "", "A log line of a parity call could not be read.", None
        for start, rest in (
            (self.REASONING, "not logged (a parity call)."),
            (self.FORECAST, "read, and its value is not logged (a parity call)."),
        ):
            if text.startswith(start):
                # The address is the line's next word; it holds the post's ID and nothing of the answer.
                address = text[len(start):].split(None, 1)[0].rstrip(":") if text[len(start):].strip() else "?"
                record.msg, record.args = f"{start}{address}: {rest}", None
        return True


logger.addFilter(_ParityLogFilter())


# The bot's own modules that can log while a parity call runs. Their lines
# hold IDs, money, counts, option names and error types; main's two
# forecast lines are rewritten above. "__main__" is main.py run as a script.
_OWN_LOGGERS = frozenset(
    {
        "__main__", "main", "parity", "spend", "metered_llm", "option_parsing", "alerts", "run_log",
        "credit", "ledger", "sealed_ledger", "bot_helpers",
    }
)
PARITY_LIBRARY_LINE = "A line of {name} on a parity call, not shown: it can hold the call's text."


class _ParityLibraryLines:
    """
    A record factory: on the parity path, every log line of a logger that is
    not the bot's own is made, as it is made, into a fixed sentence that names
    its logger, with no arguments, no error and no stack. forecasting-tools
    logs the whole reply it could not parse, a draw's value included, and the
    error of each retry, which holds the reply too: main's filter above sits
    on main's own logger and never sees those lines. A factory holds for every
    handler (the runner's log file, the console, a test's), whatever logger
    the line comes from. (rule) Ruling 10 of 21 Dec 2026: "as long as they
    never show a probability or a draw's value". Off the parity path, as with
    parity off and for today's single call, it makes every line as before.
    """

    def __init__(self, make: Callable[..., logging.LogRecord]) -> None:
        self.make = make

    def __call__(self, name, level, fn, lno, msg, args, exc_info, func=None, sinfo=None, **kwargs):  # type: ignore[no-untyped-def]
        if _on_parity_path() and str(name).split(".", 1)[0] not in _OWN_LOGGERS:
            msg, args, exc_info, sinfo = PARITY_LIBRARY_LINE.format(name=name), None, None, None
        return self.make(name, level, fn, lno, msg, args, exc_info, func, sinfo, **kwargs)


if not isinstance(logging.getLogRecordFactory(), _ParityLibraryLines):
    logging.setLogRecordFactory(_ParityLibraryLines(logging.getLogRecordFactory()))


def _last_forecast_on_metaculus(question: MetaculusQuestion) -> datetime | None:
    try:
        return question.timestamp_of_my_last_forecast
    except ValueError:
        return None


def _close_time_utc(question: MetaculusQuestion) -> datetime | None:
    """When the question is scheduled to close, with its zone (UTC when Metaculus gives none), or None."""
    moment = question.close_time
    if moment is None:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def soonest_to_close_first(
    selected: Sequence[tuple[MetaculusQuestion, str]],
) -> list[tuple[MetaculusQuestion, str]]:
    """
    The questions in the order they close, those with no known close last and
    ties as Metaculus listed them. Metaculus lists the newest first, and the
    bot forecasts one at a time, so after a gap between runs the question with
    the least time left came last: on 30 November 2026 a run found 12 open
    MiniBench questions, took 14 minutes, and could not publish the last one
    (question 47093), which then never got a forecast.
    """
    no_close = datetime.max.replace(tzinfo=timezone.utc)
    return sorted(selected, key=lambda item: _close_time_utc(item[0]) or no_close)


# Degrade before skip is for a question a skip would lose. After the daily cap
# resets (00:00 UTC) the runs need time to reach a question that waited.
DEGRADE_MARGIN_AFTER_RESET = timedelta(hours=2)
# How soon the next run reaches a question this run's budget left behind, in
# the usual case: up to 20 minutes to its start, then the question's place in
# its queue. One that closes sooner gets an error alert of its own.
NEXT_RUN_REACH = timedelta(minutes=45)


def _closes_before_the_cap_resets(question: MetaculusQuestion, now: datetime) -> bool:
    """
    Whether a skip now would lose the question: it is scheduled to close
    before the daily cap resets and the runs after that can reach it. A
    question that stays open longer is skipped today, as before, and gets the
    usual path after the reset; so is one with no known close.
    """
    closes = _close_time_utc(question)
    if closes is None:
        return False
    now = now.astimezone(timezone.utc)
    reset = datetime(now.year, now.month, now.day, tzinfo=timezone.utc) + timedelta(days=1)
    return closes <= reset + DEGRADE_MARGIN_AFTER_RESET


def _refused_outright(error: BaseException) -> bool:
    """
    Whether the site answered and said no to this one request: an HTTP status
    from 400 to 499 other than 429. Anything else (a timeout, no connection,
    429, a 5xx, an error with no response) may be the site itself.
    """
    steps = 0
    current: BaseException | None = error
    while current is not None and steps < 10:
        status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return 400 <= status < 500 and status != 429
        current, steps = current.__cause__, steps + 1
    return False


def _closed_since(question: MetaculusQuestion, started: datetime, now: datetime) -> bool:
    """
    Whether the question's scheduled close passed while the questions before it
    ran. A close already past when the batch started is left to Metaculus,
    which listed the question as open and can move a close.
    """
    closes = _close_time_utc(question)
    return closes is not None and started < closes <= now


def _median_of_option_lists(
    predictions: list[PredictedOptionList],
) -> PredictedOptionList:
    """
    Each option's median across the forecasts, rescaled to sum to 1, with
    the multiple choice guardrail (guardrails.py) applied before the option
    list is built.
    """
    names = [option.option_name for option in predictions[0].predicted_options]
    for prediction in predictions:
        if {option.option_name for option in prediction.predicted_options} != set(names):
            raise ValueError("All forecasts must give the same options")
    medians = []
    for name in names:
        values = [
            option.probability
            for prediction in predictions
            for option in prediction.predicted_options
            if option.option_name == name
        ]
        medians.append(statistics.median(values))
    if sum(medians) <= 0:
        raise ValueError("The option medians sum to zero")
    return guard_option_list(names, medians)


def _split_model_line(reasoning: str) -> tuple[str, str]:
    """Separate the "Model: ..." line that each ensemble forecast starts with."""
    first_line, _, rest = reasoning.partition("\n")
    if not first_line.startswith(_MODEL_MARKER):
        return "unknown model", reasoning
    return first_line.removeprefix(_MODEL_MARKER), rest.lstrip("\n")


def _question_ids_submitted_for(question: MetaculusQuestion) -> list[int]:
    """The Metaculus question IDs that forecasting this question posts to."""
    if isinstance(question, ConditionalQuestion):
        parts = [question.parent, question.child, question.question_yes, question.question_no]
    else:
        parts = [question]
    return [part.id_of_question for part in parts if part.id_of_question is not None]


@dataclass
class _Batch:
    """What one batch of questions has done so far (GlassEarthBot.forecast_questions)."""

    started: datetime
    return_exceptions: bool
    reports: list
    skip_counts: Counter
    posted: int = 0
    failures: int = 0
    left_for_next_run: int = 0
    # Questions this run sent a forecast for (the watchdog's "ours").
    sent: set = field(default_factory=set)
    # Side by side only: said to whenever a question ends.
    changed: asyncio.Condition | None = None
    ended: int = 0
    # Questions of this batch that hold no money yet: not taken up, or taken
    # up and waiting for room (parity's reserve counts them, ruling 35).
    waiting: int = 0

    async def question_ended(self) -> None:
        self.ended += 1
        if self.changed is not None:
            async with self.changed:
                self.changed.notify_all()

    async def wait_for_a_question_to_end(self) -> None:
        if self.changed is None:
            raise RuntimeError("Only questions side by side wait for room")
        seen = self.ended
        async with self.changed:
            await self.changed.wait_for(lambda: self.ended != seen)


# P2's shadow pass (GlassEarthBot.p2_shadow_pass), in minutes before the next
# scheduled forecast run, which waits for this one: no shadow call starts later
# than P2_SHADOW_LAST_START_MINUTES before it (5 for one call's time limit, 3
# for the last writes, the exit and the commit), and the pass is stopped
# P2_SHADOW_STOP_MINUTES before it. No pass when another live forecast run has
# a spend line under P2_SHADOW_GAP_MINUTES before this run began: this run
# then began late, behind it, and the next one may already be waiting. Rules.
P2_SHADOW_LAST_START_MINUTES = 8
P2_SHADOW_STOP_MINUTES = 3
P2_SHADOW_GAP_MINUTES = 10


def p2_shadow_window(began: datetime) -> tuple[datetime, datetime]:
    """
    P2's shadow pass for a run that began at this moment: (no shadow call
    starts after, the pass is stopped at), counted back from the next
    scheduled forecast run (run_budget.next_forecast_start).
    """
    start = next_forecast_start(began)
    return (
        start - timedelta(minutes=P2_SHADOW_LAST_START_MINUTES),
        start - timedelta(minutes=P2_SHADOW_STOP_MINUTES),
    )


@dataclass
class _ShadowItem:
    """
    One question handed over to P2's shadow pass (GlassEarthBot._p2_hand_off):
    its research, today's members' forecasts and the context it ran in (its
    route, the cheaper path or not, its spend tag), then its live record's
    context, payload and time once the live forecast is recorded
    (_p2_capture).
    """

    question: MetaculusQuestion
    research: str
    live: list
    context: Context
    record_context: dict | None = None
    payload: dict | None = None
    recorded_at: str | None = None


def _utc_now() -> datetime:
    """The bot's clock unless one is given (a test replaces this)."""
    return datetime.now(timezone.utc)


class GlassEarthBot(ForecastBot):
    """
    Glass Earth v0, built on FallTemplateBot2026, the Metaculus template bot for
    the Fall 2026 FutureEval Bot Tournament. Changes from the template:
    - Each question gets ensemble_size forecasts (GLASS_EARTH_ENSEMBLE_SIZE,
      1 by default) from the model routing.py picks for it, and the median
      is submitted.
    - Every model call is metered against a hard daily cap (spend.py); a
      question is skipped when what it needs to start (its reservation, from
      the measured cost of a real question) does not fit in what is left of
      the cap, and each question's cost goes in the ledger.
    - Questions are forecast one at a time, so the cap check before each one
      sees everything spent so far, and a second batch that would run
      alongside one already running against the same cap is refused.
    - Market Pulse questions are forecast again on a schedule
      (reforecast.py); FutureEval and MiniBench questions are forecast once.
    - Each model states a base rate from a reference class first, then adjusts
      it for the current evidence.
    - Guardrails (guardrails.py) on every submitted forecast: yes/no held
      between 2% and 98%, every multiple choice option at least 1%, and
      wider tails for numeric, discrete and date questions.
    - The comment states the submitted forecast and how it was combined, and
      the bot will not publish a comment that leaves it out.
    - Every forecast Metaculus accepts is recorded in forecasts/ledger.jsonl,
      sealed until its question closes (see ledger.py and sealed_ledger.py),
      and questions already in the ledger are skipped.

    Notes from the template:
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    def __init__(
        self,
        *,
        run_mode: str = "unknown",
        spend_meter: SpendMeter | None = None,
        ensemble_size: int | None = None,
        high_value_model: bool | None = None,
        question_reservation_usd: Decimal | None = None,
        ledger_key: bytes | None = None,
        alerts: AlertBook | None = None,
        run_budget: RunBudget | None = None,
        fallback_forecaster: str | None = FALLBACK_FROM_ENV,
        degrade_before_skip: bool | None = None,
        read_back: bool | None = None,
        second_lab: bool | None = None,
        code_reader: bool | None = None,
        connection_retry: bool | None = None,
        p2_numeric: str | None = None,
        p2_even_floor: float | None = None,
        p2_shadow_allowance: Decimal | None = None,
        clock: Callable[[], datetime] | None = None,
        parallel_questions: int | None = None,
        max_failed_runs: int | None | str = "from the environment",
        parity_settings: parity.ParitySettings | None = None,
        asknews: asknews_source.AskNewsSource | None | str = "from the environment",
        **kwargs: Any,
    ) -> None:
        # The time now, in UTC. Tests give a fake clock; the watchdog on
        # forecasts accepted (watchdog.py) reads it.
        self.clock: Callable[[], datetime] = clock if clock is not None else _utc_now
        # Comments whose post failed (comments.py): tried again at the end of
        # the run, then kept sealed for the next one. Read-back of what was
        # published is off unless given or set in the environment.
        if read_back is None:
            read_back = read_back_from_env()
        if not isinstance(read_back, bool):
            raise TypeError("read_back must be True or False")
        self.read_back = read_back
        self._read_back_stopped = False
        # A second lab behind research and parsing (L4): off unless given or
        # set in the environment.
        if second_lab is None:
            second_lab = second_lab_from_env()
        if not isinstance(second_lab, bool):
            raise TypeError("second_lab must be True or False")
        self.second_lab = second_lab
        # A yes/no or multiple choice answer's last lines read by code before
        # the parser is asked (plain_reading.py): off unless given or set.
        if code_reader is None:
            code_reader = code_reader_from_env()
        if not isinstance(code_reader, bool):
            raise TypeError("code_reader must be True or False")
        self.code_reader = code_reader
        # A dropped connection tried again (L4): off unless given or set.
        if connection_retry is None:
            connection_retry = connection_retry_from_env()
        if not isinstance(connection_retry, bool):
            raise TypeError("connection_retry must be True or False")
        self.connection_retry = connection_retry
        retry_waits = CONNECTION_RETRY_WAITS if connection_retry else ()
        # P2 numeric (p2_numeric.py): off unless given or set.
        if p2_numeric is None:
            p2_numeric = p2.p2_mode_from_env()
        if not isinstance(p2_numeric, str):
            raise TypeError("p2_numeric must be 'off', 'on' or 'shadow'")
        if p2_numeric not in p2.MODES:
            raise ValueError(f"p2_numeric must be 'off', 'on' or 'shadow', not {p2_numeric!r}")
        self.p2_numeric = p2_numeric
        # The even floor (GLASS_EARTH_P2_EVEN_FLOOR), read only when P2 is on or in shadow.
        if p2_numeric == "off":
            p2_even_floor = numeric.EVEN_FLOOR_DEFAULT
        elif p2_even_floor is None:
            p2_even_floor = p2.p2_even_floor_from_env()
        if isinstance(p2_even_floor, bool) or not isinstance(p2_even_floor, float):
            raise TypeError("p2_even_floor must be 0.01, 0.02 or 0.05")
        if p2_even_floor not in p2.EVEN_FLOORS.values():
            raise ValueError(f"p2_even_floor must be 0.01, 0.02 or 0.05, not {p2_even_floor!r}")
        self._p2_even_floor = p2_even_floor
        # P2's shadow allowance (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), read only
        # while P2 is in shadow: what its calls may spend in a UTC day, apart
        # from the daily cap. None while P2 is off or on.
        if p2_numeric != "shadow":
            p2_shadow_allowance = None
        else:
            if p2_shadow_allowance is None:
                p2_shadow_allowance = p2.p2_shadow_allowance_from_env()
            if isinstance(p2_shadow_allowance, bool) or not isinstance(p2_shadow_allowance, Decimal):
                raise TypeError("p2_shadow_allowance must be Decimal")
            if not p2_shadow_allowance.is_finite() or p2_shadow_allowance < 0:
                raise ValueError(f"p2_shadow_allowance must be an amount of 0 or more, not {p2_shadow_allowance!r}")
        self.p2_shadow_allowance: Decimal | None = p2_shadow_allowance
        # Each question's P2 members' notes, by member, for its ledger record.
        self._p2_notes: dict[int, dict[int, dict[str, Any]]] = {}
        # The type of the call failure that stood P2 down for the run, if any.
        self._p2_stood_down: str | None = None
        # Shadow: the questions handed over for the pass after the run's last
        # live forecast (p2_shadow_pass), by question id, in the order of their
        # live forecasts; what the pass did; and, during the pass, the moment
        # after which no call starts.
        self._p2_items: dict[int, _ShadowItem] = {}
        self._p2_shadow_counts: Counter = Counter()
        self._p2_shadow_skips: Counter = Counter()
        self._p2_start_by: datetime | None = None
        # During the pass: set, and replaced, whenever a member ends, so that a
        # member waiting for the calls in flight to end looks again.
        self._p2_member_ended: asyncio.Event | None = None
        self.pending_comments = PendingComments()
        self._waiting_comments_tried = False
        # (post id, comment text, why it is being tried again)
        # (post, comment, why it failed, its line in the waiting file or None, its question)
        self._comments_to_retry: list[
            tuple[int, str, str, dict[str, Any] | None, MetaculusQuestion | None]
        ] = []
        self._questions_by_post: dict[int, MetaculusQuestion] = {}
        self._accepted_payloads: dict[int, dict[str, Any]] = {}
        # Whether a question the cap has no room for is forecast on the
        # cheaper path before it is skipped (routing.py). Unless given, from
        # the environment.
        if degrade_before_skip is None:
            degrade_before_skip = degrade_from_env()
        if not isinstance(degrade_before_skip, bool):
            raise TypeError("degrade_before_skip must be True or False")
        self.degrade_before_skip = degrade_before_skip
        # The forecaster that takes over when the question's own model gives
        # no usable forecast (routing.py). Unless given, from the
        # environment; None means no fallback.
        self.fallback_forecaster = (
            fallback_forecaster_from_env()
            if fallback_forecaster == FALLBACK_FROM_ENV
            else check_fallback_forecaster(fallback_forecaster)
        )
        # Per question: how many of its forecasts came from the fallback.
        self._fallback_forecasts: dict[int, int] = {}
        # Rested models this bot has already raised an alert for, and how
        # each was rested.
        self._rested_alerted: set[tuple[str, str]] = set()
        # How long this run may keep starting questions (run_budget.py). None
        # means no limit, which is what a bot built outside run() gets.
        self.run_budget = run_budget
        # Every skip and every failed question is an alert, raised inside the
        # run (alerts.py). Unless given, the book follows the run: the
        # committed file for a live run on GitHub Actions, an ignored one
        # otherwise.
        self.alerts = (
            alerts
            if alerts is not None
            else AlertBook(
                run_mode=run_mode,
                dry_run=not kwargs.get("publish_reports_to_metaculus", False),
            )
        )
        # A publishing bot seals each forecast in the public ledger until its
        # question closes, so it needs the ledger key (unless given, from
        # GLASS_EARTH_LEDGER_KEY); without one it stops here. A dry run
        # writes full lines to its own ignored ledger and needs no key.
        self._ledger_key: bytes | None = None
        if kwargs.get("publish_reports_to_metaculus", False):
            self._ledger_key = (
                check_ledger_key(ledger_key) if ledger_key is not None else ledger_key_from_env()
            )
        # Unless given, these come from the environment (routing.py and
        # spend.py), and a value the bot cannot use stops it here, before
        # anything is spent.
        self.ensemble_size = check_ensemble_size(
            ensemble_size if ensemble_size is not None else ensemble_size_from_env()
        )
        if high_value_model is None:
            high_value_model = high_value_model_from_env()
        if not isinstance(high_value_model, bool):
            raise TypeError("high_value_model must be True or False")
        self.high_value_model = high_value_model
        if question_reservation_usd is None:
            question_reservation_usd = question_reservation_from_env()
        if not isinstance(question_reservation_usd, Decimal):
            raise TypeError("question_reservation_usd must be Decimal")
        if not question_reservation_usd.is_finite() or question_reservation_usd <= ZERO:
            raise ValueError("question_reservation_usd must be more than zero")
        self.question_reservation_usd = question_reservation_usd
        # ForecastBot counts its expected predictions from these two, and the
        # cap check assumes one research report per question.
        if kwargs.setdefault("predictions_per_research_report", self.ensemble_size) != self.ensemble_size:
            raise ValueError("predictions_per_research_report must equal the ensemble size")
        if kwargs.setdefault("research_reports_per_question", 1) != 1:
            raise ValueError("Glass Earth runs one research report per question")
        if kwargs.get("metaculus_client") is None:
            kwargs["metaculus_client"] = LedgerClient()
        if kwargs.get("llms") is not None:
            raise ValueError(
                "GlassEarthBot builds its own metered models, so that every call counts against the cap"
            )
        if spend_meter is None:
            log_path, read_paths = spend_log_paths()
            spend_meter = SpendMeter(
                cap_setting=daily_cap_setting_from_env(),
                log_path=log_path,
                read_paths=read_paths,
                run_mode=run_mode,
                dry_run=not kwargs.get("publish_reports_to_metaculus", False),
                side_allowance=side_allowance_from_env(),
            )
        self.meter = spend_meter
        # How many questions run at once (run_budget.py): 1, one at a time as
        # before, unless given or set in the environment.
        if parallel_questions is None:
            parallel_questions = parallel_questions_from_env()
        if (
            isinstance(parallel_questions, bool)
            or not isinstance(parallel_questions, int)
            or not 1 <= parallel_questions <= MAX_PARALLEL_QUESTIONS
        ):
            raise ValueError(f"parallel_questions must be a whole number from 1 to {MAX_PARALLEL_QUESTIONS}")
        self.parallel_questions = parallel_questions
        spend_meter.max_questions_at_once = parallel_questions
        # In how many runs a failing question is tried (None: no limit).
        if max_failed_runs == "from the environment":
            max_failed_runs = max_failed_runs_from_env()
        if max_failed_runs is not None and (
            isinstance(max_failed_runs, bool) or not isinstance(max_failed_runs, int) or max_failed_runs < 1
        ):
            raise ValueError("max_failed_runs must be a whole number from 1, or None")
        self.max_failed_runs = max_failed_runs
        # Empty answers, counted per model across the run (metered_llm.py, L4).
        self.answer_watch = AnswerWatch(on_streak=self._empty_answers)
        kwargs["llms"] = self._metered_llms(spend_meter, self.answer_watch, retry_waits)
        self._second_researcher: MeteredLlm | None = None
        self._second_parser: MeteredLlm | None = None
        if self.second_lab:
            self._second_researcher = MeteredLlm(
                SECOND_RESEARCH_MODEL,
                purpose="researcher_second_lab",
                meter=spend_meter,
                max_tokens=RESEARCH_MAX_TOKENS,
                max_searches=RESEARCH_MAX_SEARCHES,
                search_context_tokens=RESEARCH_SEARCH_CONTEXT_TOKENS,
                timeout=300,
                allowed_tries=2,
                watch=self.answer_watch,
                retry_waits=retry_waits,
            )
            self._second_parser = MeteredLlm(
                SECOND_PARSER_MODEL,
                purpose="parser_second_lab",
                meter=spend_meter,
                max_tokens=HELPER_MAX_TOKENS,
                timeout=120,
                allowed_tries=2,
                watch=self.answer_watch,
                retry_waits=retry_waits,
            )
        # Metered like every other model, so its calls count against the cap.
        self._fallback_llm: MeteredLlm | None = (
            MeteredLlm(
                self.fallback_forecaster,
                purpose="forecaster_fallback",
                meter=spend_meter,
                max_tokens=FORECASTER_MAX_TOKENS,
                timeout=300,
                allowed_tries=2,
                watch=self.answer_watch,
                retry_waits=retry_waits,
                # Held to the same rule as the models it stands in for (_metered_llms).
                whole_answers_only=True,
            )
            if self.fallback_forecaster is not None
            else None
        )
        # The cheaper path's research model, metered too.
        self._degraded_researcher = MeteredLlm(
            DEGRADED_RESEARCH_MODEL,
            purpose="researcher_degraded",
            meter=spend_meter,
            max_tokens=RESEARCH_MAX_TOKENS,
            max_searches=RESEARCH_MAX_SEARCHES,
            search_context_tokens=RESEARCH_SEARCH_CONTEXT_TOKENS,
            timeout=300,
            allowed_tries=2,
            watch=self.answer_watch,
            retry_waits=retry_waits,
        )
        # Parity (parity.py) and the AskNews source (asknews_source.py): both
        # off unless given or set in the environment, and then nothing below
        # is built and no question takes another path.
        # With an ensemble above one, parity is off and every question takes
        # today's path, with an alert (ruling 17). run() has done this before
        # it builds the bot, and said it.
        self.parity, ensemble_clash = parity.fit_to_ensemble(
            parity_settings if parity_settings is not None else parity.settings_from_env(),
            self.ensemble_size,
            ENSEMBLE_SIZE_ENV,
        )
        if ensemble_clash is not None:
            self.alerts.add("setting_ignored", detail=ensemble_clash)
        self._parity_llm: MeteredLlm | None = None
        self._parity_notes: dict[int, dict[str, Any]] = {}
        # A numeric question's unposted single forecast and which of today's tries
        # made it (_forecast_steps), while its draws are made (_parity_predictions).
        self._parity_singles: dict[int, tuple[ReasonedPrediction[PredictionTypes], str]] = {}
        self._parity_history: parity.History | None = None
        self._parity_done: set[int] = set()
        # The quarter of the day's cap that failed draws may book (ruling 8 of
        # 21 Dec 2026): one for the bot, so that questions side by side share
        # it and a draw can wait for another question's draw to end.
        self._draw_room = parity.DrawRoom(self.meter)
        if self.parity.on:
            # One try a draw: a draw that fails is dropped, not made again,
            # also after a dropped connection (no retry_waits, whatever
            # GLASS_EARTH_CONNECTION_RETRY says): the gate counts one worst
            # case a draw (parity.Gate). A draw that ends at its token limit,
            # or gives no answer text, fails once it is booked
            # (whole_answers_only: ruling 5 of 21 Dec 2026, metered_llm.py).
            self._parity_llm = MeteredLlm(
                self.parity.model,
                purpose=parity.FORECASTER_PURPOSE,
                meter=spend_meter,
                max_tokens=PARITY_DRAW_MAX_TOKENS,
                timeout=300,
                allowed_tries=1,
                watch=self.answer_watch,
                retry_waits=(),
                whole_answers_only=True,
                **parity.reasoning_request(self.parity.effort),
            )
        self._asknews: asknews_source.AskNewsSource | None = (
            asknews_source.build(asknews_source.settings_from_env(), spend_meter)
            if isinstance(asknews, str)
            else asknews
        )
        super().__init__(**kwargs)
        unmetered = [
            purpose for purpose, llm in self._llms.items() if not isinstance(llm, MeteredLlm)
        ]
        if unmetered:
            raise ValueError(f"These models are not metered: {unmetered}")
        self.run_mode = run_mode
        self.ledger = ForecastLedger(LEDGER_PATH)
        self.sealed_boxes_path = SEALED_BOXES_PATH
        self.dry_run_ledger = ForecastLedger(DRY_RUN_LEDGER_PATH)
        self._ledger_contexts: dict[int, dict[str, Any]] = {}
        # P2's own models: the route's forecaster models with one try each (the
        # six-percentile path is the retry), kept out of the llms dict so the
        # comment's LLMs line never shows them. None are made while P2 is off.
        # On, they book on the daily cap. At shadow they book on the shadow's
        # own allowance (spend.ShadowAllowance), never on the daily cap, with
        # no empty-answer watch and no connection retry: a book that cannot be
        # made turns the shadow off for the run (p2_shadow_off_why), and the
        # live path is as with the switch off.
        self._p2_llms: dict[str, MeteredLlm] = {}
        self.p2_book: ShadowAllowance | None = None
        self.p2_shadow_off_why: str | None = None
        self.shadow_ledger_path = SHADOW_LEDGER_PATH
        self.shadow_boxes_path = SHADOW_BOXES_PATH
        self.dry_run_shadow_path = DRY_RUN_SHADOW_PATH
        if self.p2_numeric == "shadow":
            try:
                assert self.p2_shadow_allowance is not None
                self.p2_book = ShadowAllowance(
                    allowance=self.p2_shadow_allowance,
                    log_path=spend_meter.log_path,
                    read_paths=spend_meter.read_paths,
                    run_mode=spend_meter.run_mode,
                    dry_run=spend_meter.dry_run,
                    clock=spend_meter.clock,
                )
            except Exception as error:
                self.p2_shadow_off_why = error_kind(error)
                logger.warning(f"P2 shadow: off for this run, its allowance's book was not made ({self.p2_shadow_off_why})")
        if self.p2_numeric == "on" or self.p2_book is not None:
            for name in ("forecaster_default", "forecaster_high_value"):
                self._p2_llms[name] = MeteredLlm(
                    self.get_llm(name, "llm").model,
                    purpose="p2_forecaster",
                    meter=self.p2_book if self.p2_book is not None else spend_meter,
                    max_tokens=FORECASTER_MAX_TOKENS,
                    timeout=300,
                    allowed_tries=1,
                    watch=None if self.p2_book is not None else self.answer_watch,
                    retry_waits=() if self.p2_book is not None else retry_waits,
                )
        self.skipped_not_due: list[str] = []
        if isinstance(self.metaculus_client, LedgerClient):
            self.metaculus_client.on_forecast_accepted = self._record_submitted_forecast
            self.metaculus_client.on_comment_failed = self._comment_failed
            self.metaculus_client.on_comment_accepted = self._comment_accepted
            self.metaculus_client.on_comment_cleaned = self._comment_cleaned
        elif self.publish_reports_to_metaculus:
            raise ValueError(
                "Publishing needs a LedgerClient, so that every submitted forecast is recorded"
            )

    ##################################### ENSEMBLE #####################################

    _PURPOSES = (
        "default",
        "forecaster_default",
        "forecaster_high_value",
        "summarizer",
        "researcher",
        "parser",
    )

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        # Only names the purposes for ForecastBot's checks. The models used are
        # always the metered ones from _metered_llms.
        return {purpose: None for purpose in cls._PURPOSES}

    @staticmethod
    def _metered_llms(
        meter: SpendMeter, watch: AnswerWatch | None = None, retry_waits: tuple[float, ...] = ()
    ) -> dict[str, str | GeneralLlm | None]:
        def forecaster(model: str, purpose: str) -> MeteredLlm:
            # A refused, errored or cut-off reply is a failed try, never a
            # forecast (whole_answers_only: Alex, 24 Dec 2026, metered_llm.py).
            # The next try is then the bot's own (_make_prediction_with).
            return MeteredLlm(
                model,
                purpose=purpose,
                meter=meter,
                max_tokens=FORECASTER_MAX_TOKENS,
                timeout=300,
                allowed_tries=2,
                watch=watch,
                retry_waits=retry_waits,
                whole_answers_only=True,
            )

        default = forecaster(DEFAULT_FORECASTER, "forecaster")
        return {
            "default": default,
            "forecaster_default": default,
            "forecaster_high_value": forecaster(HIGH_VALUE_FORECASTER, "forecaster"),
            "summarizer": MeteredLlm(
                HELPER_MODEL,
                purpose="summarizer",
                meter=meter,
                max_tokens=HELPER_MAX_TOKENS,
                timeout=120,
                allowed_tries=2,
                watch=watch,
                retry_waits=retry_waits,
            ),
            "researcher": MeteredLlm(
                RESEARCH_MODEL,
                purpose="researcher",
                meter=meter,
                max_tokens=RESEARCH_MAX_TOKENS,
                max_searches=RESEARCH_MAX_SEARCHES,
                search_context_tokens=RESEARCH_SEARCH_CONTEXT_TOKENS,
                timeout=300,
                allowed_tries=2,
                watch=watch,
                retry_waits=retry_waits,
            ),
            "parser": MeteredLlm(
                HELPER_MODEL,
                purpose="parser",
                meter=meter,
                max_tokens=HELPER_MAX_TOKENS,
                timeout=120,
                allowed_tries=2,
                watch=watch,
                retry_waits=retry_waits,
            ),
        }

    def _forecaster_llm(self, route: Route | None = None) -> GeneralLlm:
        if _degraded.get() and self._fallback_llm is not None:
            # On the cheaper path the fallback forecaster is the question's model.
            return self._fallback_llm
        route = route if route is not None else _current_route.get()
        if route is not None and route.tier == "high_value":
            return self.get_llm("forecaster_high_value", "llm")
        return self.get_llm("forecaster_default", "llm")

    async def _research_and_make_predictions(
        self, question: MetaculusQuestion
    ) -> ResearchWithPredictions[PredictionTypes]:
        """
        Same as ForecastBot's version, except that each of the ensemble_size
        predictions is labelled with its model (and member number, when there
        is more than one). _aggregate_predictions then takes the median: of
        the probabilities for binary questions, of each option's probability
        for multiple choice, and of the cumulative distributions, point by
        point, for numeric, discrete and date questions. The median of one
        forecast is that forecast.
        """
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        summary_report = await self.summarize_research(question, research)
        research_to_use = (
            summary_report if self.use_research_summary_to_forecast else research
        )
        # Parity (parity.py): the draws from this research text. None with the
        # switch off, and whenever the question gets today's single call below.
        draws = await self._parity_predictions(question, research_to_use)
        if draws is not None:
            if self.p2_numeric == "shadow" and isinstance(question, NumericQuestion):
                # P2's shadow is asked about this question as about any other; the live
                # forecast it is handed is the one posted.
                live = draws
                if self._parity_draws_stand(question):
                    pooled = self._p2_pool(question, [draw.prediction_value for draw in draws])
                    live = [draws[0].model_copy(update={"prediction_value": pooled})]
                self._p2_hand_off(question, research_to_use, live)
            return ResearchWithPredictions(
                research_report=research, summary_report=summary_report, errors=[], predictions=draws
            )

        tasks = [
            self._make_prediction_with(member, question, research_to_use)
            for member in range(1, self.ensemble_size + 1)
        ]
        valid_predictions, errors, exception_group = (
            await self._gather_results_and_exceptions(tasks)
        )
        if errors:
            logger.warning(f"Encountered errors while predicting: {errors}")
        if len(valid_predictions) == 0:
            assert exception_group, "Exception group should not be None"
            self._reraise_exception_with_prepended_message(
                exception_group,
                "Error while running research and predictions",
            )
        if self.p2_numeric == "on" and all(
            isinstance(p.prediction_value, p2.P2NumericDistribution) for p in valid_predictions
        ):
            try:
                self._p2_pool(question, [p.prediction_value for p in valid_predictions])
            except Exception as error:
                # Not expected: each member's own floors passed. Each member
                # runs today's ladder afresh, and today's combination follows.
                logger.warning(f"P2 could not pool the members of {question.page_url}: {error.__class__.__name__}")
                for note in self._p2_notes.get(question.id_of_question, {}).values():
                    if note["result"] == "used":
                        note.update(result="fell_back", reason="floors")
                self._alert("p2_fell_back", question, "the members could not be pooled (floors)")
                tasks = [
                    self._make_prediction_with(member, question, research_to_use, p2_first=False)
                    for member in range(1, self.ensemble_size + 1)
                ]
                valid_predictions, errors, exception_group = (
                    await self._gather_results_and_exceptions(tasks)
                )
                if len(valid_predictions) == 0:
                    assert exception_group, "Exception group should not be None"
                    self._reraise_exception_with_prepended_message(
                        exception_group,
                        "Error while running research and predictions",
                    )
        if self.p2_numeric == "shadow":
            # Handed over, never asked here: P2 is asked after the run's last
            # live forecast (p2_shadow_pass), so nothing of it can hold up a post.
            self._p2_hand_off(question, research_to_use, valid_predictions)
        return ResearchWithPredictions(
            research_report=research,
            summary_report=summary_report,
            errors=errors,
            predictions=valid_predictions,
        )

    async def _make_prediction_with(
        self, member: int, question: MetaculusQuestion, research: str, *, p2_first: bool = True
    ) -> ReasonedPrediction[PredictionTypes]:
        """
        One forecast of the ensemble, on research already paid for. A try
        that fails (the model errors, returns nothing, its reply was refused,
        ended in an error or was cut off at its limit, its answer cannot be
        read, or it gives every option the same probability) is tried
        again on the same research, MAIN_FORECAST_ATTEMPTS times in all, then
        once by the fallback forecaster, and each failed try is an alert.
        When the last try fails this raises: the question gets no forecast
        and a question_failed alert, never a default answer (L3). A refusal
        by the daily cap is never retried. A model the meter has rested (spend.py,
        FAILED_CALL_SHARE) is refused before it is called, so it is not tried
        a second time when the fallback forecaster can take the question.
        """
        _ensemble_member.set(member)
        # P2 (on only): its first ask takes the place of today's first try;
        # any failure falls through to today's tries below, unchanged.
        if self.p2_numeric == "on" and p2_first:
            made = await self._p2_member(member, question, research)
            if made is not None:
                return made
        steps = self._forecast_steps()
        has_fallback = any(kind == "fallback" for _, kind in steps)
        rested = False
        for number, (forecaster, kind) in enumerate(steps, start=1):
            if rested and kind == "main":
                continue
            final = number == len(steps)
            token = _forecaster_override.set(forecaster)
            label = _member_label(self._ensemble_llm().model, member, self.ensemble_size)
            try:
                prediction = await self._make_prediction(question, research)
            except Exception as e:
                # A run well past its budget makes no further try: each can
                # take minutes when a model hangs, and the workflow's time
                # limit would kill the run mid-question (run_budget.py).
                late = self.run_budget is not None and self.run_budget.no_time_for_another_try()
                if final or late or isinstance(e, SpendCapReached) or _caused_by_cap(e):
                    raise RuntimeError(f"{label} failed: {e.__class__.__name__}: {e}") from e
                # The type only: the message can hold model output.
                logger.warning(f"{label} failed on try {number} for {question.page_url}: {e.__class__.__name__}: {e}")
                rested = has_fallback and kind == "main" and _caused_by(e, ModelRested)
                self._alert(
                    "retry_used",
                    question,
                    f"try {number} of {len(steps)} with {_model_label(self._ensemble_llm().model)} "
                    f"failed ({error_kind(e)}); the research is reused"
                    + (" by the fallback forecaster: this model is rested" if rested else ""),
                )
                continue
            finally:
                _forecaster_override.reset(token)
            if kind == "fallback":
                self._note_fallback(question, label)
            return prediction.model_copy(
                update={"reasoning": f"{_MODEL_MARKER}{label}\n\n{prediction.reasoning}"}
            )
        raise AssertionError("unreachable: the last step returns or raises")

    def _forecast_steps(self) -> list[tuple[GeneralLlm | None, str]]:
        """
        The tries one forecast gets, in order, as (model override or None for
        the route's model, kind): the route's model MAIN_FORECAST_ATTEMPTS
        times, then the fallback forecaster once, when there is one.
        """
        steps: list[tuple[GeneralLlm | None, str]] = [(None, "main")] * MAIN_FORECAST_ATTEMPTS
        if _degraded.get():
            # The cheaper path's model is already the fallback forecaster.
            return steps
        if self._fallback_llm is not None:
            steps.append((self._fallback_llm, "fallback"))
        return steps

    def _note_fallback(self, question: MetaculusQuestion, label: str) -> None:
        """A forecast of this question came from the fallback forecaster: count it and say so."""
        self._fallback_forecasts[question.id_of_question] = (
            self._fallback_forecasts.get(question.id_of_question, 0) + 1
        )
        self._alert(
            "fallback_forecaster",
            question,
            f"{_model_label(self._forecaster_llm().model)} gave no usable forecast in "
            f"{MAIN_FORECAST_ATTEMPTS} tries; forecast by {label}",
        )

    def _ensemble_llm(self) -> GeneralLlm:
        override = _forecaster_override.get()
        return override if override is not None else self._forecaster_llm()

    async def _invoke_forecaster(self, prompt: str) -> str:
        """The forecaster's reasoning for a prompt. No text is a failure, said as one, not parsed."""
        reasoning = await self._ensemble_llm().invoke(prompt)
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise EmptyForecast(f"{_model_label(self._ensemble_llm().model)} returned no text")
        return reasoning

    # ------------------------------------------------------------ P2 numeric (p2_numeric.py)

    def _p2_llm(self) -> MeteredLlm:
        """P2's model for the question's route, as _forecaster_llm picks (P2 never runs on the cheaper path)."""
        route = _current_route.get()
        if route is not None and route.tier == "high_value":
            return self._p2_llms["forecaster_high_value"]
        return self._p2_llms["forecaster_default"]

    async def _p2_ask(self, prompt: Any) -> str:
        """One P2 call: a prompt, or the three messages of a re-ask. No text is a failure, said as one."""
        reasoning = await self._p2_llm().invoke(prompt)
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise EmptyForecast(f"{_model_label(self._p2_llm().model)} returned no text")
        return reasoning

    def _p2_question_bounds(self, question: MetaculusQuestion) -> numeric.Bounds | None:
        """
        The question's range when P2 may forecast it, else None: P2 is on or in
        shadow; the question is numeric, not a date, not part of a conditional
        and not on the cheaper path; and p2_numeric.bounds_for gives a range.
        Whether P2 has stood down for the run is _p2_member's to say.
        """
        if self.p2_numeric == "off":
            return None
        if isinstance(question, DateQuestion) or not isinstance(question, NumericQuestion):
            return None
        if getattr(question, "conditional_type", None) is not None or _degraded.get():
            return None
        bounds, _ = p2.bounds_for(question)
        return bounds

    def _p2_late(self) -> bool:
        return self.run_budget is not None and self.run_budget.no_time_for_another_try()

    def _p2_reask_cost(
        self, forecaster_model: str, question_tokens: int, max_tokens: int = FORECASTER_MAX_TOKENS
    ) -> Decimal:
        """
        The worst case of one P2 re-ask: the prompt (its research with the AskNews
        articles, when that source is on), the first answer and the re-ask, at the output
        limit (max_tokens: a parity draw's is its own).
        """
        research_out = math.ceil(RESEARCH_MAX_TOKENS * 4 / 3) + self._news_tokens()
        member_out = math.ceil(max_tokens * 4 / 3)
        return worst_case_call_cost(
            forecaster_model,
            question_tokens + research_out + FORECAST_TEMPLATE_TOKENS + member_out,
            max_tokens,
        )

    def _p2_keep_note(self, question: MetaculusQuestion, note: dict[str, Any]) -> None:
        self._p2_notes.setdefault(question.id_of_question, {})[note["member"]] = note

    def _p2_fell_back(
        self, question: MetaculusQuestion, note: dict[str, Any], shadow: bool, stood_down: str | None = None
    ) -> None:
        """A member P2 did not forecast: its note, and (on only) one alert with a type and a word, never numbers."""
        self._p2_keep_note(question, note)
        if shadow:
            return
        detail = (
            f"P2 stood down for the run after a failed call ({stood_down})"
            if stood_down is not None
            else f"member {note['member']}: {note['reason']}"
        )
        self._alert("p2_fell_back", question, detail)

    async def _p2_member(
        self, member: int, question: MetaculusQuestion, research: str, *, shadow: bool = False
    ) -> ReasonedPrediction[PredictionTypes] | None:
        """
        One member's P2 forecast, labelled as today's ladder labels it, or None
        when P2 does not forecast this member: today's ladder then does (on),
        or its note says why (shadow). It never raises but for a cancellation.
        A call that fails for a reason other than the cap, the shadow's
        allowance or an empty answer stands P2 down for the run. In the shadow
        (p2_shadow_pass) a member is asked only as _p2_shadow_gate allows, and
        a call the allowance refuses is said as "allowance": skipped when it
        was the first ask, so nothing was called, else fell back.
        """
        bounds = self._p2_question_bounds(question)
        if bounds is None:
            return None
        if self._p2_stood_down is not None:
            self._p2_keep_note(question, p2.member_note(member, result="skipped", reason="stood_down"))
            return None
        why = await self._p2_shadow_gate(question) if shadow else "late" if self._p2_late() else None
        if why is not None:
            self._p2_keep_note(question, p2.member_note(member, result="skipped", reason=why))
            return None

        def stands_down(error: BaseException) -> bool:
            return not (p2.caused_by_cap(error) or _caused_by(error, EmptyForecast))

        # Shadow: whether the allowance refused a call (a cap's refusal, so it never stands P2 down).
        refused: list[str] = []

        async def ask(prompt: Any) -> str:
            try:
                return await self._p2_ask(prompt)
            except Exception as error:
                if _caused_by(error, ShadowAllowanceReached):
                    refused.append(type(error).__name__)
                raise

        stood_down: str | None = None
        try:
            prompt = self._p2_forecast_prompt(question, research, bounds)
            result = await p2.ask_member(
                ask,
                prompt,
                numeric.Grid(bounds),
                member=member,
                even_floor=self._p2_even_floor,
                percent=p2.percent_unit(question.unit_of_measure),
                unit_text=question.unit_of_measure or None,
                may_reask=self._p2_window_open if shadow else lambda: not self._p2_late(),
                stands_down=stands_down,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if shadow and _caused_by(error, ShadowAllowanceReached):
                # The allowance refused the first ask before it was made: nothing was called.
                self._p2_keep_note(question, p2.member_note(member, result="skipped", reason="allowance"))
                return None
            reason = "cap" if p2.caused_by_cap(error) else "empty" if _caused_by(error, EmptyForecast) else "call"
            if reason == "call":
                stood_down = self._p2_stood_down = type(error).__name__
            logger.warning(f"P2 gave no forecast for member {member} of {question.page_url}: {reason}")
            self._p2_fell_back(question, p2.member_note(member, result="fell_back", reason=reason), shadow, stood_down)
            return None
        if result.stand_down is not None:
            stood_down = self._p2_stood_down = result.stand_down
        if not result.used:
            note = result.note
            if shadow and refused:
                # The allowance refused the re-ask: said as such; P2 is not stood down.
                note = dict(note, reason="allowance")
            logger.warning(f"P2 gave no forecast for member {member} of {question.page_url}: {note['reason']}")
            self._p2_fell_back(question, note, shadow, stood_down)
            return None
        try:
            prediction = p2.p2_distribution(
                result.submission, question, even_floor=self._p2_even_floor, member_heights=result.heights
            )
        except Exception:
            self._p2_fell_back(question, dict(result.note, result="fell_back", reason="check"), shadow, stood_down)
            return None
        self._p2_keep_note(question, result.note)
        if stood_down is not None and not shadow:
            # This member is used, but its re-ask's failed call stands P2 down for the rest of the run: said here.
            self._alert("p2_fell_back", question, f"P2 stood down for the run after a failed call ({stood_down})")
        label = _member_label(self._forecaster_llm().model, member, self.ensemble_size)
        return ReasonedPrediction(
            prediction_value=prediction, reasoning=f"{_MODEL_MARKER}{label}\n\n{result.reasoning}"
        )

    def _p2_pool(self, question: MetaculusQuestion, predictions: list[Any]) -> Any:
        """The members' P2 forecasts as one (p2_numeric.pooled)."""
        bounds, _ = p2.bounds_for(question)
        if bounds is None:
            raise numeric.DistributionError("This question has no range for P2")
        return p2.pooled(predictions, question, numeric.Grid(bounds), self._p2_even_floor)

    # ------------------------------------------------------------ P2's shadow (GLASS_EARTH_P2_NUMERIC=shadow)

    def _p2_hand_off(
        self, question: MetaculusQuestion, research: str, live: list[ReasonedPrediction[PredictionTypes]]
    ) -> None:
        """
        Shadow: keeps what the pass after the run's last live forecast needs of
        this question (p2_shadow_pass): its research, a copy of today's
        members' forecasts and the context it runs in. Only a question P2 may
        forecast, while the shadow's book exists; the latest hand-off of a
        question wins. No await and no call, and it never raises.
        """
        try:
            if self.p2_book is None or self._p2_question_bounds(question) is None:
                return
            question_id = question.id_of_question
            self._p2_items.pop(question_id, None)
            self._p2_items[question_id] = _ShadowItem(
                question=question, research=research, live=list(live), context=copy_context()
            )
        except Exception as error:
            logger.warning(f"P2 shadow: {question.page_url} was not handed over ({type(error).__name__})")

    def _p2_capture(
        self,
        question_id: int,
        context: dict[str, Any],
        final_forecast: dict[str, Any],
        recorded_at: Any = None,
    ) -> None:
        """
        Shadow: the live record's context, payload and time (its
        recorded_at_utc), once the live forecast is recorded, for P2's record
        apart (_p2_record_shadow). A question whose live forecast is not
        recorded is not asked. Never raises.
        """
        try:
            item = self._p2_items.get(question_id)
            if item is not None:
                item.record_context = copy.deepcopy(dict(context))
                item.payload = copy.deepcopy(dict(final_forecast))
                item.recorded_at = recorded_at if isinstance(recorded_at, str) else None
        except Exception as error:
            logger.warning(f"P2 shadow: the live record of question {question_id} was not kept ({type(error).__name__})")

    def _p2_window_open(self) -> bool:
        """Shadow, during the pass: whether a call may still start (p2_shadow_pass's start_by)."""
        return self._p2_start_by is not None and self.clock() <= self._p2_start_by

    async def _p2_shadow_gate(self, question: MetaculusQuestion) -> str | None:
        """
        Shadow: why a member is not asked, or None. "late": the pass's window
        has closed. "stood_down": the live meter rests P2's model, which the
        live path found failing (spend.py, FAILED_CALL_SHARE). "allowance":
        what is left of today's allowance cannot hold the member's first ask
        and a re-ask, each at its worst case (_p2_reask_cost), with no other
        shadow call in flight. While calls of other questions are in flight,
        each holding its worst case, the member waits for one to end and
        looks again: most cost far less than their worst case.
        """
        question_tokens = estimate_tokens(
            self._get_research_prompt(question, self.get_llm("researcher")) + (question.background_info or "")
        )
        while True:
            if not self._p2_window_open():
                return "late"
            model = self._p2_llm().model
            if self.meter.is_rested(model):
                return "stood_down"
            book = self.p2_book
            if book is None:
                return "allowance"
            if book.can_hold(2 * self._p2_reask_cost(model, question_tokens)):
                return None
            ended = self._p2_member_ended
            if ended is None or book.in_flight <= 0:
                return "allowance"
            await ended.wait()

    def _p2_a_member_ended(self) -> None:
        """Shadow, during the pass: wakes the members waiting for room (_p2_shadow_gate)."""
        ended = self._p2_member_ended
        if ended is not None:
            self._p2_member_ended = asyncio.Event()
            ended.set()

    async def p2_shadow_pass(self, *, start_by: datetime, stop_at: datetime, skip: str | None = None) -> str:
        """
        P2's shadow, after the run's last live forecast, post, comment and spend
        line: P2 is asked about each question handed over (_p2_hand_off) whose
        live forecast was recorded (_p2_capture), in the order they were
        forecast, up to GLASS_EARTH_PARALLEL_QUESTIONS questions at once, each
        question's members one after another and each in the context its live
        question ran in. Its calls are paid from the shadow's own allowance
        (spend.ShadowAllowance), never from the daily cap. No call starts after
        start_by, and the pass is stopped at stop_at (a call cut off is booked
        at its worst case), so it never holds up the next scheduled run; skip,
        when given, says why there is no pass in this run. A question with a
        member asked gets one record apart (_p2_record_shadow). Returns the
        pass's line for the run log. Nothing here changes what the run posted
        or raises an alert, and nothing here raises but a cancellation.
        """
        items = [item for item in self._p2_items.values() if item.payload is not None]
        self._p2_items = {}
        self._p2_shadow_counts = Counter()
        self._p2_shadow_skips = Counter()
        book = self.p2_book
        if book is None:
            return "P2 shadow: no pass in this run: its allowance's book was not made."
        if skip is None and self.clock() > start_by:
            skip = (
                f"its window closed at {start_by:%H:%M} UTC, {P2_SHADOW_LAST_START_MINUTES} minutes before the next "
                "scheduled forecast run"
            )
        if skip is not None:
            return f"P2 shadow: no pass in this run ({len(items)} question(s) handed over): {skip}."
        booked_before = book.booked_this_run
        limit = asyncio.Semaphore(self.parallel_questions)

        async def one(item: _ShadowItem) -> None:
            async with limit:
                await self._p2_shadow_question(item)

        self._p2_start_by = start_by
        self._p2_member_ended = asyncio.Event()
        loop = asyncio.get_running_loop()
        tasks = [loop.create_task(one(item), context=item.context) for item in items]
        stopped = False
        try:
            async with asyncio.timeout(max(0.0, (stop_at - self.clock()).total_seconds())):
                ended = await asyncio.gather(*tasks, return_exceptions=True)
            for result in ended:
                if isinstance(result, Exception):
                    # _p2_shadow_question keeps its own failures; one that got past it is said here, by type only.
                    logger.warning(f"P2 shadow: a question of the pass stopped ({error_kind(result)})")
        except TimeoutError:
            stopped = True
            logger.warning("P2 shadow: the pass reached its hard stop; a call cut off is booked at its worst case")
        finally:
            self._p2_start_by = None
            self._p2_a_member_ended()
            self._p2_member_ended = None
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return self._p2_pass_line(len(items), book.booked_this_run - booked_before, stopped)

    async def _p2_shadow_question(self, item: _ShadowItem) -> None:
        """
        One question of the shadow pass: its members one after another on the
        live question's research, then its would-be CDF (every member used:
        P2's pooled forecast; else the members' mix, today's forecast standing
        for each member that fell back) and its record apart, when a member
        was asked. Nothing here raises but a cancellation.
        """
        question = item.question
        question_id = question.id_of_question
        try:
            members = range(1, self.ensemble_size + 1)
            made: list[ReasonedPrediction[PredictionTypes] | None] = []
            for member in members:
                token = _ensemble_member.set(member)
                try:
                    made.append(await self._p2_member(member, question, item.research, shadow=True))
                finally:
                    _ensemble_member.reset(token)
                    self._p2_a_member_ended()
            notes = self._p2_notes.get(question_id, {})
            for member in members:
                note = notes.get(member, {})
                result = note.get("result")
                if result in ("used", "fell_back"):
                    self._p2_shadow_counts["asked"] += 1
                    self._p2_shadow_counts["used" if result == "used" else "fell_back"] += 1
                else:
                    self._p2_shadow_counts["skipped"] += 1
                    self._p2_shadow_skips[note.get("reason") or "none"] += 1
            if not any(note.get("result") in ("used", "fell_back") for note in notes.values()):
                # No member asked: no record, which would only repeat the live forecast.
                return
            every = all(m is not None for m in made)
            if every:
                would_be = self._p2_pool(question, [m.prediction_value for m in made if m is not None])
            else:
                mix = [
                    (made[i] if made[i] is not None else item.live[i]).prediction_value
                    for i in range(min(len(made), len(item.live)))
                ]
                would_be = await self._aggregate_predictions(mix, question) if mix else None
            cdf = [point.percentile for point in would_be.get_cdf()] if would_be is not None else None
            bounds, _ = p2.bounds_for(question)
            kind = numeric.answer_kind(bounds) if bounds is not None else "percentiles"
            note = p2.question_note(
                "shadow", self._p2_even_floor, list(notes.values()), used=every, cdf=cdf, answer=kind
            )
            self._p2_record_shadow(item, note)
            self._p2_shadow_counts["recorded"] += 1
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning(f"P2 shadow stopped for {question.page_url}: {error.__class__.__name__}")
        finally:
            self._p2_notes.pop(question_id, None)

    def _p2_shadow_path(self) -> Any:
        """Where the shadow's records go: sealed beside the ledger, or a dry run's unsealed file."""
        return self.shadow_ledger_path if self.publish_reports_to_metaculus else self.dry_run_shadow_path

    def _p2_record_shadow(self, item: _ShadowItem, note: dict[str, Any]) -> None:
        """
        Shadow: the question's live record with P2's note, in a file of its
        own (ledger.SHADOW_LEDGER_PATH), never in the ledger. A publishing run
        seals it as _record_submitted_forecast seals the ledger, its box first
        (ledger.SHADOW_BOXES_PATH), so a sealed line never exists without its
        box; a dry run writes it unsealed (ledger.DRY_RUN_SHADOW_PATH). It
        keeps the live record's time: P2 was asked on that forecast's
        research, and F1 takes the forecast standing at a question's close,
        so a question that closes before the pass keeps its note.
        """
        if item.payload is None or item.record_context is None:
            raise ValueError("A shadow record needs the live record")
        entry = ledger_entry(
            question_id=item.question.id_of_question,
            final_forecast=item.payload,
            context=dict(item.record_context, p2=note),
            run_mode=self.run_mode,
        )
        if item.recorded_at is not None:
            entry["recorded_at_utc"] = item.recorded_at
        if not self.publish_reports_to_metaculus:
            entry["dry_run"] = True
            append_json_line(self.dry_run_shadow_path, entry)
            return
        if self._ledger_key is None:
            raise LedgerKeyError(f"Publishing needs the ledger key ({KEY_ENV}) to seal the ledger.")
        sealed = seal_entry(entry, self._ledger_key)
        append_json_line(self.shadow_boxes_path, sealed.box_line)
        append_json_line(self.shadow_ledger_path, sealed.line)

    def _p2_pass_line(self, questions: int, booked: Decimal, stopped: bool) -> str:
        """The shadow pass in one line for the run log: counts, amounts and fixed words only."""
        book = self.p2_book
        assert book is not None
        counts = self._p2_shadow_counts
        why = ""
        if self._p2_shadow_skips:
            why = " (" + ", ".join(f"{reason}: {n}" for reason, n in sorted(self._p2_shadow_skips.items())) + ")"
        stop = ", stopped at its hard stop" if stopped else ""
        book.refresh_day()
        today = (
            f"US${money_display(book.spent_today)} of its US${money_display(book.allowance)} allowance spent today"
            if book.day_unknown is None
            else "what it spent today is unknown, as a spend log could not be read when the UTC day turned"
        )
        return (
            f"P2 shadow: {counts['asked']} member(s) asked, {counts['used']} would have been used, "
            f"{counts['fell_back']} fell back, {counts['skipped']} skipped{why}; {counts['recorded']} of {questions} "
            f"question(s) recorded in {self._p2_shadow_path().as_posix()}{stop}. US${money_display(booked)} booked "
            f"in this run; {today} ({SHADOW_ALLOWANCE_ENV}), apart from the daily cap."
        )

    def _p2_question_note(self, question: MetaculusQuestion, aggregated: Any) -> dict[str, Any] | None:
        """
        The live record's "p2" field: on only, for a question P2 was asked
        about. At shadow the live record has none: P2's note goes in its own
        record (_p2_record_shadow).
        """
        if self.p2_numeric != "on":
            return None
        members = self._p2_notes.get(question.id_of_question)
        if not members:
            return None
        bounds, _ = p2.bounds_for(question)
        kind = numeric.answer_kind(bounds) if bounds is not None else "percentiles"
        return p2.question_note(
            self.p2_numeric,
            self._p2_even_floor,
            list(members.values()),
            used=isinstance(aggregated, p2.P2NumericDistribution),
            cdf=None,
            answer=kind,
        )

    def _p2_rule_text(self, question: MetaculusQuestion, prediction: Any, source: str | None = None) -> str:
        """
        How a P2 forecast was made, for the comment and the ledger. source: where a
        parity forecast's draws came from (parity.draws_source); None for P2's own members.
        """
        model = _model_label(self._forecaster_llm().model)
        tails = []
        if question.open_lower_bound:
            tails.append(f"{_percent(P2_TAIL_FLOOR)} below it")
        if question.open_upper_bound:
            tails.append(f"{_percent(P2_TAIL_FLOOR)} above it")
        tail_text = " and at least " + " and ".join(tails) if tails else ""
        even = f", with {_percent(prediction.even_floor)} of the probability spread evenly over the range"
        bounds, _ = p2.bounds_for(question)
        pmf = bounds is not None and numeric.answer_kind(bounds) == "pmf"
        words = ("a probability for each outcome" if pmf else "eleven percentiles") + (
            " and its chance beyond each open bound" if tails else ""
        )
        if source is not None:
            return (
                f"the mean of {source}, each giving {words}, "
                f"taken point by point along their cumulative distributions{even}{tail_text}."
            )
        if prediction.members == 1:
            return f"1 forecast from {model}, from {words}, submitted as its cumulative distribution{even}{tail_text}."
        return (
            f"the mean of {prediction.members} independent forecasts from {model} ({words}), "
            f"taken point by point along their cumulative distributions{even}{tail_text}."
        )

    @classmethod
    def _format_and_expand_research_summary(
        cls,
        report_number: int,
        report_type: type[ForecastReport],
        predicted_research: ResearchWithPredictions,
    ) -> str:
        # Same as the template's, but names the model behind each forecast.
        forecast_lines = ""
        for forecast in predicted_research.predictions:
            model, _ = _split_model_line(forecast.reasoning)
            readable_prediction = report_type.make_readable_prediction(
                forecast.prediction_value
            )
            forecast_lines += f"*{model}*: {readable_prediction}\n"

        return clean_indents(
            f"""
            ## Report {report_number} Summary
            ### Forecasts
            {forecast_lines}

            ### Research Summary
            {predicted_research.summary_report}
            """
        )

    def _format_forecaster_rationales(
        self, report_number: int, researched_predictions: ResearchWithPredictions
    ) -> str:
        # Same as the template's, but titles each rationale with its model.
        rationales = []
        for forecast in researched_predictions.predictions:
            model, reasoning = _split_model_line(forecast.reasoning)
            sections = MarkdownTree.turn_markdown_into_report_sections(reasoning)
            try:
                modified_content = MarkdownTree.report_sections_to_markdown(sections, 3)
            except Exception as e:
                logger.error(f"Error formatting research report: {e}")
                modified_content = MarkdownTree.report_sections_to_markdown(
                    sections, None
                ).replace("#", "[Hashtag]")
            new_rationale = clean_indents(
                f"""
                ## R{report_number}: {model} reasoning
                {modified_content}
                """
            )
            rationales.append(new_rationale)
        return "\n".join(rationales)

    ##################################### PARITY #####################################
    #
    # The rules are in parity.py. What follows joins them to the bot: the
    # plan when a question starts, the draws, today's single forecast kept
    # unposted, and the note sealed with the posted forecast.

    def _news_tokens(self) -> int:
        """The most tokens the AskNews source's articles add to the research text: 0 when it is off."""
        return asknews_source.most_tokens() if self._asknews is not None else 0

    def _forecast_worst(
        self, question: MetaculusQuestion, model: str, max_tokens: int, *, parsing: bool = True
    ) -> Decimal:
        """
        One forecast with its parsing at its worst case, as _worst_case_question_cost counts a member.
        parsing: False for a numeric draw, which reads its own answer (p2_numeric.read_answer).
        """
        question_tokens = estimate_tokens(
            self._get_research_prompt(question, self.get_llm("researcher"))
            + (question.background_info or "")
        )
        research_out = math.ceil(RESEARCH_MAX_TOKENS * 4 / 3) + self._news_tokens()
        forecast = worst_case_call_cost(
            model, question_tokens + research_out + FORECAST_TEMPLATE_TOKENS, max_tokens
        )
        if not parsing:
            return forecast
        parser = worst_case_call_cost(
            HELPER_MODEL, math.ceil(max_tokens * 4 / 3) + FORECAST_TEMPLATE_TOKENS, HELPER_MAX_TOKENS
        )
        return forecast + self._structure_output_validation_samples * STRUCTURE_OUTPUT_TRIES * parser

    def _parity_plan_for(
        self, question: MetaculusQuestion, route: Route, worst_case: Decimal, degraded: bool, waiting: int
    ) -> parity.Plan | None:
        """
        What parity gives this question, from money and counts only, so that
        arrival order decides and never the question's content. None with
        the switch off and for a type that keeps today's path. `waiting` is
        how many other questions of the batch hold no money yet: not taken
        up, or waiting for room (ruling 35).
        """
        if not self.parity.on:
            return None
        day = self.meter.day
        if self._parity_history is None or self._parity_history.day != day:
            self._parity_history = parity.read_history(self.meter.read_paths, day)
            self._parity_done = set()
        history = self._parity_history
        question_id = question.id_of_question
        done_today = len((history.done_today | self._parity_done) - {question_id})
        if isinstance(question_id, int):
            self._parity_done.add(question_id)
        if not parity.takes_parity(question, self.parity.takes_numeric):
            why = "its type keeps today's path"
            if self.parity.takes_numeric and p2.bounds_for(question)[1] in ("grid", "bounds"):
                why = "P2 has no bounds for its range"
            note(parity.draws_line(
                question_id, question.id_of_post,
                f"0 of {self.parity.draws} draws read: {why}; posted: today's path",
            ))
            return None
        # The bot's own test of high value: it sets the question's cap (answer 6 of
        # 21 Dec 2026, evening: parity.DEFAULT_HIGH_VALUE_MAX_USD) and, for a
        # low-value question, holds back the high-value reserve (ruling 14).
        high = is_high_value(prize_value_usd(question.tournament_slugs, question.question_weight))
        question_cap = self.parity.question_cap(high)
        if degraded:
            # Reading 8: the cap had no room for the usual path, so none for draws.
            return parity.single_plan("the cheaper path keeps today's single call", max_usd=question_cap)
        on_p2 = isinstance(question, NumericQuestion)
        draw_worst = self._forecast_worst(
            question, self.parity.model, PARITY_DRAW_MAX_TOKENS, parsing=not on_p2
        )
        if self.meter.parity_stopped(draw_worst, _question_tag(question)):
            # Ruling 8 of 21 Dec 2026: failed draws have booked their quarter of
            # the day's cap (spend.FAILED_DRAW_SHARE), so this question and every
            # later one today takes today's single call, posted as today.
            return parity.stopped_plan(
                failed=self.meter.failed_draws_today,
                allowance=self.meter.failed_draw_allowance,
                draw_worst=draw_worst,
                max_usd=question_cap,
            )
        to_come = parity.questions_to_come(waiting, history.busiest_day, done_today)
        reserve = history.single_call_price_usd * to_come
        kept = ZERO if high else self.meter.reserve
        # What is left after everything committed, this question on today's
        # path at its worst case, and both amounts kept back (ruling 14).
        room = parity.room_after_reserves(
            cap=self.meter.cap, committed=self.meter.committed, worst_case=worst_case, reserve=reserve, kept=kept
        )
        plan = parity.choose_plan(
            room=room,
            draw_worst=draw_worst,
            old_worst=self._forecast_worst(question, route.model or DEFAULT_FORECASTER, FORECASTER_MAX_TOKENS),
            max_usd=question_cap,
            reserve=reserve,
            to_come=to_come,
            single_call_price=history.single_call_price_usd,
            kept=kept,
            # A high-value question takes the low-value cap's plan where its own cap's gives less.
            low_value_cap=self.parity.question_cap(False) if high else None,
            draws_wanted=self.parity.draws,
            old_wanted=self.parity.old_forecast,
        )
        if on_p2 and plan.draws:
            question_tokens = estimate_tokens(
                self._get_research_prompt(question, self.get_llm("researcher")) + (question.background_info or "")
            )
            plan = replace(plan, reask_worst_usd=self._p2_reask_cost(
                self.parity.model, question_tokens, PARITY_DRAW_MAX_TOKENS
            ))
        held_lower = (
            f"; its own US${money_display(question_cap)} had room for less" if plan.max_usd != question_cap else ""
        )
        logger.info(
            f"Parity for question {question_id} (post {question.id_of_post}): {plan.level} ({plan.why}); room "
            f"US${money_display(room)} after a reserve of US${money_display(reserve)} for {to_come} question(s) "
            f"still to come and US${money_display(kept)} kept for high-value questions; its cap "
            f"US${money_display(plan.max_usd)} ({'high' if high else 'low'} value{held_lower})."
        )
        return plan

    def _parity_draws_stand(self, question: MetaculusQuestion) -> bool:
        """Whether this question's posted forecast is parity's aggregate of its draws."""
        made = self._parity_notes.get(question.id_of_question)
        return made is not None and made["posted"]["source"] == parity.SOURCE_DRAWS

    async def _parity_predictions(
        self, question: MetaculusQuestion, research: str
    ) -> list[ReasonedPrediction[PredictionTypes]] | None:
        """
        The draws of this question that were read, when at least 3 were: they
        are then the question's forecasts, and _aggregate_predictions takes
        parity's median or mean of them. None when the question gets today's
        single call: the switch is off, the plan has no draws, or fewer than
        3 draws were read after the one retry round. The note for the sealed
        record is kept either way. Any other error leaves the question to
        today's single call too, with no paired record: every question gets
        a forecast (ruling 36). A cancelled question stays cancelled.

        A numeric or discrete question whose draws do not stand after today's
        single forecast was made for the pair gets that very forecast here, as
        the one posted: it never gets two different ones.
        """
        plan = _parity_plan.get()
        if plan is None:
            return None
        draws = None
        try:
            draws = await self._parity_draws_for(question, research, plan)
        except Exception as error:
            self._parity_notes.pop(question.id_of_question, None)
            # The type only: the message can hold model output.
            note(parity.draws_line(
                question.id_of_question, question.id_of_post,
                f"its draws are not used: an error parity did not plan for ({type(error).__name__}); "
                "posted: today's single call",
            ))
        single = self._parity_singles.pop(question.id_of_question, None)
        if draws is None and single is not None:
            prediction, kind = single
            if kind == "fallback":
                self._note_fallback(question, _split_model_line(prediction.reasoning)[0])
            return [prediction]
        return draws

    async def _parity_draws_for(
        self, question: MetaculusQuestion, research: str, plan: parity.Plan
    ) -> list[ReasonedPrediction[PredictionTypes]] | None:
        """_parity_predictions with a plan, before its net for errors."""
        question_id = question.id_of_question
        on_p2 = isinstance(question, NumericQuestion)
        # A numeric question's draws: each one's answer as read (p2_numeric.member_note), for the sealed note.
        stated: dict[int, dict[str, Any]] = {}
        timer = asyncio.get_running_loop().time
        began = timer()

        def booked() -> Decimal:
            return self.meter.question_cost(question_id).cap_basis

        gate = parity.Gate(plan, booked)
        run: parity.DrawRun | None = None
        old_cost = ZERO

        async def make_old() -> dict[str, Any]:
            # Today's single forecast, unposted. No draw of this question is
            # running while it is made, so what the question books meanwhile
            # is its cost. Made before the note exists, so
            # _aggregate_predictions treats it as today's forecast.
            nonlocal old_cost
            before = booked()
            try:
                return await self._parity_old_forecast(question, research, plan, gate, timer)
            finally:
                gate.old_settled = True
                old_cost += booked() - before

        if plan.draws:
            run = await parity.run_draws(
                plan=plan,
                gate=gate,
                make_draw=lambda number: (
                    self._parity_numeric_draw(question, research, number, gate, stated)
                    if on_p2
                    else self._parity_draw(question, research, number)
                ),
                refusal_of=_meter_refusal,
                timer=timer,
                # Ruling 6 of 21 Dec 2026: room for it before draws 4 and 5 (parity.Gate).
                make_old=make_old if plan.old_forecast else None,
                # Ruling 8: each draw needs its place in the failed draws' quarter.
                room=self._draw_room,
                needs_three=on_p2,
            )
        stands = run is not None and run.stands
        not_pooled: str | None = None
        if on_p2 and stands:
            # Tried before anything rests on the draws: a mean P2's floors or check
            # refuse leaves the question to today's path.
            assert run is not None
            try:
                self._p2_pool(question, [draw.prediction.prediction_value for draw in run.read])
            except Exception as error:
                stands, not_pooled = False, type(error).__name__
        if question_id in self._parity_singles and not stands:
            old: dict[str, Any] = {
                "made": False, "why": "the posted forecast is today's single forecast, made between the draws"
            }
        elif run is not None and run.old is not None:
            # Made between the draws, once three were read (parity.run_draws).
            old = run.old
        elif not stands:
            old = {"made": False, "why": "the posted forecast is today's single call"}
        elif not self.parity.old_forecast:
            old = {"made": False, "why": f"switched off ({parity.OLD_FORECAST_ENV})"}
        elif not plan.old_forecast:
            old = {"made": False, "why": "dropped by the plan"}
        elif run is not None and run.limited in parity.LIMITS_THAT_DROP_OLD:
            # The day's money stopped the draws: the unposted forecast is left out too.
            old = {"made": False, "why": run.limited, "tries": 0}
        else:
            # Also when the question's own cap or plan stopped the draws: finding
            # 6 of 20 Dec 2026 was that this forecast was dropped then, and so
            # never made (parity.py, ruling 6). Each try still needs its room.
            old = await make_old()
        after_all = booked()
        self._parity_notes[question_id] = parity.note(
            settings=self.parity,
            plan=plan,
            run=run,
            source=parity.SOURCE_DRAWS if stands else parity.SOURCE_SINGLE,
            old=old,
            cost_usd={
                "before_the_draws": gate.base,
                parity.FORECASTER_PURPOSE: after_all - gate.base - old_cost,
                parity.OLD_FORECAST_PURPOSE: old_cost,
            },
            seconds=timer() - began,
        )
        for draw_note in self._parity_notes[question_id]["draws"]:
            if draw_note["n"] in stated:
                draw_note["answer"] = stated[draw_note["n"]]
        if not_pooled is not None:
            self._parity_notes[question_id]["not_pooled"] = not_pooled
        predictions = None
        if stands:
            assert run is not None
            predictions = [draw.prediction for draw in run.read]
            # The posted forecast is parity's aggregate of these
            # (_aggregate_predictions). Made once here as well, so that draws it
            # cannot take fall back under the net above, not fail the question.
            await self._aggregate_predictions([prediction.prediction_value for prediction in predictions], question)
        # Fewer draws read than the setting asks (five unless set): the run says why, by IDs (ruling 15).
        why = parity.why_fewer_draws(plan, run, self.parity.draws)
        if not_pooled is not None:
            assert run is not None
            why = (
                f"{len(run.read)} of {self.parity.draws} draws read, but they could not be pooled ({not_pooled}); "
                "posted: today's single call"
            )
        if why is not None:
            note(parity.draws_line(question_id, question.id_of_post, why))
        # The unposted single forecast dropped whole: the run says so, by its error type (answer 4).
        no_pair = parity.why_no_pair(old)
        if no_pair is not None:
            note(parity.draws_line(question_id, question.id_of_post, no_pair))
        return predictions

    async def _parity_draw(
        self, question: MetaculusQuestion, research: str, number: int
    ) -> ReasonedPrediction[PredictionTypes]:
        """
        One draw: today's forecast prompt and today's parsing, answered by the
        parity model at the draws' reasoning effort (parity.DRAW_EFFORT) and
        token limit (PARITY_DRAW_MAX_TOKENS). Each draw runs in its
        own task, so what is set here holds for this draw only. Its calls,
        the parsing included, are booked under parity_forecaster (reading 4).
        """
        _forecaster_override.set(self._parity_llm)
        booked_as.set(parity.FORECASTER_PURPOSE)
        parity.start_draw()
        prediction = await self._make_prediction(question, research)
        label = parity.draw_label(self.parity.model_label, number)
        return prediction.model_copy(
            update={"reasoning": f"{_MODEL_MARKER}{label}\n\n{prediction.reasoning}"}
        )

    async def _parity_numeric_draw(
        self,
        question: NumericQuestion,
        research: str,
        number: int,
        gate: parity.Gate,
        stated: dict[int, dict[str, Any]],
    ) -> ReasonedPrediction[PredictionTypes]:
        """
        One draw of a numeric or discrete question: P2's member
        (p2_numeric.ask_member: its prompt, its reading, its one re-ask and its
        floors) answered by the parity model as _parity_draw's is, its calls
        booked under parity_forecaster. The re-ask is made only when its worst
        case fits every limit (parity.Gate.start_reask) and its own messages cost
        no more at worst than that. `stated` keeps the
        answer as read, for the sealed note only. Nothing here is logged but by
        an error's type, and nothing of P2's own is touched: a draw that fails
        never stands P2 down, rests nothing and raises no alert.
        """
        _forecaster_override.set(self._parity_llm)
        booked_as.set(parity.FORECASTER_PURPOSE)
        bounds, _ = p2.bounds_for(question)
        if bounds is None:
            raise numeric.DistributionError("This question has no range for P2")
        slot = current_draw.get()
        reask_errors: list[Exception] = []
        asked = 0

        async def ask(prompt: Any) -> str:
            nonlocal asked
            asked += 1
            held = gate.plan.reask_worst_usd
            if asked > 1 and (held is None or self._parity_llm.worst_case_for_prompt(prompt) > held):
                # The gate held less than this call could be booked at (finding 1 of 22 Dec 2026: text that is not Latin).
                raise p2.ReaskNotMade
            try:
                return await self._invoke_forecaster(prompt)
            except Exception as error:
                if asked > 1:
                    reask_errors.append(error)
                raise

        result = await p2.ask_member(
            ask,
            self._p2_forecast_prompt(question, research, bounds),
            numeric.Grid(bounds),
            member=number,
            even_floor=self._p2_even_floor,
            percent=p2.percent_unit(question.unit_of_measure),
            unit_text=question.unit_of_measure or None,
            may_reask=lambda: not self._p2_late() and gate.start_reask(
                number, lambda worst: slot is None or self._draw_room.widen(slot, worst)
            ),
            stands_down=lambda error: False,
        )
        stated[number] = {key: value for key, value in result.note.items() if key != "member"}
        if not result.used:
            if reask_errors:
                # The re-ask's own error says why, and a refusal by the meter stops the draws (_meter_refusal).
                raise reask_errors[0]
            raise parity.DrawNotUsed("The draw's answer could not be used")
        prediction = p2.p2_distribution(
            result.submission, question, even_floor=self._p2_even_floor, member_heights=result.heights
        )
        label = parity.draw_label(self.parity.model_label, number)
        return ReasonedPrediction(
            prediction_value=prediction, reasoning=f"{_MODEL_MARKER}{label}\n\n{result.reasoning}"
        )

    async def _parity_old_forecast(
        self,
        question: MetaculusQuestion,
        research: str,
        plan: parity.Plan,
        gate: parity.Gate,
        timer: Callable[[], float],
    ) -> dict[str, Any]:
        """
        Today's single forecast from the same research, never posted: the
        route's model with today's tries (_forecast_steps), each try only if
        the per-question cap and the plan still have room for it. Its calls
        are booked under parity.OLD_FORECAST_PURPOSE. It raises no alert and never
        fails the question: what happened goes in the note.

        (rule) Alex's answer 4 of 21 Dec 2026, evening: "Yes: drop a cut-off
        reply for the unposted single forecast too. That question then has
        no pair." So its model's reply is held to the draws' rule
        (metered_llm.whole_answers_from): one that ended at its token limit,
        or that holds no answer text, is dropped. No value from it is used,
        it never reaches the parsing, its money stays booked, it is not tried
        again, and the note holds no forecast but why, by the error's type
        (CutOffAtLimit, NoAnswerText). Its parsing is read as it always was.
        A reply that was refused or ended in an error is a failed try, as it
        is for today's single call when that is the posted forecast (Alex,
        24 Dec 2026): the next of today's tries is made.

        A numeric or discrete question's is kept whole, labelled as today's path
        labels it, for the case where the draws then do not stand
        (_parity_singles, _parity_predictions).
        """
        started = timer()
        tries = 0
        last = "no try"
        purpose = booked_as.set(parity.OLD_FORECAST_PURPOSE)
        try:
            for forecaster, kind in self._forecast_steps():
                refusal = gate.refusal(plan.old_worst_usd)
                if refusal is not None:
                    return {"made": False, "why": refusal, "tries": tries}
                tries += 1
                override = _forecaster_override.set(forecaster)
                # Answer 4: this model's reply is dropped whole as a draw's is; its parsing is not.
                whole = whole_answers_from.set(self._ensemble_llm())
                model_id = self._ensemble_llm().model
                try:
                    model = _model_label(model_id)
                    prediction = await self._make_prediction(question, research)
                    value = await self._aggregate_predictions([prediction.prediction_value], question)
                except Exception as error:
                    # The type only: the message can hold model output.
                    logger.warning(f"Parity: the unposted single forecast failed on try {tries}: {type(error).__name__}")
                    refusal = _meter_refusal(error)
                    if refusal is not None:
                        return {"made": False, "why": refusal, "tries": tries}
                    dropped = dropped_reply(error)
                    if dropped is not None:
                        # No value, no other try: the question has no pair (answer 4).
                        return {"made": False, "why": dropped, "tries": tries}
                    last = type(error).__name__
                    continue
                finally:
                    whole_answers_from.reset(whole)
                    _forecaster_override.reset(override)
                if isinstance(question, NumericQuestion):
                    label = _member_label(model_id, 1, self.ensemble_size)
                    kept = prediction.model_copy(
                        update={"reasoning": f"{_MODEL_MARKER}{label}\n\n{prediction.reasoning}"}
                    )
                    self._parity_singles[question.id_of_question] = (kept, kind)
                return {
                    "made": True,
                    "forecast": parity.forecast_values(value),
                    "model": model,
                    "tries": tries,
                    "seconds": round(timer() - started, 1),
                }
            return {"made": False, "why": f"failed ({last})", "tries": tries}
        finally:
            booked_as.reset(purpose)

    def _parity_seal(
        self, question: MetaculusQuestion, context: dict[str, Any], aggregated_prediction: PredictionTypes
    ) -> None:
        """
        Puts the question's parity note in what the ledger is told (the
        "parity" field of its sealed line). When the draws stand, the record
        names the parity model as the forecaster and the dropped draws as the
        ones without a forecast.
        """
        made = self._parity_notes.get(question.id_of_question)
        if made is None:
            return
        made["posted"]["forecast"] = parity.forecast_values(aggregated_prediction)
        context["parity"] = made
        if made["posted"]["source"] == parity.SOURCE_DRAWS:
            context["forecaster_model"] = self.parity.model_label
            context["models_without_forecast"] = [
                parity.draw_label(self.parity.model_label, draw["n"])
                for draw in made["draws"]
                if draw["outcome"] == "failed"
            ]

    ##################################### COMMENT #####################################

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        if (self.p2_numeric == "on" or self.parity.takes_numeric) and predictions and all(
            isinstance(p, p2.P2NumericDistribution) for p in predictions
        ):
            # Every member is P2's, or every one a numeric parity draw (made on
            # P2's path): their mean, with P2's floors once (shown before that it can be made:
            # _research_and_make_predictions, _parity_draws_for).
            return self._p2_pool(question, predictions)
        if self._parity_draws_stand(question):
            # Parity's own rule and bounds (parity.py), not the ones below.
            return parity.aggregate(question, predictions)
        if isinstance(question, MultipleChoiceQuestion):
            # The template averages; Glass Earth takes the median, like the
            # other question types (already floored, see the function).
            aggregated = _median_of_option_lists(predictions)  # type: ignore[arg-type]
        else:
            # Binary: the median (forecasting-tools). Numeric, discrete and
            # date: the median of the cumulative distributions, point by point.
            aggregated = await super()._aggregate_predictions(predictions, question)
        if isinstance(question, BinaryQuestion):
            # The comment shows the final probability to two decimal places of a
            # percent. Rounding to match means the comment states exactly the
            # value that is submitted.
            aggregated = round(aggregated, 4)
        # The guardrails (guardrails.py) on the combined forecast of every
        # type, the parts of a conditional one included. What this returns is
        # what the comment states, the ledger records and Metaculus is sent.
        return apply_guardrails(aggregated)

    def _combination_rule(self, question: MetaculusQuestion, prediction: Any = None) -> str:
        if self._parity_draws_stand(question):
            made = self._parity_notes[question.id_of_question]
            read, tried = made["draws_read"], sum(1 for d in made["draws"] if d["outcome"] != "not started")
            if isinstance(question, NumericQuestion):
                return self._p2_rule_text(question, prediction, parity.draws_source(self.parity, read, tried))
            return parity.combination_rule(question, self.parity, read, tried)
        if self.p2_numeric != "off" and isinstance(prediction, p2.P2NumericDistribution):
            return self._p2_rule_text(question, prediction)
        model = _model_label(self._forecaster_llm().model)
        binary_guardrail = f"held between {_percent(BINARY_MIN)} and {_percent(BINARY_MAX)}"
        option_guardrail = ""
        if isinstance(question, MultipleChoiceQuestion):
            floor = multiple_choice_floor(len(question.options))
            option_guardrail = f", with every option at least {_percent(floor)}"
        numeric_guardrail = ""
        if isinstance(question, (NumericQuestion, DateQuestion)):
            numeric_guardrail = _numeric_guardrail_text(
                question.open_lower_bound, question.open_upper_bound
            )
        # A forecast the fallback forecaster made is named as such: the
        # comment and the ledger never credit a model with another's forecast.
        from_fallback = self._fallback_forecasts.get(question.id_of_question, 0)
        fallback = _model_label(self.fallback_forecaster or "")
        # So is a question forecast on the cheaper path (degrade before skip).
        cheaper_path = (
            f" on the cheaper path (the daily cap had no room for {_model_label(DEFAULT_FORECASTER)}; "
            f"research by {_model_label(DEGRADED_RESEARCH_MODEL)})"
            if _degraded.get()
            else ""
        )
        if self.ensemble_size == 1:
            # One forecast: say so, rather than "the median of 1".
            source = f"1 forecast from {model}"
            if from_fallback:
                source = f"1 forecast from {fallback}, the fallback forecaster ({model} gave no usable forecast)"
            source += cheaper_path
            if isinstance(question, BinaryQuestion):
                return f"{source}, {binary_guardrail}."
            if isinstance(question, MultipleChoiceQuestion):
                return (
                    f"{source}, its option probabilities rescaled to sum to 100%{option_guardrail}; "
                    "an equal split is never sent."
                )
            if isinstance(question, (NumericQuestion, DateQuestion)):
                return f"{source}, submitted as its cumulative distribution{numeric_guardrail}."
            return (
                f"{source}, submitted through the forecasting-tools method for this question type, "
                f"each yes/no part {binary_guardrail}."
            )
        source = f"{self.ensemble_size} independent forecasts from {model}"
        if from_fallback:
            source += f" ({from_fallback} of them from the fallback forecaster {fallback})"
        source += cheaper_path
        if isinstance(question, BinaryQuestion):
            return f"the median of {source}, each {binary_guardrail}."
        if isinstance(question, MultipleChoiceQuestion):
            return (
                f"the median of each option's probability across {source}, "
                f"rescaled to sum to 100%{option_guardrail}; an equal split is never sent."
            )
        if isinstance(question, (NumericQuestion, DateQuestion)):
            return (
                f"the median of {source}, taken point by point along their "
                f"cumulative distributions{numeric_guardrail}."
            )
        return (
            f"the forecasting-tools method for this question type, applied to {source}, "
            f"each yes/no part {binary_guardrail}."
        )

    @staticmethod
    def _outcome_line(question: MetaculusQuestion, outcome: str, cost: str | None = None) -> str:
        return question_line(question.id_of_question, question.page_url, question.id_of_post, outcome, cost)

    def _alert(self, kind: str, question: MetaculusQuestion | None, detail: Any = None) -> None:
        """
        One alert about a question (alerts.py), or about the run when the
        question is None. The detail must hold no question text and no model
        output: a type, an amount, a model's name.
        """
        self.alerts.add(
            kind,
            question_id=question.id_of_question if question is not None else None,
            post_id=question.id_of_post if question is not None else None,
            url=question.page_url if question is not None else None,
            detail=detail,
        )

    def _watch_forecasts(self, questions: Sequence[MetaculusQuestion], sent: set[int]) -> None:
        """
        The watchdog on forecasts accepted (watchdog.py): each open question
        of this listing that opened an hour or more ago and has no forecast
        from us (on Metaculus, in the ledger, or sent in this run) raises
        forecast_overdue, an error, once a day per question. It is for the
        misses nothing else names: a question that already has an error
        alert in this run (skipped by the cap, failed, closing soon, or a
        once-a-day one such as question_given_up raised again) gets no
        second one. It reads only what the run already holds: no request,
        no spending.
        """
        named = {
            alert.question_id
            for alert in [*self.alerts.alerts, *self.alerts.raised_earlier_today]
            if alert.level == "error" and alert.question_id is not None
        }
        try:
            in_ledger = self.ledger.question_ids()
        except Exception as error:  # the watchdog must never stop a run
            logger.warning(f"Watchdog: the ledger could not be read ({type(error).__name__})")
            in_ledger = set()
        watched: list[WatchedQuestion] = []
        by_id: dict[int, MetaculusQuestion] = {}
        for question in questions:
            if question.state is not None and question.state != QuestionState.OPEN:
                continue
            question_id = question.id_of_question
            if not isinstance(question_id, int) or question_id in named:
                continue
            opened = question.open_time
            if opened is not None and opened.tzinfo is None:
                opened = opened.replace(tzinfo=timezone.utc)
            by_id[question_id] = question
            watched.append(
                WatchedQuestion(
                    question_id=question_id,
                    post_id=question.id_of_post,
                    url=question.page_url,
                    opened=opened,
                    ours=bool(question.already_forecasted)
                    or question_id in in_ledger
                    or question_id in sent,
                )
            )
        for late in overdue(watched, self.clock()):
            self._alert("forecast_overdue", by_id[late.question.question_id], late.detail())

    def _cost_text(self, question: MetaculusQuestion) -> str:
        cost = self.meter.question_cost(question.id_of_question)
        if cost.unknown_calls:
            return (
                f"Unknown ({cost.unknown_calls} of {cost.calls} model calls had no reported cost; "
                f"at least US${money_text(cost.known)})"
            )
        return f"US${money_text(cost.known)} over {cost.calls} model calls"

    def _create_comment(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        """
        The template's comment layout, plus a line saying how the model forecasts
        were combined. The comment is built from the same aggregated prediction
        that is submitted, and this refuses to return a comment that does not
        state it, so the published comment always matches the forecast.
        """
        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        final_prediction = report_type.make_readable_prediction(aggregated_prediction)

        all_summaries = []
        all_core_research = []
        all_forecaster_rationales = []
        for i, collection in enumerate(research_prediction_collections):
            all_summaries.append(
                self._format_and_expand_research_summary(i + 1, report_type, collection)
            )
            all_core_research.append(self._format_main_research(i + 1, collection))
            all_forecaster_rationales.append(
                self._format_forecaster_rationales(i + 1, collection)
            )
        combined_summaries = "\n".join(all_summaries)
        combined_research_reports = "\n".join(all_core_research)
        combined_rationales = "\n".join(all_forecaster_rationales)

        disabled = "extra_metadata_in_explanation is disabled"
        show_metadata = self.extra_metadata_in_explanation
        # The bot's own meter, not litellm's estimate: OpenRouter's reported
        # cost where it gives one (see spend.py).
        cost = self._cost_text(question) if show_metadata else disabled
        time_spent = (
            f"{round(time_spent_in_minutes, 2)} minutes" if show_metadata else disabled
        )
        llms = self.make_llm_dict() if show_metadata else disabled
        bot_name = self.__class__.__name__ if show_metadata else disabled
        question_line = question.question_text
        if question.group_question_option:
            question_line += f" (sub-question: {question.group_question_option})"
        comment = clean_indents(
            f"""
            # SUMMARY
            *Question*: {question_line}
            *Final Prediction*: {final_prediction}
            *How the final prediction was made*: {self._combination_rule(question, aggregated_prediction)}
            *Total Cost*: {cost}
            *Time Spent*: {time_spent}
            *LLMs*: `{llms}`
            *Bot Name*: {bot_name}

            {combined_summaries}

            # RESEARCH
            {combined_research_reports}

            # FORECASTS
            {combined_rationales}
            """
        )
        max_comment_size = 150000
        if len(comment) > max_comment_size:
            comment = (
                comment[: max_comment_size - 200]
                + "\n\n---\n\nThe comment was too long and has been cut short."
            )
        # clean_indents may change leading spaces, so compare without them.
        stated = " ".join(f"*Final Prediction*: {final_prediction}".split())
        if stated not in " ".join(comment.split()):
            raise ValueError(
                "The comment does not state the final prediction, so nothing will be published"
            )
        return comment

    ##################################### LEDGER #####################################

    def _select_questions(
        self, questions: Sequence[MetaculusQuestion]
    ) -> tuple[list[tuple[MetaculusQuestion, str]], list[tuple[MetaculusQuestion, str]]]:
        """
        The questions to forecast now, each with the reason, and the others,
        each with why it was skipped (one of run_log.SKIP_REASONS).
        - Only open questions: a group can hold closed or upcoming
          sub-questions next to open ones.
        - Market Pulse (a re-forecast policy): forecast when due.
        - Otherwise, with skip_previously_forecasted_questions: once only,
          skipping anything Metaculus says was forecast and anything already
          in the ledger (a second guard next to the template's check).
        """
        now = datetime.now(timezone.utc)
        ledger_times = self.ledger.last_recorded_at()
        # Any line at all counts for the one-forecast rule, even an unreadable time.
        in_ledger = self.ledger.question_ids()
        selected: list[tuple[MetaculusQuestion, str]] = []
        skips: list[tuple[MetaculusQuestion, str]] = []
        already = 0
        for question in questions:
            if question.state is not None and question.state != QuestionState.OPEN:
                logger.info(
                    f"Not forecasting {question.page_url} ({question.group_question_option}): it is {question.state.value}"
                )
                skips.append((question, "not open"))
                continue
            policy = policy_for(question.tournament_slugs)
            if policy is not None:
                last = latest(
                    _last_forecast_on_metaculus(question),
                    ledger_times.get(question.id_of_question or -1),
                )
                due, reason = forecast_due(
                    now=now,
                    close_time=question.close_time,
                    last_forecast_at=last,
                    policy=policy,
                )
                if not due:
                    self.skipped_not_due.append(f"{question.page_url}: {reason}")
                    logger.info(f"Not forecasting {question.page_url} yet, {reason}")
                    skips.append((question, "not due"))
                    continue
                if self._given_up(question):
                    skips.append((question, "failed before"))
                    continue
                selected.append((question, reason))
            elif self.skip_previously_forecasted_questions:
                if question.already_forecasted or question.id_of_question in in_ledger:
                    already += 1
                    skips.append((question, "already forecast"))
                    continue
                if self._given_up(question):
                    skips.append((question, "failed before"))
                    continue
                selected.append((question, "first forecast"))
            else:
                if self._given_up(question):
                    skips.append((question, "failed before"))
                    continue
                selected.append((question, "forecast on request (re-forecasting allowed here)"))
        if already:
            logger.info(
                f"Skipping {already} questions already forecast (on Metaculus or in the ledger)"
            )
        return selected, skips

    def _fits_whole(self, question: MetaculusQuestion, route: Route, worst_case: Decimal | None = None) -> bool:
        """
        With several questions at once: whether this one fits whole in what
        is left of the cap, counting the running ones at their worst case:
        its own calculated worst case with the route's models, and the
        reserve too unless it is high value. One that fits only on its
        reservation (the rule with one at a time) runs with nothing beside it.
        Always false with one at a time.
        """
        if self.parallel_questions <= 1 or route.action == "skip":
            return False
        if worst_case is None:
            worst_case = self._worst_case_question_cost(question, route.model or DEFAULT_FORECASTER)
        high = is_high_value(prize_value_usd(question.tournament_slugs, question.question_weight))
        keep = ZERO if high else self.meter.reserve
        return self.meter.committed + worst_case + keep <= self.meter.cap

    def _given_up(self, question: MetaculusQuestion) -> bool:
        """
        With GLASS_EARTH_MAX_FAILED_RUNS set: a question that failed in that
        many runs in the last 24 hours (its question_failed lines in the
        alerts file), not for an outage (run_budget.OUTAGE_ERRORS), is not
        tried again while that holds, and says so once a day
        (question_given_up). Unset: never.
        """
        if self.max_failed_runs is None or not isinstance(question.id_of_question, int):
            return False
        failed_runs = self.alerts.failures_counted(
            question.id_of_question, since=self.clock() - FAILED_RUNS_WINDOW, ignore=OUTAGE_ERRORS
        )
        if failed_runs < self.max_failed_runs:
            return False
        self._alert(
            "question_given_up",
            question,
            f"it failed in {failed_runs} runs in the last 24 hours, not for an outage, and "
            f"{MAX_FAILED_RUNS_ENV} is {self.max_failed_runs}; it is not tried again while that holds",
        )
        return True

    @staticmethod
    def _forecasts_per_member(question: MetaculusQuestion) -> int:
        # A conditional question forecasts up to 4 linked questions per member.
        return 4 if isinstance(question, ConditionalQuestion) else 1

    def _question_reservation(self, question: MetaculusQuestion) -> Decimal:
        """
        What an Opus question needs left of the cap to start: the reservation
        per forecast (twice the measured cost of one real question; see
        QUESTION_RESERVATION_USD in spend.py) times its forecasts, counted
        like the worst case below: one per member of the ensemble, and 4 per
        member for a conditional question.
        """
        return (
            self.question_reservation_usd
            * self.ensemble_size
            * self._forecasts_per_member(question)
        )

    def _worst_case_question_cost(
        self, question: MetaculusQuestion, forecaster_model: str, research_model: str = RESEARCH_MODEL
    ) -> Decimal:
        """
        The most forecasting this question could cost: every call at its
        output limit, every retry used, and one forecast (with its parsing)
        per member of the ensemble. Calculated from MODEL_PRICES. The cap
        check before a Fable question counts it. For an Opus question the
        check counts the reservation (_question_reservation) instead; this
        then sets how far past the cap the question may go once it has
        started (worst case minus reservation), and is recorded for
        information when the question is skipped.
        """
        question_tokens = estimate_tokens(
            self._get_research_prompt(question, self.get_llm("researcher"))
            + (question.background_info or "")
        )
        # Text written by one model is read by the next. estimate_tokens
        # counts 3 characters a token where models write about 4, so scale up.
        # The AskNews source's articles, when it is on, follow the research.
        research_out = math.ceil(RESEARCH_MAX_TOKENS * 4 / 3) + self._news_tokens()
        member_out = math.ceil(FORECASTER_MAX_TOKENS * 4 / 3)
        research = worst_case_call_cost(
            research_model,
            question_tokens + RESEARCH_SEARCH_CONTEXT_TOKENS,
            RESEARCH_MAX_TOKENS,
            RESEARCH_MAX_SEARCHES,
        ) * self.get_llm("researcher", "llm").allowed_tries
        summary = worst_case_call_cost(
            HELPER_MODEL, question_tokens + research_out, HELPER_MAX_TOKENS
        )
        forecasts_per_member = self._forecasts_per_member(question)
        # One try per forecast, on purpose. A second try, or the fallback
        # forecaster (_forecast_steps), gets no allowance of its own: it runs
        # in whatever room the cap has left, and near the cap the meter
        # refuses it (SpendCapReached), which is never retried. So retries
        # cannot move the cap or what a question may go past it by.
        members = (
            self.ensemble_size
            * forecasts_per_member
            * worst_case_call_cost(
                forecaster_model,
                question_tokens + research_out + FORECAST_TEMPLATE_TOKENS,
                FORECASTER_MAX_TOKENS,
            )
        )
        parser_calls = (
            self.ensemble_size
            * forecasts_per_member
            * self._structure_output_validation_samples
            * STRUCTURE_OUTPUT_TRIES
        )
        parser = parser_calls * worst_case_call_cost(
            HELPER_MODEL, member_out + FORECAST_TEMPLATE_TOKENS, HELPER_MAX_TOKENS
        )
        total = research + summary + members + parser
        # P2 (on only, for a question P2 may forecast, not on the cheaper
        # path): one re-ask a member, its prompt holding the first answer.
        # P2's first ask takes the place of today's first try, counted above.
        if (
            self.p2_numeric == "on"
            and research_model == RESEARCH_MODEL
            and self._p2_question_bounds(question) is not None
        ):
            total += (
                self.ensemble_size
                * forecasts_per_member
                * self._p2_reask_cost(forecaster_model, question_tokens)
            )
        if self._asknews is not None:
            # The question's AskNews searches, each at its price with its second try.
            total += self._asknews.worst_case_usd
        return total

    def _degraded_route(self, question: MetaculusQuestion) -> Route | None:
        """
        The cheaper path for a question the cap has no room for, or None
        when it is switched off or does not fit either. The same rule decides
        as for any question (choose_route), with the cheaper path's smaller
        reservation: a low-value question still may not start in the reserve
        kept for high-value ones.
        """
        if not self.degrade_before_skip or self._fallback_llm is None:
            return None
        self.meter.refresh_day()
        reservation = self._question_reservation(question) * DEGRADED_RESERVATION_SHARE
        route = choose_route(
            value_usd=prize_value_usd(question.tournament_slugs, question.question_weight),
            default_question_usd=reservation,
            high_value_question_usd=None,
            # What counts against the cap for this kind of run (the cap's two
            # parts, spend.SIDE_ALLOWANCE_ENV); a side run keeps no reserve.
            spent_today_usd=self.meter.committed,
            cap_usd=self.meter.cap,
            reserve_usd=self.meter.reserve,
            use_high_value_model=False,
        )
        if route.action != "forecast":
            return None
        return Route(
            "forecast",
            "default",
            self.fallback_forecaster,
            reservation,
            f"cheaper path, because the daily cap had no room for {_model_label(DEFAULT_FORECASTER)}",
        )

    def _route_for(self, question: MetaculusQuestion) -> Route:
        self.meter.refresh_day()
        # A MiniBench question lifted to full value (H1) keeps Opus.
        lifted = lifted_to_full_value(question.tournament_slugs, question.question_weight)
        use_fable = self.high_value_model and not lifted
        return choose_route(
            value_usd=prize_value_usd(question.tournament_slugs, question.question_weight),
            default_question_usd=self._question_reservation(question),
            high_value_question_usd=(
                self._worst_case_question_cost(question, HIGH_VALUE_FORECASTER)
                if use_fable
                else None
            ),
            # What counts against the cap for this kind of run (the cap's two
            # parts, spend.SIDE_ALLOWANCE_ENV); a side run keeps no reserve.
            spent_today_usd=self.meter.committed,
            cap_usd=self.meter.cap,
            reserve_usd=self.meter.reserve,
            use_high_value_model=use_fable,
            full_value_minibench=lifted,
        )

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """
        Like ForecastBot's version, but one question at a time (or several
        side by side, below), each after a cap check, so that no question starts unless what it needs to start
        (its route's reservation) fits in what is left of today's cap. A
        question that does not fit is skipped and logged (in the run log and
        forecasts/spend.jsonl), not failed. A question that has started may
        finish past the cap by up to its calculated worst case minus its
        reservation (SpendMeter.question_running), so that its forecast is
        not refused after its research is paid for.

        ForecastBot's own version starts every question at once (its
        _max_concurrent_questions limits only research calls). Here the
        ensemble members of one question run at the same time, which the cap
        check counts. Questions run one at a time unless
        GLASS_EARTH_PARALLEL_QUESTIONS is above 1; side by side, each running
        question holds its worst case of the cap (SpendMeter.question_running),
        which the checks of the others count. A second batch started while
        this one runs against the same meter is refused before it spends.
        """
        if self.publish_reports_to_metaculus and self._ledger_key is None:
            # Never a full line in the public ledger: stop before any spending.
            raise LedgerKeyError(f"Publishing needs the ledger key ({KEY_ENV}) to seal the ledger.")
        reports: list[ForecastReport | BaseException] = []
        publishing = self.publish_reports_to_metaculus
        with self.meter.one_batch_at_a_time():
            # Comments an earlier run could not post go first (comments.py).
            self._post_waiting_comments()
            selected, skips = self._select_questions(questions)
            # Each question's outcome as a content-free line (run_log.note):
            # in the console of a live run on GitHub Actions, in the log of
            # any other run.
            skip_counts = Counter(reason for _, reason in skips)
            for question, reason in skips:
                note(self._outcome_line(question, skipped(reason)))
            batch = _Batch(
                started=self.clock(),
                return_exceptions=return_exceptions,
                reports=reports,
                skip_counts=skip_counts,
            )
            order = soonest_to_close_first(selected)
            batch.waiting = len(order)
            if self.parallel_questions <= 1:
                for question, reason in order:
                    await self._forecast_one(question, reason, batch)
            else:
                await self._forecast_side_by_side(order, batch)
            posted, failures, left_for_next_run = batch.posted, batch.failures, batch.left_for_next_run
            sent = batch.sent
            # A comment whose post failed gets one more try, then waits for
            # the next run (comments.py).
            self._retry_failed_comments()
            if publishing:
                try:
                    self._watch_forecasts(questions, sent)
                except Exception as error:  # the watchdog must never stop a run
                    logger.warning(f"Watchdog: this batch was not checked ({type(error).__name__})")
            # A model that keeps failing is rested once failed calls have
            # booked their share of the day's cap (spend.py,
            # FAILED_CALL_SHARE). Said once a run for each such model. The
            # words are the same in every run of a day, so that a rested
            # model fails one run a day and not every run (alerts.py).
            for rested in sorted(set(self.meter.rested.items()) - self._rested_alerted):
                self._rested_alerted.add(rested)
                model, rest = rested
                if rest == RESTED_FOR_THE_DAY:
                    how = (
                        "is rested until the next UTC day: its calls kept failing, and failed calls have "
                        f"booked US${money_display(self.meter.failed_call_limit)} of today's cap, the "
                        "most they may"
                    )
                else:
                    how = (
                        f"is rested and gets one call every {REST_MINUTES} minutes until it answers: its "
                        "last call failed, and failed calls have booked "
                        f"US${money_display(self.meter.failed_call_allowance)} of today's cap"
                    )
                self.alerts.add("model_rested", detail=f"{model} {how}. A call that is refused books nothing")
            if left_for_next_run:
                assert self.run_budget is not None
                logger.warning(f"Run budget reached: {left_for_next_run} question(s) left for the next run")
                self.alerts.add(
                    "left_for_next_run",
                    detail=(
                        f"{left_for_next_run} question(s) not started: this run reached its time "
                        f"budget of {self.run_budget.minutes} minutes"
                    ),
                )
            note(
                counts_line(
                    found=len(questions),
                    selected=len(selected),
                    skips=skip_counts,
                    posted=posted,
                    failures=failures,
                    publishing=publishing,
                )
            )
        if self.folder_to_save_reports_to:
            finished = [r for r in reports if not isinstance(r, BaseException)]
            ForecastReport.save_object_list_to_file_path(
                finished, self._create_file_path_to_save_to(list(questions))
            )
        return reports

    async def _start_or_skip(
        self, question: MetaculusQuestion, reason: str, batch: "_Batch"
    ) -> tuple[Route, Decimal, bool] | None:
        """
        The checks before a question may start (run budget, closed, the
        cap's route, degrade or skip): its route, worst case and whether it
        is degraded, or None when it is left, closed or skipped (each said
        and counted here).
        """
        while True:
            if self.run_budget is not None and self.run_budget.used_up():
                # The run stops itself before the workflow's time limit
                # can kill it mid-question (run_budget.py). Nothing is
                # spent; the next run takes the question.
                batch.left_for_next_run += 1
                batch.skip_counts["run time"] += 1
                note(self._outcome_line(question, skipped("run time")))
                closes = _close_time_utc(question)
                if closes is not None and batch.started < closes <= self.clock() + NEXT_RUN_REACH:
                    # The next run may come too late for this one, so it
                    # gets an error alert of its own, with the question,
                    # on top of the run's one warning.
                    self._alert(
                        "left_closing_soon",
                        question,
                        "left for the next run by the run budget, and it is scheduled to close within "
                        f"{int(NEXT_RUN_REACH.total_seconds() // 60)} minutes",
                    )
                return
            if _closed_since(question, batch.started, self.clock()):
                # Nothing can be published on it now, so nothing is spent.
                logger.warning(f"Not forecasting {question.page_url}: it closed during this run")
                batch.skip_counts["not open"] += 1
                note(self._outcome_line(question, skipped("not open")))
                self._alert("closed_before_forecast", question, "it closed while this run forecast others")
                return
            route = self._route_for(question)
            if self.meter.questions_running() and (
                route.action == "skip" or not self._fits_whole(question, route)
            ):
                # Others are running: this one starts only if it fits whole
                # beside them (_fits_whole). Else it waits for one to end,
                # since what they hold may free up, and is decided again.
                await batch.wait_for_a_question_to_end()
                continue
            break
        tag = _question_tag(question)
        # The calculated worst case with the route's model (Opus for
        # a skip): recorded for a skip, and it sets how far past the
        # cap a question that starts may go.
        worst_case = self._worst_case_question_cost(
            question, route.model or DEFAULT_FORECASTER
        )
        degraded = False
        if route.action == "skip":
            # Degrade before skip: the cheaper path, when it fits and
            # the question would close before the usual path can
            # take it. One that stays open waits for the reset.
            cheaper = (
                self._degraded_route(question)
                if _closes_before_the_cap_resets(question, self.clock())
                else None
            )
            if cheaper is not None:
                # The route's reason holds amounts of money only.
                self._alert(
                    "degraded",
                    question,
                    f"{route.reason}; forecast on the cheaper path: research by "
                    f"{_model_label(DEGRADED_RESEARCH_MODEL)}, forecast by "
                    f"{_model_label(cheaper.model or '')}",
                )
                route, degraded = cheaper, True
                worst_case = self._worst_case_question_cost(
                    question, cheaper.model or DEFAULT_FORECASTER, DEGRADED_RESEARCH_MODEL
                )
        if route.action == "skip":
            # With the cap split in two, what is left is what is left
            # for this kind of run, and the reason says so.
            why = route.reason + self.meter.part_note()
            logger.warning(
                f"Spend cap: skipping {question.page_url}"
                f"{' (' + question.group_question_option + ')' if question.group_question_option else ''}: {why}"
            )
            self.meter.record_skip(tag, why, route.reserved_usd, worst_case)
            batch.skip_counts["daily cap"] += 1
            note(self._outcome_line(question, skipped("daily cap")))
            # The route's reason holds amounts of money only.
            self._alert("skipped_daily_cap", question, why)
            return
        logger.info(
            f"Forecasting {question.page_url} with {_model_label(route.model or '')}: "
            f"{route.reason}; {reason}. It needed US${money_display(route.reserved_usd)} "
            f"left of the cap to start (calculated worst case US${money_display(worst_case)})."
        )
        return route, worst_case, degraded

    async def _forecast_one(self, question: MetaculusQuestion, reason: str, batch: "_Batch") -> None:
        """
        One question of a batch: the checks before it may start (run budget,
        closed, the cap's route), then the question. Run one after another by
        forecast_questions, or side by side by _forecast_side_by_side. A
        question the cap has no room for while others run waits for one of
        them to end and is decided again: what they hold may free up. With
        none running, it is degraded or skipped as before.
        """
        publishing = self.publish_reports_to_metaculus
        try:
            start = await self._start_or_skip(question, reason, batch)
        except Exception as e:
            # A check before the question starts that raises (its route, its
            # worst case, a skip's record) fails this question as a failure
            # while it runs would: nothing of it is running, and side by side
            # the other questions go on.
            batch.failures += 1
            note(self._outcome_line(question, failed(e), self._cost_text(question)))
            self._alert("question_failed", question, error_kind(e))
            if not batch.return_exceptions:
                self._retry_failed_comments()
                raise
            batch.reports.append(e)
            return
        finally:
            # Decided now. While it waited for room (wait_for_a_question_to_end)
            # it held no money and still counted here, so parity's reserve kept
            # its single call for it (ruling 35).
            batch.waiting -= 1
        if start is None:
            return
        route, worst_case, degraded = start
        tag = _question_tag(question)
        # Parity (parity.py): what this question gets, decided now. What the
        # plan may add is held of the cap like the rest of the question.
        try:
            plan = self._parity_plan_for(question, route, worst_case, degraded, batch.waiting)
        except Exception as error:
            # Never skip a question: with no plan it takes today's path, with
            # no draws and no paired record. The type only, as elsewhere.
            note(parity.draws_line(
                question.id_of_question, question.id_of_post,
                f"0 of {self.parity.draws} draws read: no plan ({type(error).__name__}); posted: today's path",
            ))
            plan = None
        reserved = route.reserved_usd
        if plan is not None and plan.extra_usd > ZERO:
            reserved, worst_case = reserved + plan.extra_usd, worst_case + plan.extra_usd
        tokens = (
            _current_route.set(route),
            _forecast_reason.set(reason),
            current_question.set(tag),
            _degraded.set(degraded),
            _parity_plan.set(plan),
        )
        try:
            with self.meter.question_running(
                reservation=reserved,
                worst_case=worst_case,
                whole=self._fits_whole(question, route, worst_case),
            ):
                batch.reports.append(
                    await self._run_individual_question_with_error_propagation(question)
                )
            batch.posted += 1
            if isinstance(question.id_of_question, int):
                batch.sent.add(question.id_of_question)
            note(self._outcome_line(question, done(publishing), self._cost_text(question)))
        except Exception as e:
            batch.failures += 1
            # The exception's type only: its message can hold model output.
            note(self._outcome_line(question, failed(e), self._cost_text(question)))
            self._alert("question_failed", question, error_kind(e))
            if not batch.return_exceptions:
                # The run ends here; comments still owed are settled first.
                self._retry_failed_comments()
                raise
            batch.reports.append(e)
        finally:
            _current_route.reset(tokens[0])
            _forecast_reason.reset(tokens[1])
            current_question.reset(tokens[2])
            _degraded.reset(tokens[3])
            _parity_plan.reset(tokens[4])
            await batch.question_ended()

    async def _forecast_side_by_side(
        self, order: list[tuple[MetaculusQuestion, str]], batch: "_Batch"
    ) -> None:
        """
        Up to parallel_questions questions at once (GLASS_EARTH_PARALLEL_QUESTIONS),
        taken soonest close first. Each running question holds its
        reservation of the cap (SpendMeter.question_running), so the checks
        of the others count it. Questions of one post (a group) run one after
        another. The first failure ends the batch when return_exceptions is
        false, as in the one-at-a-time loop.
        """
        waiting = list(order)
        batch.changed = asyncio.Condition()
        # The library holds research calls to this many at once; made here,
        # in this batch's event loop.
        self._concurrency_limiter = asyncio.Semaphore(self.parallel_questions)
        post_locks: dict[int, asyncio.Lock] = {}

        async def worker() -> None:
            while waiting:
                question, reason = waiting.pop(0)
                post = question.id_of_post
                if post is None:
                    await self._forecast_one(question, reason, batch)
                    continue
                async with post_locks.setdefault(post, asyncio.Lock()):
                    await self._forecast_one(question, reason, batch)

        tasks = [asyncio.create_task(worker()) for _ in range(min(self.parallel_questions, len(waiting)))]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _run_individual_question(
        self, question: MetaculusQuestion
    ) -> ForecastReport:
        if question.id_of_post is not None:
            # Kept until the end of the batch, for a comment tried again then.
            self._questions_by_post[question.id_of_post] = question
        try:
            report = await super()._run_individual_question(question)
            if not self.publish_reports_to_metaculus:
                self._record_dry_run_forecast(report)
            return report
        finally:
            for question_id in _question_ids_submitted_for(question):
                self._ledger_contexts.pop(question_id, None)
            self._fallback_forecasts.pop(question.id_of_question, None)
            self._p2_notes.pop(question.id_of_question, None)
            self._parity_notes.pop(question.id_of_question, None)
            self._parity_singles.pop(question.id_of_question, None)

    def _create_unified_explanation(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        explanation = super()._create_unified_explanation(
            question,
            research_prediction_collections,
            aggregated_prediction,
            final_cost,
            time_spent_in_minutes,
        )
        # Publishing happens next, so keep what the ledger needs to know.
        context = self._ledger_context(
            question, research_prediction_collections, aggregated_prediction
        )
        self._parity_seal(question, context, aggregated_prediction)
        for question_id in _question_ids_submitted_for(question):
            self._ledger_contexts[question_id] = context
        return explanation

    def _ledger_context(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
    ) -> dict[str, Any]:
        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        model_forecasts = []
        for collection in research_prediction_collections:
            for prediction in collection.predictions:
                model, _ = _split_model_line(prediction.reasoning)
                model_forecasts.append(
                    {
                        "model": model,
                        "forecast": forecast_as_json(prediction.prediction_value),
                        "forecast_readable": report_type.make_readable_prediction(
                            prediction.prediction_value
                        ),
                    }
                )
        models_with_forecast = {entry["model"] for entry in model_forecasts}
        forecaster = self._forecaster_llm().model
        expected_members = [
            _member_label(forecaster, member, self.ensemble_size)
            for member in range(1, self.ensemble_size + 1)
        ]
        # The record's one model field names the model that made the forecast:
        # the fallback forecaster when every forecast that stands is its own.
        made_by = forecaster
        from_fallback = self._fallback_forecasts.get(question.id_of_question, 0)
        if self.fallback_forecaster and model_forecasts and from_fallback >= len(model_forecasts):
            made_by = self.fallback_forecaster
        route = _current_route.get()
        cost = self.meter.question_cost(question.id_of_question)
        context = {
            "post_id": question.id_of_post,
            "url": question.page_url,
            "type": getattr(question, "question_type", type(question).__name__),
            "group_option": question.group_question_option,
            "title": question.question_text,
            # Only to give each option by its index in a sealed record.
            "option_labels": (
                list(question.options) if isinstance(question, MultipleChoiceQuestion) else None
            ),
            "tournaments": question.tournament_slugs,
            # As scheduled when forecast; Metaculus can move a close.
            "scheduled_close_time_utc": (
                utc_text(question.close_time) if question.close_time is not None else None
            ),
            "final_forecast_readable": report_type.make_readable_prediction(
                aggregated_prediction
            ),
            "combined_by": self._combination_rule(question, aggregated_prediction),
            "model_forecasts": model_forecasts,
            "models_without_forecast": [
                label for label in expected_members if label not in models_with_forecast
            ],
            "forecaster_model": _model_label(made_by),
            "route": route.reason if route is not None else None,
            "forecast_reason": _forecast_reason.get(),
            "cost_usd": cost.as_text(),
            "cost_usd_cap_basis": money_text(cost.cap_basis),
            "cost_by_model_usd": {
                model: money_text(amount) for model, amount in sorted(cost.by_model.items())
            },
            "model_calls": cost.calls,
            "prices_retrieved_at_utc": PRICES_RETRIEVED_AT_UTC,
        }
        # P2's note, only when P2 was asked: an off record keeps its keys.
        note = self._p2_question_note(question, aggregated_prediction)
        if note is not None:
            context["p2"] = note
        return context

    def _record_submitted_forecast(
        self, question_id: int, final_forecast: dict[str, Any]
    ) -> None:
        """
        Seal the forecast Metaculus has just accepted (sealed_ledger.py): its
        box goes in forecasts/sealed_boxes.jsonl first, so that a sealed line
        never exists without its box, then the sealed line in the ledger.
        """
        if self._ledger_key is None:
            # Never a full line in the public ledger.
            raise LedgerKeyError(f"Publishing needs the ledger key ({KEY_ENV}) to seal the ledger.")
        context = self._ledger_contexts.get(question_id, {})
        self._accepted_payloads[question_id] = dict(final_forecast)
        sealed = seal_entry(
            ledger_entry(
                question_id=question_id,
                final_forecast=final_forecast,
                context=context,
                run_mode=self.run_mode,
            ),
            self._ledger_key,
        )
        append_json_line(self.sealed_boxes_path, sealed.box_line)
        self.ledger.append(sealed.line)
        logger.info(
            f"Ledger: sealed the forecast submitted on question {question_id} "
            f"(seal {sealed.line['seal_sha256'][:12]})"
        )
        if self.p2_numeric == "shadow":
            self._p2_capture(question_id, context, final_forecast, sealed.line.get("recorded_at_utc"))

    ############################ COMMENTS AND READ-BACK ############################

    def _comment_cleaned(self, post_id: int, removed: int) -> None:
        """Key-like strings were taken out of a comment before it was posted (L5)."""
        self._alert_post(
            "key_in_comment",
            post_id,
            None,
            f"{removed} key-like string(s) were removed from the comment before it was posted",
        )

    def _alert_post(
        self,
        kind: str,
        post_id: int,
        question_id: int | None,
        detail: str,
        question: MetaculusQuestion | None = None,
    ) -> None:
        """
        An alert about a post: with its question when this run forecast it.
        In a group several questions share one post, so the caller passes
        the question when it knows which one it was.
        """
        if question is None:
            question = self._questions_by_post.get(post_id)
        if question is not None:
            self._alert(kind, question, detail)
            return
        self.alerts.add(
            kind,
            question_id=question_id,
            post_id=post_id,
            url=f"https://www.metaculus.com/questions/{post_id}/",
            detail=detail,
        )

    def _comment_failed(self, post_id: int, text: str, error: Exception) -> None:
        """The forecast is in and its comment's post failed: try again at the end of the run."""
        logger.warning(
            f"The comment on post {post_id} failed ({error_kind(error)}); "
            "it is tried again at the end of the run"
        )
        # Sealed into the waiting file at once: if this run is stopped before
        # its end, the next run still posts the comment.
        kept = None
        # The question being published now: in a group, others share its post.
        question = self._questions_by_post.get(post_id)
        if self._ledger_key is not None:
            try:
                kept = self.pending_comments.add(
                    post_id=post_id,
                    question_id=question.id_of_question if question is not None else None,
                    text=text,
                    key=self._ledger_key,
                )
            except Exception as seal_error:
                logger.warning(f"The comment on post {post_id} could not be kept ({error_kind(seal_error)})")
        self._comments_to_retry.append((post_id, text, error_kind(error), kept, question))

    def _comment_accepted(self, post_id: int, text: str) -> None:
        if self.read_back and not self._read_back_stopped:
            try:
                self._read_back(post_id, text)
            except Exception as error:
                # This runs inside publishing, after the forecast and comment
                # are in: nothing read-back does may fail the question.
                self._stop_read_back(post_id, f"read-back itself failed ({error_kind(error)})")

    def _stop_read_back(self, post_id: int, why: str) -> None:
        self._read_back_stopped = True
        self._alert_post(
            "read_back_unavailable", post_id, None, f"{why}; read-back is off for the rest of this run"
        )

    def _read_back(self, post_id: int, text: str) -> None:
        """
        Read back what was just published (comments.py). The alerts name the
        question and never a number: the forecast stays sealed. Anything the
        bot cannot read or understand stops read-back for the run; only a
        clear "the comment is not there" has it posted again.
        """
        client = self.metaculus_client
        assert isinstance(client, LedgerClient)
        try:
            post = client.get_post_json(post_id)
            listing = client.get_comments_json(post_id)
        except Exception as error:
            self._stop_read_back(post_id, f"the read failed ({error_kind(error)})")
            return
        question = self._questions_by_post.get(post_id)
        question_ids = _question_ids_submitted_for(question) if question is not None else []
        for question_id in question_ids:
            payload = self._accepted_payloads.get(question_id)
            if payload is None:
                continue
            sent = sent_values(payload)
            shown = forecast_values_in_post(post, question_id)
            if sent is None or shown is False:
                self._stop_read_back(post_id, "the post's answer was not in the shape expected")
                return
            if shown is None:
                self._alert_post(
                    "forecast_mismatch",
                    post_id,
                    question_id,
                    "Metaculus accepted the forecast but shows none of ours on the question",
                )
            elif not same_forecast(sent, shown):  # type: ignore[arg-type]
                self._alert_post(
                    "forecast_mismatch",
                    post_id,
                    question_id,
                    "the forecast Metaculus shows is not the one sent",
                )
        found = comment_in_listing(listing, text)
        if found is None:
            self._stop_read_back(post_id, "the comments answer was not in the shape expected")
        elif not found:
            self._comments_to_retry.append(
                (post_id, text, "accepted, but not there on read-back", None, self._questions_by_post.get(post_id))
            )

    def _post_waiting_comments(self) -> None:
        """Comments an earlier run could not post: try them once per run, before forecasting."""
        client = self.metaculus_client
        if (
            self._waiting_comments_tried
            or not self.publish_reports_to_metaculus
            or self._ledger_key is None
            or not isinstance(client, LedgerClient)
        ):
            return
        self._waiting_comments_tried = True
        try:
            self._post_each_waiting_comment(client)
        except Exception as error:
            # A waiting file that cannot be read or written must not stop a
            # forecast run: say so and carry on.
            self.alerts.add(
                "comment_missing",
                detail=f"the waiting comments could not be handled ({error_kind(error)}); see {PENDING_FILE}",
            )

    def _post_each_waiting_comment(self, client: LedgerClient) -> None:
        assert self._ledger_key is not None
        tried = 0
        blocked = False
        for line in self.pending_comments.waiting():
            post_id, question_id = line["post_id"], line.get("question_id")
            if waited_too_long(line):
                self.pending_comments.settle(line, "given up")
                self._alert_post(
                    "comment_missing",
                    post_id,
                    question_id,
                    f"given up after waiting {MAX_WAIT.days} days; the forecast stands without its comment",
                )
                continue
            if blocked or tried >= MAX_WAITING_PER_RUN:
                self._alert_post("comment_missing", post_id, question_id, "still waiting for a later run")
                continue
            try:
                text = open_comment(line, self._ledger_key)
            except SealError:
                self.pending_comments.settle(line, "unreadable")
                self._alert_post(
                    "comment_missing",
                    post_id,
                    question_id,
                    "the waiting comment does not open with the ledger key; given up",
                )
                continue
            tried += 1
            try:
                client.post_comment_now(post_id, text)
            except Exception as error:
                # A timeout, an outage or a rate limit is enough for this
                # run: each can take minutes. A plain refusal of this one
                # comment is quick and says nothing about the next, so the
                # comments behind it are still tried.
                if not _refused_outright(error):
                    blocked = True
                self._alert_post(
                    "comment_missing",
                    post_id,
                    question_id,
                    f"still waiting: the post failed again ({error_kind(error)})",
                )
                continue
            self.pending_comments.settle(line, "posted")
            self._alert_post("comment_reposted", post_id, question_id, "posted by a later run")

    def _retry_failed_comments(self) -> None:
        """Comments whose post failed in this run: one more try, then they wait for the next run."""
        failed, self._comments_to_retry = self._comments_to_retry, []
        client = self.metaculus_client
        blocked = not isinstance(client, LedgerClient)
        for post_id, text, why, kept, question in failed:
            question_id = question.id_of_question if question is not None else None
            if not blocked:
                try:
                    client.post_comment_now(post_id, text)  # type: ignore[union-attr]
                except Exception as error:
                    # One failure is enough for this run: each can take minutes.
                    blocked = True
                    why = f"{why}, then {error_kind(error)}"
                else:
                    if kept is not None:
                        try:
                            self.pending_comments.settle(kept, "posted")
                        except Exception as error:
                            # Not settled, so the next run would post it a
                            # second time: say so.
                            why = f"{why}; it could not be marked as posted ({error_kind(error)}), so the next run may post it again"
                    self._alert_post(
                        "comment_reposted",
                        post_id,
                        question_id,
                        f"posted at the end of the run; the first try: {why}",
                        question,
                    )
                    continue
            where = "it could not be kept for the next run (no ledger key)"
            if kept is not None:
                where = f"it waits, sealed, in {PENDING_FILE} for the next run"
            elif self._ledger_key is not None:
                try:
                    self.pending_comments.add(
                        post_id=post_id, question_id=question_id, text=text, key=self._ledger_key
                    )
                    where = f"it waits, sealed, in {PENDING_FILE} for the next run"
                except Exception as error:
                    # The run's forecasts are in; a file that cannot be
                    # written must not turn that into a failed run.
                    where = f"it could not be kept for the next run ({error_kind(error)})"
            self._alert_post(
                "comment_missing",
                post_id,
                question_id,
                f"the forecast is in; its comment did not get there ({why}); {where}",
                question,
            )
        self._questions_by_post.clear()
        self._accepted_payloads.clear()

    def _record_dry_run_forecast(self, report: ForecastReport) -> None:
        question_id = report.question.id_of_question
        final_forecast = payload_for(report)
        if question_id is None or final_forecast is None:
            return
        entry = ledger_entry(
            question_id=question_id,
            final_forecast=final_forecast,
            context=self._ledger_contexts.get(question_id, {}),
            run_mode=self.run_mode,
        )
        entry["dry_run"] = True
        self.dry_run_ledger.append(entry)
        if self.p2_numeric == "shadow":
            self._p2_capture(
                question_id, self._ledger_contexts.get(question_id, {}), final_forecast, entry.get("recorded_at_utc")
            )

    ##################################### RESEARCH #####################################

    def _empty_answers(self, model: str, purpose: str, in_a_row: int) -> None:
        """One model answered empty three times in a row (metered_llm.py, L4)."""
        self.alerts.add("empty_answers", detail=f"{model} ({purpose}) answered empty {in_a_row} times in a row")

    async def _research_with(self, researcher: GeneralLlm, prompt: str, question: MetaculusQuestion) -> str:
        """The research; with the second lab on, its model does it when the first fails (L4)."""
        try:
            return await researcher.invoke(prompt)
        except Exception as error:
            second = self._second_researcher
            if second is None or _caused_by(error, SpendCapReached):
                raise
            self._alert(
                "second_lab",
                question,
                f"research by {researcher.model} failed ({type(error).__name__}); {second.model} stands in",
            )
            return await second.invoke(prompt)

    def _read_by_code(self, question: MetaculusQuestion, read: Callable[[], Any]) -> Any:
        """
        What plain code reads from an answer's last lines, or None when the
        code reader is off or the lines are not in the form asked for: the
        parser then reads the answer, as it always did.
        """
        if not self.code_reader:
            return None
        try:
            value = read()
        except NotRead as not_read:
            logger.info(f"Code could not read the answer for URL {question.page_url} ({not_read}): the parser reads it.")
            return None
        logger.info(f"The answer for URL {question.page_url} was read by code, with no parser call.")
        return value

    async def _structured(self, *args: Any, **kwargs: Any) -> Any:
        """
        structure_output with the parser. With the second lab on, its parser
        tries once more when the first fails (L4), so a parse failure asks the
        forecaster again only when both labs fail.
        """
        return await self._parse_with(lambda model: structure_output(*args, model=model, **kwargs))

    async def _parse_with(self, parse: Callable[[GeneralLlm], Awaitable[Any]]) -> Any:
        """
        parse(model) with the parser, and with the second lab on (L4), with
        its parser too when the first fails.
        """
        try:
            return await parse(self.get_llm("parser", "llm"))
        except Exception as error:
            second = self._second_parser
            if second is None or _caused_by(error, SpendCapReached):
                raise
            tag = current_question.get()
            self.alerts.add(
                "second_lab",
                question_id=tag.question_id if tag is not None else None,
                post_id=tag.post_id if tag is not None else None,
                url=tag.url if tag is not None else None,
                detail=f"parsing failed ({type(error).__name__}); {second.model} stands in",
            )
            return await parse(second)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            # On the cheaper path (degrade before skip) the research is the
            # cheaper model's; it is still research, with web search.
            researcher = self._degraded_researcher if _degraded.get() else self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await self._research_with(researcher, prompt, question)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            if self._asknews is not None:
                # The optional AskNews source (asknews_source.py): its articles
                # follow the research. It never fails or holds up the question.
                research = await self._asknews.add_to(research, question.question_text)
            research, dropped = _without_metaculus_lines(research)
            if dropped:
                logger.info(
                    f"Dropped {dropped} research sentence(s) holding a metaculus.com address for {question.page_url}"
                )
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm, now: datetime | None = None
    ) -> str:
        """
        The research prompt: the question with its dates, criteria and fine
        print, today's date in UTC, and for a numeric or date question its
        unit and bounds (R1a). It asks for the latest value with its date,
        and for nothing from Metaculus on the question.
        """
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        quantity = ""
        if isinstance(question, (NumericQuestion, DateQuestion)):
            upper, lower = _bound_messages(question)
            unit = "dates" if isinstance(question, DateQuestion) else _unit_for_prompt(question)
            quantity = f"\n\nThe answer is given in: {unit}. {lower} {upper}"
        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {_question_for_prompt(question)}{quantity}

            {_criteria_for_prompt(question)}

            {_today_for_prompt(now if now is not None else _utc_now())}

            If the question is about a number, a count, a price or a date, give its latest published value, with the date that value is for and its source.
            Do not look up or report any forecast for this question from Metaculus or its community, and cite no Metaculus page.
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster. Your reasoning will be published next to your forecast.

            Your question is:
            {_question_for_prompt(question)}

            Question background:
            {question.background_info}


            {_criteria_for_prompt(question)}


            Your research assistant says:
            {research}

            {_today_for_prompt(self.clock())}

            Write your reasoning in these steps, in this order:
            1. Reference class and base rate. Choose a reference class of comparable past cases. Say what the class is, roughly how many cases it covers, and how often such cases ended in Yes. Write this as "Base rate: XX%" before you consider anything specific to this question. If no close class exists, use the nearest one and say how well it fits.
            2. Current evidence. Go through the specific facts in the background and research. For each one, say whether it moves the probability up or down from the base rate, and roughly how far.
            3. Time and status quo. Say how long until the outcome is known, and what the outcome would be if nothing changed.
            4. Scenarios. Briefly describe one way this ends in No and one way it ends in Yes.
            5. Adjusted forecast. Start from the base rate, apply your adjustments, and say how far you moved and why.

            Good forecasters anchor on the base rate and move away from it only as far as the evidence justifies. They also put extra weight on the status quo, since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._invoke_forecaster(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            - The text states a base rate before its final answer. Return the final answer, not the base rate.
            {self._create_resolved_question_parsing_message()}
            """
        )
        # With the code reader on, the last line is read by code first
        # (plain_reading.py); the parser reads the answer when code cannot.
        read_by_code = self._read_by_code(question, lambda: final_probability(reasoning))
        if read_by_code is None:
            binary_prediction: BinaryPrediction = await self._structured(
                reasoning,
                BinaryPrediction,
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=parsing_instructions,
            )
            read_by_code = binary_prediction.prediction_in_decimal
        # Each forecast gets the yes/no guardrail too (the template holds it
        # between 1% and 99%), so the comment shows every forecast as used.
        decimal_pred = guard_binary(read_by_code)

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster. Your reasoning will be published next to your forecast.

            Your question is:
            {_question_for_prompt(question)}

            The options are: {question.options}


            Background:
            {question.background_info}

            {_criteria_for_prompt(question)}


            Your research assistant says:
            {research}

            {_today_for_prompt(self.clock())}

            Write your reasoning in these steps, in this order:
            1. Reference class and base rate. Choose a reference class of comparable past cases. Say what the class is, roughly how many cases it covers, and how often outcomes like each option happened. Give these base rates in a sentence, before you consider anything specific to this question.
            2. Current evidence. Go through the specific facts in the background and research. For each one, say which options it moves up or down from their base rates, and roughly how far.
            3. Time and status quo. Say how long until the outcome is known, and what the outcome would be if nothing changed.
            4. Surprise. Briefly describe a scenario that leads to an unexpected outcome.
            5. Adjusted forecast. Start from the base rates, apply your adjustments, and say how far you moved and why.

            {self._get_conditional_disclaimer_if_necessary(question)}
            Good forecasters anchor on the base rates and move away from them only as far as the evidence justifies. They put extra weight on the status quo, since the world changes slowly most of the time, and they leave some moderate probability on most options to allow for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            The text states base rates before its final answer. Return the final probabilities, not the base rates.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._invoke_forecaster(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        # The parser returns the probabilities as written, and the bot checks
        # the names and the sum itself (option_parsing.py). Asking it for a
        # PredictedOptionList instead fails every try when the final lines sum
        # to, say, 98%, and the question then gets no forecast at all.
        # The parser reads the answer _structure_output_validation_samples
        # times (2), from the same prompt, and the bot compares the readings
        # by the forecast each gives (agreed_reading). structure_output
        # compares them as written, so one answer read once in percentages and
        # once in fractions failed the try: one of three possible causes of
        # question 47348's failed tries on 14 December 2026 (which one is not
        # known). With the second lab on, its parser reads again when these fail.
        async def read_and_compare(model: GeneralLlm) -> RawPredictedOptionList:
            readings = [
                await structure_output(
                    text_to_structure=reasoning,
                    output_type=RawPredictedOptionList,
                    model=model,
                    additional_instructions=parsing_instructions,
                )
                for _ in range(self._structure_output_validation_samples)
            ]
            return agreed_reading(question.options, readings)

        # With the code reader on, the last lines are read by code first
        # (plain_reading.py); the parser reads the answer when code cannot.
        # What code reads gets the same checks below as what the parser reads.
        raw_option_list: RawPredictedOptionList | None = self._read_by_code(
            question, lambda: final_options(reasoning, question.options)
        )
        if raw_option_list is None:
            raw_option_list = await self._parse_with(read_and_compare)
        # Nothing parsable, readings that give different forecasts, names or
        # a sum beyond repair, or every option the same: the try fails (a
        # ValueError), and the question is asked again or goes to the fallback
        # forecaster. After the last try it gets no forecast and an alert: no
        # default answer is ever sent (L3).
        predicted_option_list = refuse_flat_options(
            option_list_from_raw(question.options, raw_option_list)
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster. Your reasoning will be published next to your forecast.

            Your question is:
            {_question_for_prompt(question)}

            Background:
            {question.background_info}

            {_criteria_for_prompt(question)}

            Units for answer: {_unit_for_prompt(question)}

            Your research assistant says:
            {research}

            {_today_for_prompt(self.clock())}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Write your reasoning in these steps, in this order:
            1. Reference class and base rate. Choose a reference class, such as past values of this quantity or of similar quantities. Say what the class is and what values were typical in it: a middle value and a range, in words, before you consider anything specific to now. Do not use the "Percentile" format here; keep it for your final answer.
            2. Current evidence. Cover the outcome if nothing changed, the outcome if the current trend continued, and what experts and markets expect. For each, say whether it moves you up or down from the base rate, and roughly how far. If the quantity is a figure a company will report for a period (such as revenue or sales), anchor first on the company's own guidance for that period, then on how that company has usually landed against its guidance, and say both before going further.
            3. Time left. Say how long until the outcome is known.
            4. Tails. Briefly describe an unexpected scenario that gives a low outcome and one that gives a high outcome.
            5. Adjusted forecast. Start from the base rate, apply your adjustments, and say how far you moved and why.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters anchor on the base rate, move only as far as the evidence justifies, and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    def _p2_forecast_prompt(self, question: NumericQuestion, research: str, bounds: numeric.Bounds) -> str:
        """
        P2's numeric prompt: the live prompt (_run_forecast_on_numeric) with two
        changes only, its order rule and its answer lines (numeric.answer_format:
        eleven percentiles and the chance beyond each open bound; for a discrete
        question of up to 40 outcomes, numeric.discrete_answer_format: one
        probability an outcome).
        """
        if numeric.answer_kind(bounds) == "pmf":
            order_rule = (
                "Give one probability for each outcome below, as a percent such as 3%; together they sum to 100%."
            )
            reasoning_rule = "Do not write outcome lines here; keep them for your final answer."
            answer_lines = numeric.discrete_answer_format(numeric.Grid(bounds))
        else:
            order_rule = (
                "Give a value for each percentile below. A value never falls as the percentile rises; "
                "the same value at several percentiles means you expect exactly that value."
            )
            reasoning_rule = 'Do not use the "Percentile" format here; keep it for your final answer.'
            answer_lines = numeric.answer_format(bounds)
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster. Your reasoning will be published next to your forecast.

            Your question is:
            {_question_for_prompt(question)}

            Background:
            {question.background_info}

            {_criteria_for_prompt(question)}

            Units for answer: {_unit_for_prompt(question)}

            Your research assistant says:
            {research}

            {_today_for_prompt(self.clock())}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - {order_rule}

            Write your reasoning in these steps, in this order:
            1. Reference class and base rate. Choose a reference class, such as past values of this quantity or of similar quantities. Say what the class is and what values were typical in it: a middle value and a range, in words, before you consider anything specific to now. {reasoning_rule}
            2. Current evidence. Cover the outcome if nothing changed, the outcome if the current trend continued, and what experts and markets expect. For each, say whether it moves you up or down from the base rate, and roughly how far. If the quantity is a figure a company will report for a period (such as revenue or sales), anchor first on the company's own guidance for that period, then on how that company has usually landed against its guidance, and say both before going further.
            3. Time left. Say how long until the outcome is known.
            4. Tails. Briefly describe an unexpected scenario that gives a low outcome and one that gives a high outcome.
            5. Adjusted forecast. Start from the base rate, apply your adjustments, and say how far you moved and why.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters anchor on the base rate, move only as far as the evidence justifies, and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer, in exactly these lines, with each probability as a percent such as 3%:
            "
            {answer_lines}
            "
            """
        )
        return prompt

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecaster(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await self._structured(
            reasoning,
            list[Percentile],
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster. Your reasoning will be published next to your forecast.

            Your question is:
            {_question_for_prompt(question)}

            Background:
            {question.background_info}

            {_criteria_for_prompt(question)}

            Your research assistant says:
            {research}

            {_today_for_prompt(self.clock())}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Write your reasoning in these steps, in this order:
            1. Reference class and base rate. Choose a reference class, such as how long comparable events took in the past. Say what the class is and when such events typically happened: a middle date and a range, in words, before you consider anything specific to now. Do not use the "Percentile" format here; keep it for your final answer.
            2. Current evidence. Cover the outcome if nothing changed, the outcome if the current trend continued, and what experts and markets expect. For each, say whether it moves you earlier or later than the base rate, and roughly how far.
            3. Time left. Say how long until the outcome is known.
            4. Tails. Briefly describe an unexpected scenario that gives an early outcome and one that gives a late outcome.
            5. Adjusted forecast. Start from the base rate, apply your adjustments, and say how far you moved and why.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters anchor on the base rate, move only as far as the evidence justifies, and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecaster(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await self._structured(
            reasoning,
            list[DatePercentile],
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text.\n"
            "- The text describes a base rate before its final answer. Return only the final percentile distribution, never the base rate."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        return _bound_messages(question)

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def tournament_url(run_mode: str, season: Season) -> str | None:
    """The tournament URL in the summary banner's footer, from the season settings (season.py)."""
    if run_mode == "tournament":
        return season.url_for(season.tournament)
    if run_mode == "market_pulse":
        return season.url_for(season.market_pulse)
    if run_mode == "metaculus_cup":
        return season.url_for(MetaculusClient.CURRENT_METACULUS_CUP_ID)
    if run_mode == "test_questions":
        return season.url_for("bot-testing-area")
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Glass Earth forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "market_pulse", "metaculus_cup", "test_questions"],
        default="tournament",
        help=(
            "What to forecast on (default: tournament, which is the season's "
            f"FutureEval tournament and MiniBench, plus Market Pulse when {MARKET_PULSE_ENV}=true; "
            "season.py names the settings)"
        ),
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help=(
            "The day-1 listing test: list each tournament of the season settings, count its open "
            "questions and how many carry a prize value, and stop. Calls no model and posts nothing."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Forecast without posting anything to Metaculus (publish_reports_to_metaculus=False)",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Forecast at most this many questions from each target (for a short paid test)",
    )
    parser.add_argument(
        "--question-url",
        type=str,
        default=None,
        help="Forecast only this question (a dry run only). A group forecasts its open sub-questions.",
    )
    parser.add_argument(
        "--daily-cap-usd",
        type=str,
        default=None,
        help=(
            "The daily spend cap in US dollars for this run, with no end date (default: "
            "GLASS_EARTH_DAILY_CAP_USD until GLASS_EARTH_DAILY_CAP_UNTIL_UTC, else 2.00)"
        ),
    )
    parser.add_argument(
        "--high-value-reserve-usd",
        type=str,
        default=None,
        help=(
            "The part of the cap low-value questions may not use (default: "
            "GLASS_EARTH_HIGH_VALUE_RESERVE_USD, else US$2.00 or 40%% of the cap, whichever is less)"
        ),
    )
    return parser


def _reveal_closed_questions(
    key: bytes,
    post_statuses: PostStatuses,
    *,
    github_actions: bool,
    step_summary: str | None,
) -> None:
    """
    Reveal the sealed forecasts whose questions Metaculus now reports closed
    or resolved (sealed_ledger.reveal_closed_questions). Whatever happens
    here, forecasting goes ahead. A sealed line that cannot be revealed is
    said in the log, as a GitHub Actions warning and on the run's summary page.
    """
    try:
        report = reveal_closed_questions(
            key, post_statuses, ledger_path=LEDGER_PATH, boxes_path=SEALED_BOXES_PATH
        )
    except Exception as error:  # revealing must never stop forecasting
        logger.exception("Ledger reveals failed")
        show(
            f"Ledger reveals failed ({error_kind(error)}); nothing more is revealed "
            "this run, and forecasting carries on."
        )
        return
    show(report.line())
    for problem in report.problems():
        logger.warning(f"Ledger reveals: {problem}")
        if github_actions:
            show(f"::warning title=Sealed ledger::{credit._workflow_command_text(problem)}")
        credit._add_to_summary(step_summary, f"**Sealed ledger.** {problem}")


def _revealed_in_ledger(ledger_path: Path | str) -> PostStatuses:
    """
    A status check that asks no one: every question whose forecast the ledger
    has revealed, read as closed, whatever the post. The ledger reveals a
    forecast only once Metaculus reported its question closed or resolved
    (sealed_ledger.reveal_closed_questions).
    """
    closed: dict[int, str] = {}
    for line in read_json_lines(ledger_path):
        record = line.get("record") if is_reveal_line(line) else None
        question_id = record.get("question_id") if isinstance(record, dict) else None
        if isinstance(question_id, int) and not isinstance(question_id, bool):
            closed[question_id] = "closed"
    return lambda post_id: closed


def _reveal_shadow_notes(key: bytes, *, github_actions: bool, step_summary: str | None) -> None:
    """
    Reveal P2's shadow notes (ledger.SHADOW_LEDGER_PATH) whose questions the
    ledger has revealed, with no request, by the ledger's own reveal step: a
    note is never revealed twice, and a lost box is counted. Whatever happens
    here, forecasting goes ahead.
    """
    try:
        report = reveal_closed_questions(
            key,
            _revealed_in_ledger(LEDGER_PATH),
            ledger_path=SHADOW_LEDGER_PATH,
            boxes_path=SHADOW_BOXES_PATH,
            # Nothing is asked, so every post with a sealed note is looked at.
            max_checks=sys.maxsize,
            now=_utc_now,
        )
    except Exception as error:  # revealing must never stop forecasting
        logger.exception("P2 shadow reveals failed")
        show(
            f"P2 shadow reveals failed ({error_kind(error)}); nothing more is revealed "
            "this run, and forecasting carries on."
        )
        return
    show(
        f"P2 shadow reveals: {report.revealed} note(s) revealed, {report.still_sealed} still sealed "
        f"({SHADOW_LEDGER_PATH.as_posix()}): a note is revealed once the ledger reveals its "
        "question, with no request."
    )
    problems = []
    if report.lost_boxes:
        problems.append(
            f"P2 shadow: {report.lost_boxes} sealed note(s) have no box in "
            f"{SHADOW_BOXES_PATH.as_posix()}, so they can never be revealed."
        )
    if report.unopened:
        problems.append(
            f"P2 shadow: {report.unopened} sealed note(s) have a box that does not open with "
            "this key or does not match, so they stay sealed."
        )
    if report.not_checked:
        problems.append(f"P2 shadow: {report.not_checked} sealed note(s) name no post, so they stay sealed.")
    for problem in problems:
        logger.warning(f"Ledger reveals: {problem}")
        if github_actions:
            show(f"::warning title=Sealed ledger::{credit._workflow_command_text(problem)}")
        credit._add_to_summary(step_summary, f"**Sealed ledger.** {problem}")


def _run_listing_test(season: Season, pulse_on: bool) -> None:
    """
    The day-1 listing test (--list-only). It lists each tournament of the
    season settings once, shows ids, slugs and counts, and ends with a failing
    exit code unless the season tournament has open questions that all carry
    a prize value. No model is called and nothing is posted.
    """
    client = MetaculusClient()
    lines, problems = listing_test(
        season,
        client.get_all_open_questions_from_tournament,
        pulse_on=pulse_on,
        error_kind=error_kind,
        now=_utc_now(),
    )
    for line in lines:
        show(line.text())
    if problems:
        raise SystemExit("Listing test failed: " + "; ".join(problems) + ".")
    show(
        "Listing test passed: the season tournament has open questions and each carries a prize value. "
        "The rest of the day-1 checklist is in SEASON_DAY1.md."
    )


async def _forecast_target(
    bot: GlassEarthBot,
    target: int | str,
    max_questions: int | None,
    season: Season | None = None,
) -> list[ForecastReport | BaseException]:
    """
    List a tournament's open questions and forecast them. With season given,
    the target is the season's bot tournament: an empty listing and questions
    without a prize value are alerts, because on the first day of a new
    season both mean a setting is stale (season.py).
    """
    note(f"Forecasting on {target}.")
    try:
        questions = bot.metaculus_client.get_all_open_questions_from_tournament(target)
    except Exception as error:
        # A tournament that cannot be listed must not stop the others, and
        # must not pass unseen: the bot would be blind to its new questions.
        logger.exception(f"Could not list the open questions of {target}")
        note(f"Could not list {target} ({error_kind(error)}); the run carries on with the next target.")
        bot.alerts.add("listing_failed", detail=f"{target}: {error_kind(error)}")
        return []
    if season is not None:
        if not questions:
            bot.alerts.add("season_empty", detail=f"{target}: no open question; check {SEASON_ENV}")
        elif any(season.prize_for(q.tournament_slugs) <= 0 for q in questions):
            # They would rank as low value behind the daily cap. The detail
            # is the same all day, so this ends one run a day with a failure.
            bot.alerts.add(
                "no_prize_value",
                detail=f"{target}: open questions without a prize value; add their slug to {PRIZES_ENV}",
            )
    if max_questions is not None:
        questions = questions[:max_questions]
    return await bot.forecast_questions(questions, return_exceptions=True)


def _run_p2_shadow_pass(
    bot: GlassEarthBot, *, began: datetime, read_paths: Sequence[Any], key_credit: credit.Credit
) -> None:
    """
    P2's shadow pass at the end of a run (GlassEarthBot.p2_shadow_pass), in
    its window before the next scheduled forecast run. There is none while
    the key's credit is low, or after another live forecast run that spent
    under P2_SHADOW_GAP_MINUTES before this one began. Says what it did in one
    line. Never raises: a failure here leaves the run as it was, every live
    forecast posted (house rule 4).
    """
    try:
        start_by, stop_at = p2_shadow_window(began)
        skip = None
        if key_credit.low:
            skip = "the key's credit is low"
        elif live_forecast_run_spent_between(read_paths, began - timedelta(minutes=P2_SHADOW_GAP_MINUTES), began):
            skip = (
                f"another live forecast run spent under {P2_SHADOW_GAP_MINUTES} minutes before this run began, so the "
                "next run may already be waiting"
            )
        show(asyncio.run(bot.p2_shadow_pass(start_by=start_by, stop_at=stop_at, skip=skip)))
    except (Exception, asyncio.CancelledError) as error:
        logger.warning(f"P2 shadow: the pass stopped ({error_kind(error)})", exc_info=True)
        show(f"P2 shadow: the pass stopped ({error_kind(error)}); every live forecast of this run stands.")


def run(
    argv: Sequence[str] | None = None,
    *,
    fetch_key_info: Callable[[str], dict[str, Any]] | None = None,
    post_statuses: PostStatuses | None = None,
) -> list[ForecastReport | BaseException]:
    """
    One run of the bot. fetch_key_info reads OpenRouter's report on the key
    (default credit.fetch_key_info, a free call), and post_statuses asks
    Metaculus for the status of the questions in a post before a live run
    reveals any (default sealed_ledger.metaculus_post_statuses, a read-only
    GET); the tests pass fakes.
    """
    args = build_arg_parser().parse_args(argv)
    # When this run began: P2's shadow pass ends before the next scheduled
    # forecast run (p2_shadow_window).
    began = _utc_now()
    run_mode: Literal["tournament", "market_pulse", "metaculus_cup", "test_questions"] = args.mode
    if args.question_url and not args.dry_run:
        raise SystemExit("--question-url is for dry runs only; add --dry-run")
    if args.max_questions is not None and args.max_questions < 1:
        raise SystemExit("--max-questions must be at least 1")
    publish_to_metaculus = not args.dry_run
    # The season: which tournaments, and what a question in each is worth
    # (season.py). A value the bot cannot use stops the run here.
    try:
        season = season_from_env()
    except ValueError as error:
        raise SystemExit(f"Stopped before forecasting: {error}") from error
    pulse_on = market_pulse_on()
    if args.list_only:
        show(describe_season(season, pulse_on))
        _run_listing_test(season, pulse_on)
        return []
    # Settings from the repository variables. A value the bot cannot use stops
    # the run here, before anything is fetched or spent; it never falls back.
    try:
        ensemble_size = ensemble_size_from_env()
        high_value_model = high_value_model_from_env()
        cap_setting = daily_cap_setting_from_env(args.daily_cap_usd, args.high_value_reserve_usd)
        side_allowance = side_allowance_from_env()
        question_reservation = question_reservation_from_env()
        # A live run seals each forecast in the public ledger with this key
        # (sealed_ledger.py), so without a usable one it stops here. A dry
        # run needs none.
        ledger_key = ledger_key_from_env() if publish_to_metaculus else None
        alerts_on = alerts_enabled_from_env()
        run_budget_minutes = run_budget_minutes_from_env()
        parallel_questions = parallel_questions_from_env()
        max_failed_runs = max_failed_runs_from_env()
        fallback_forecaster = fallback_forecaster_from_env()
        degrade = degrade_from_env()
        read_back = read_back_from_env()
        second_lab = second_lab_from_env()
        code_reader = code_reader_from_env()
        connection_retry = connection_retry_from_env()
        p2_mode = p2.p2_mode_from_env()
        p2_floor = p2.p2_even_floor_from_env() if p2_mode != "off" else None
        # P2's shadow allowance: read only while the switch is at shadow.
        p2_allowance = p2.p2_shadow_allowance_from_env() if p2_mode == "shadow" else None
        # Parity and the AskNews source (parity.py, asknews_source.py): off
        # unless set. Parity on beside an ensemble above one does not stop the
        # run: parity is off for it, said below and raised as an alert once
        # the alert book exists (ruling 17).
        parity_settings, ensemble_clash = parity.fit_to_ensemble(
            parity.settings_from_env(), ensemble_size, ENSEMBLE_SIZE_ENV
        )
        asknews_settings = asknews_source.settings_from_env()
    except ValueError as error:
        raise SystemExit(f"Stopped before forecasting: {error}") from error

    # The lines through show() carry no question content, so a live run on
    # GitHub Actions shows them (run_log.py); everything else it writes goes
    # only to its log file on the runner.
    check_environment(strict=True, out=show)
    github_actions = os.getenv("GITHUB_ACTIONS") == "true"
    step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    print_startup_banner(run_mode, will_publish=publish_to_metaculus, out=show)
    show(setup_text(ensemble_size, high_value_model))
    show(fallback_text(fallback_forecaster))
    show(degrade_text(degrade, fallback_forecaster, question_reservation))
    show(describe_read_back(read_back))
    show(second_lab_text(second_lab))
    # Said only when on, so a run with it off shows what it always did.
    if code_reader:
        show(code_reader_text(code_reader))
    show(connection_retry_text(connection_retry))
    show(p2.p2_text(p2_mode, p2_floor, p2_allowance))
    # Said only when on, so a run with both off shows what it always did.
    if parity_settings.on:
        show(parity_settings.describe())
    numeric_line = parity_settings.describe_numeric()
    if numeric_line is not None:
        show(numeric_line)
    if ensemble_clash is not None:
        show(f"Parity: {ensemble_clash}.")
    if asknews_settings.on:
        show(asknews_settings.describe())
    show(describe_season(season, pulse_on))
    # The run's clock starts here, so the budget covers every target.
    run_budget = RunBudget(run_budget_minutes)
    show(run_budget.describe())
    show(parallel_text(parallel_questions, max_failed_runs))

    # What is left on the OpenRouter key, from OpenRouter's free key check. A
    # check that fails gives Unknown and the run carries on; the key's own
    # limit is the hard stop on spending.
    key_credit = credit.read_credit(
        os.getenv("OPENROUTER_API_KEY"),
        fetch_key_info if fetch_key_info is not None else credit.fetch_key_info,
    )
    show(key_credit.line())
    if key_credit.low:
        credit.warn(key_credit, github_actions=github_actions, step_summary=step_summary, out=show)

    log_path, read_paths = spend_log_paths()
    # The meter takes each UTC day's cap from the setting, so a run still
    # going at midnight after the cap's end date gets the default cap.
    meter = SpendMeter(
        cap_setting=cap_setting,
        log_path=log_path,
        read_paths=read_paths,
        run_mode=run_mode,
        dry_run=not publish_to_metaculus,
        side_allowance=side_allowance,
    )
    show(cap_setting.describe(meter.day))
    show(meter.describe_split())
    show(reservation_text(question_reservation, ensemble_size))
    show(meter.summary_line().replace(" in this run", " so far, before this run"))
    # P2's shadow, apart from the daily cap: said beside it at shadow, or when
    # today has shadow lines (the switch turned since), counted as its book
    # counts it.
    if p2_mode == "shadow" or meter.shadow_lines_today > 0:
        show(shadow_day_text(meter.shadow_booked_today, p2_allowance))
    # Every skip, failure and fallback of this run is an alert (alerts.py).
    alert_book = AlertBook(
        run_mode=run_mode,
        dry_run=not publish_to_metaculus,
        github_actions=github_actions,
        enabled=alerts_on,
        # The bot's clock, so that a once-a-day alert keeps the bot's day.
        clock=_utc_now,
    )
    if ensemble_clash is not None:
        alert_book.add("setting_ignored", detail=ensemble_clash)
    # A spend-log line that cannot be read no longer stops the run (spend.py):
    # it is skipped, counted against today's cap if it could be today's, and
    # said here so that it gets fixed.
    for bad in meter.unreadable_lines:
        if bad.counted:
            alert_book.add(
                "spend_line_unreadable",
                detail=(
                    f"line {bad.line} of {bad.path} cannot be read: skipped, and counted as "
                    f"US${money_display(meter.unreadable_line_counts_as)} of today's cap until it is fixed"
                ),
            )
        else:
            logger.warning(
                f"Line {bad.line} of {bad.path} cannot be read; it lies between earlier days' "
                "lines, so it is skipped and not counted"
            )

    # L6: the days the credit left covers at the last 7 days' spending
    # (credit.py), raised once a UTC day. An Unknown credit or no spending on
    # record raises nothing, and a check that fails never stops the run.
    try:
        burn_day = utc_day(_utc_now())
        # Every line counts, P2's shadow included (the same key pays it); the
        # warning names the shadow's part when it had one.
        runway = credit.runway_warning(
            key_credit,
            credit.daily_burn(read_paths, burn_day),
            credit.daily_burn(read_paths, burn_day, only_event=SHADOW_CALL_EVENT),
        )
    except Exception as error:
        runway = None
        logger.warning(f"The credit runway check was skipped: {type(error).__name__}")
    if runway is not None:
        credit.say_runway(runway, step_summary=step_summary, out=show)
        alert_book.add("credit_runway", detail=credit.RUNWAY_DETAIL)

    # Configure the bot. The models are set at the top of this file and in
    # routing.py (DEFAULT_FORECASTER, HIGH_VALUE_FORECASTER).
    bot = GlassEarthBot(
        run_mode=run_mode,
        spend_meter=meter,
        ensemble_size=ensemble_size,
        high_value_model=high_value_model,
        question_reservation_usd=question_reservation,
        ledger_key=ledger_key,
        alerts=alert_book,
        run_budget=run_budget,
        parallel_questions=parallel_questions,
        max_failed_runs=max_failed_runs,
        fallback_forecaster=fallback_forecaster,
        degrade_before_skip=degrade,
        read_back=read_back,
        second_lab=second_lab,
        code_reader=code_reader,
        connection_retry=connection_retry,
        p2_numeric=p2_mode,
        p2_even_floor=p2_floor,
        p2_shadow_allowance=p2_allowance,
        parity_settings=parity_settings,
        asknews=asknews_source.build(asknews_settings, meter),
        research_reports_per_question=1,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        # A dry run keeps its full reports for reading; git ignores this folder.
        folder_to_save_reports_to=(
            DRY_RUN_LEDGER_PATH.parent.as_posix() if args.dry_run else None
        ),
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
    )
    if bot.p2_shadow_off_why is not None:
        show(f"P2 shadow: off for this run: its allowance's book was not made ({bot.p2_shadow_off_why}).")

    # Comments an earlier run could not post go first, whether or not any
    # question is open now (comments.py). Only a publishing run posts.
    bot._post_waiting_comments()

    # Before forecasting, a live run reveals the sealed forecasts whose
    # questions Metaculus now reports closed or resolved.
    if publish_to_metaculus:
        assert ledger_key is not None
        _reveal_closed_questions(
            ledger_key,
            post_statuses if post_statuses is not None else metaculus_post_statuses,
            github_actions=github_actions,
            step_summary=step_summary,
        )
        # Then P2's shadow notes whose questions the ledger has revealed, with
        # no request. Only the tournament workflow commits their file.
        if run_mode == "tournament" and SHADOW_LEDGER_PATH.exists():
            _reveal_shadow_notes(ledger_key, github_actions=github_actions, step_summary=step_summary)

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below. Targets run in order of prize value, so the cap
    # reaches the FutureEval tournament first.
    client = MetaculusClient()
    if args.question_url:
        bot.skip_previously_forecasted_questions = False
        found = bot.metaculus_client.get_question_by_url(
            args.question_url, group_question_mode="unpack_subquestions"
        )
        questions = found if isinstance(found, list) else [found]
        questions = [q for q in questions if q.state in (None, QuestionState.OPEN)]
        if args.max_questions is not None:
            questions = questions[: args.max_questions]
        forecast_reports = asyncio.run(
            bot.forecast_questions(questions, return_exceptions=True)
        )
    elif run_mode == "tournament":
        # The season's tournaments (season.py), the bot tournament first.
        forecast_reports = []
        for name, target in season.targets(pulse_on):
            forecast_reports += asyncio.run(
                _forecast_target(
                    bot,
                    target,
                    args.max_questions,
                    season if name == "FutureEval" else None,
                )
            )
    elif run_mode == "market_pulse":
        # Market Pulse questions are forecast again on a schedule (reforecast.py).
        forecast_reports = asyncio.run(
            _forecast_target(bot, season.market_pulse, args.max_questions)
        )
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            _forecast_target(bot, client.CURRENT_METACULUS_CUP_ID, args.max_questions)
        )
    else:
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            _forecast_target(bot, "bot-testing-area", args.max_questions)
        )

    # The template's report summary and banner name each question and can
    # quote errors, so in a quiet run they go only to the log file (as does
    # any print), and each question's outcome has already been noted.
    # The template's summary raises when any question failed, which used to
    # end the run here, before the spend line, the credit check and the
    # alerts. Each failed question is already an alert, so the error is kept
    # for the end of the run.
    summary_error: Exception | None = None
    try:
        bot.log_report_summary(forecast_reports)
    except Exception as error:
        summary_error = error
        logger.error(f"The report summary raised {error_kind(error)}", exc_info=True)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=tournament_url(run_mode, season),
    )
    show(meter.summary_line())
    # P2's shadow beside it: at shadow, its book before this run's pass, whose
    # own line gives the day's total after it. A failure here is said and the
    # run ends as it would have (house rule 4).
    try:
        if bot.p2_book is not None:
            show(bot.p2_book.day_line(before_pass=True))
        elif p2_mode == "shadow" or meter.shadow_lines_today > 0:
            show(shadow_day_text(meter.shadow_booked_today, p2_allowance))
    except Exception as error:
        logger.warning(f"P2 shadow: its day line could not be made ({error_kind(error)})")
        show(f"P2 shadow: its day line could not be made ({error_kind(error)}); every live forecast of this run stands.")
    if bot.skipped_not_due:
        show(f"{len(bot.skipped_not_due)} Market Pulse question(s) were not due for a new forecast.")
    # With all forecasting done: on GitHub, a publishing run with low credit
    # ends with a failing exit code once per UTC day, so that GitHub emails
    # the owner. The day goes in forecasts/credit_warnings.jsonl first.
    failure = credit.end_of_run_failure(
        key_credit,
        github_actions=github_actions,
        dry_run=not publish_to_metaculus,
        run_mode=run_mode,
        step_summary=step_summary,
    )
    # The same way out for a new error-level alert (a skip, a failed question,
    # a listing that failed): after all forecasting, at most once per UTC day
    # for the same question and kind.
    show(alert_book.summary_line())
    alert_failure = alert_book.finish(step_summary)
    # P2's shadow: asked after every live forecast, post, comment and spend
    # line of this run, the credit check and the alerts, from its own
    # allowance. Nothing it does changes how the run ends, below.
    if p2_mode == "shadow":
        _run_p2_shadow_pass(bot, began=began, read_paths=read_paths, key_credit=key_credit)
    if alert_failure is not None or failure is not None:
        raise SystemExit(" ".join(text for text in (alert_failure, failure) if text))
    alerts_can_fail_the_run = alert_book.enabled and github_actions and publish_to_metaculus
    if summary_error is not None and not alerts_can_fail_the_run:
        # No alert can end this run with a failure (a dry run, a run off
        # GitHub, or alerts switched off), so a failed question ends it as it
        # always did. With alerts on, a question that keeps failing fails one
        # run per UTC day, not every run.
        raise summary_error
    return forecast_reports


def main(argv: Sequence[str] | None = None) -> int:
    """
    The command line (python main.py). A live run on GitHub Actions shows
    only content-free lines and keeps everything else in a log file on the
    runner (run_log.py); an exception that ends it shows as its type only.
    Any other run logs to the console as before.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(argv)
    if not quiet_wanted(publishing=not args.dry_run):
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        run(argv)
        return 0
    path = start_quiet()
    show(
        "Live run on GitHub Actions: this log shows only lines with no question content. "
        f"The full log stays on the runner as {path.name} and is never uploaded or committed."
    )
    try:
        run(argv)
    except SystemExit as stop:
        return public_exit(stop)
    except BaseException as error:  # never the message: it can hold model output
        logger.error("The run stopped on an exception", exc_info=True)
        show(f"Stopped: {error_kind(error)}. {DETAILS}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
