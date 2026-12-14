"""
Shadow mode for the research loop (A1): after the live path has posted on a
MiniBench question, and while the question is still open, the loop
(agent_loop.py) researches and forecasts it too. It posts nothing. What it
found (its forecast, reasoning, cost and timings) is sealed to Alex's public
key (shadow_seal.py) and kept on the shadow-log branch, never on main.

The workflow (.github/workflows/shadow_loop.yaml) runs three jobs:
- cards: finds the posted questions that are due, reads each post once from
  Metaculus, strips every crowd field, and hands the loop job encrypted
  cards and a plan of ids, times, reason codes and money;
- loop: runs the research loop on the cards, 8 at once, soonest close first,
  with no Metaculus token at all, and writes sealed records to out/;
- record: checks every line (record_gate) and appends them to shadow/ on the
  shadow-log branch.

Why it cannot delay, block or change a live post:
1. Its own workflow and concurrency group (glass-earth-shadow), so GitHub
   never queues or cancels a live run behind it. It is off until Alex sets
   the repository variable GLASS_EARTH_SHADOW to true, and no push or pull
   request starts it.
2. It never writes main: only shadow-log, so the live run's commits never
   race it.
3. Its spending is its own: its caps (spend.ShadowCaps), its run budget, the
   question cap of US$1.50 (rule) and the worst case of every paid call
   reserved before the call (spend.ShadowSpendMeter), on its own spend log.
   The live meter reads only forecasts/spend.jsonl.
4. It cannot post: publishing is off, the client is NoPostClient, and the
   loop job has no Metaculus token.
5. It gives way: the cards job plans nothing while a live run is queued or
   running, and every start keeps the shared key's credit above a floor of
   at least twice the live daily cap.
6. The live code imports none of this (a test checks it).
7. Its Metaculus reads are one GET a due post, 3.5 s apart (rule), in the
   cards job only; a 403 or 429 stops them.

Every job is quiet on GitHub Actions (run_log.start_quiet): the public log
shows counts, ids, reason codes and money only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import copy
import inspect
import json
import logging
import os
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import requests
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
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
import main as live_main
import python_tool
import run_log
import shadow_seal
import web_tools
from agent_loop import (
    FinalTurnFailed,
    InputRefused,
    KeyRefused,
    LoopLimits,
    ModelTimedOut,
    OutOfCredit,
    QuestionRun,
    RateLimited,
    ShadowForecaster,
    metered_completion,
    run_question,
    schema_names,
)
from alerts import AlertBook, safe_detail
from sealed_ledger import (
    BOX_LINE_FIELDS,
    SEALED_LINE_FIELDS,
    append_json_line,
    is_sealed_line,
    public_url,
    read_json_lines,
    utc_text,
)
from season import Season, season_from_env
from spend import (
    CAP_ENV,
    CAP_UNTIL_ENV,
    DEFAULT_DAILY_CAP_USD,
    SHADOW_QUESTION_CAP_USD,
    SHADOW_RUN_MODE,
    SPEND_VERSION,
    ZERO,
    DailyCapSetting,
    QuestionCapReached,
    ShadowCaps,
    ShadowSpendMeter,
    SpendCapReached,
    amount_setting,
    money_text,
    shadow_caps_from_env,
    shadow_run_budget,
    shadow_spent,
    to_decimal,
    utc_day,
    utc_day_setting,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants

# (e) How far back the cards job looks for posted questions.
LOOKBACK = timedelta(hours=3)
# (c) 20 minutes for a question plus 5 minutes (e) of slack: a question
# closing sooner is never started.
START_MARGIN = timedelta(minutes=25)
# (e) A question's work ends this long before its close.
CLOSE_GAP = timedelta(minutes=2)
# Every key under which Metaculus gives the crowd's view, deleted at any depth.
CROWD_KEYS = (
    "aggregations",
    "previous_forecasts",
    "forecasts",
    "community_prediction",
    "nr_forecasters",
    "forecasts_count",
    "num_forecasters",
    "num_predictions",
)
# Replaced, not deleted: the library's conditional parser reads it.
MY_FORECASTS = "my_forecasts"
POST_URL = re.compile(r"^https://www\.metaculus\.com/questions/(\d+)/?$")
METACULUS_API = "https://www.metaculus.com/api"
# (rule) forecasting-tools' defaults: 3.5 s between requests, 30 s a request.
METACULUS_GAP_S = 3.5
METACULUS_TIMEOUT_S = 30.0
METACULUS_STOP_STATUSES = frozenset({403, 429})
# (e) After a 429 from OpenRouter, no question starts for 10 minutes.
RATE_PAUSE_S = 600.0
# (e) The loop job stops starting questions at 170 minutes; its step stops at
# 195 and the job at 200 (the workflow).
STOP_STARTING_S = 170 * 60.0
# (e) An earlier run is looked for from the day before the newest run the record job recorded: a run
# that waited in the group was made before that run's record, by at most its 225 minutes (the workflow).
UNRECORDED_MARGIN = timedelta(days=1)
# The workflows that post with the bot's Metaculus token. The cards job plans
# nothing while a run of either is queued or running.
LIVE_WORKFLOWS = ("run_bot_on_tournament.yaml", "run_bot_on_metaculus_cup.yaml")
SHADOW_WORKFLOW = "shadow_loop.yaml"
# The branch that holds the shadow log (log_dir is shadow/ on it).
LOG_BRANCH = "shadow-log"
GITHUB_API = "https://api.github.com"
GITHUB_TIMEOUT_S = 20.0

# The shadow-log files (log_dir is shadow/ on the shadow-log branch).
SEALED_FILE = "sealed.jsonl"
BOXES_FILE = "boxes.jsonl"
STATUS_FILE = "status.jsonl"
SPEND_FILE = "spend.jsonl"
ALERTS_FILE = "alerts.jsonl"
RUNS_FILE = "runs.jsonl"
OUT_FILES = (SEALED_FILE, BOXES_FILE, STATUS_FILE, SPEND_FILE, ALERTS_FILE)
PLAN_FILE = "plan.json"
CARDS_FILE = "cards.bin"

# The record (e): its parts and its size.
TOOL_LOG_ENTRIES = 120
# (rule) The loop calls kept in a record (agent_loop.call_record): about 9,400 bytes for 60 (c: 156 each, with
# six-digit counts).
LOOP_CALL_ENTRIES = 60
ARGUMENT_CHARS = 200
REASONING_CHARS = 40_000
NOTES_CHARS = 20_000
RECORD_BYTES = 200_000
BOX_BYTES = 300_000
# (e) A sentence that shares this many consecutive words with the card is dropped.
COPIED_WORDS = 8

STATUS_FIELDS = (
    "question_id",
    "url",
    "run_id",
    "status",
    "stop_reason",
    "started_at_utc",
    "finished_at_utc",
    "seconds",
    "turns",
    "tool_calls",
    "cost_usd",
    "python_on",
    "search_route",
    # 401, 402 or 403: the status that turned search_web off for the question. 429: its search stayed on, but at
    # least one search met a 429 and never got its answer. Else null.
    "search_off",
    "seal_sha256",
    "recorded_at_utc",
)
STATUSES = frozenset({"completed", "failed", "overrun", "late", "not_started", "not_due"})
# Every field a spend line may hold: what spend.SpendMeter writes, and the
# record job's run_lost line.
SPEND_FIELDS = frozenset(
    {
        "spend_version", "recorded_at_utc", "utc_day", "run_mode", "dry_run", "event", "question_id",
        "post_id", "purpose", "model", "web_search", "outcome", "prompt_tokens", "completion_tokens",
        "cached_prompt_tokens", "cost_usd", "cost_source", "worst_case_usd", "cap_basis_usd",
        "over_cap_allowance_usd", "rested", "url", "reason", "reservation_usd", "daily_cap_usd",
        "part_cap_usd", "prices_retrieved_at_utc", "code_commit", "run_url", "run_id", "run_budget_usd",
        "booked_usd",
    }
)
ALERT_FIELDS = frozenset(
    {
        "alerts_version", "recorded_at_utc", "utc_day", "kind", "level", "question_id", "post_id", "url",
        "detail", "new_today", "run_mode", "dry_run", "code_commit", "run_url",
    }
)
# No line outside a box may hold any of these keys, at any depth.
FORECAST_KEYS = frozenset(
    {
        "probability", "probability_yes", "probability_yes_per_category", "continuous_cdf", "forecast",
        "final_forecast", "prediction", "reasoning", "research_notes", "tool_log", "answer", "loop_calls",
    }
)
RUNS_VERSION = 1
PLAN_VERSION = 1
CARD_VERSION = 1

# ------------------------------------------------------------------ settings

SWITCH_ENV = "GLASS_EARTH_SHADOW"
CREDIT_FLOOR_ENV = "GLASS_EARTH_SHADOW_CREDIT_FLOOR_USD"
HANDOFF_KEY_ENV = "GLASS_EARTH_SHADOW_HANDOFF_KEY"
PARALLEL_ENV = "GLASS_EARTH_SHADOW_PARALLEL"
EFFORT_ENV = "GLASS_EARTH_SHADOW_EFFORT"
# The outcome of the cards job's checkout of the shadow log (steps.log.outcome); unset outside Actions.
LOG_CHECKOUT_ENV = "GLASS_EARTH_SHADOW_LOG_CHECKOUT"
# (rule) 8 at once at most, as the live path.
DEFAULT_PARALLEL = 8
MAX_PARALLEL = 8
EFFORTS = ("low", "medium", "high")
# (e)
DEFAULT_EFFORT = "medium"
HANDOFF_KEY_BYTES = 32
HANDOFF_NONCE_BYTES = 12


class ShadowSettingError(ValueError):
    """A shadow setting the shadow cannot use, so the job stops."""


class ShadowHandoffError(ValueError):
    """The cards could not be opened: a wrong key, a wrong run, or a changed file."""


class MetaculusStopped(RuntimeError):
    """Metaculus answered 403 or 429, so no further request is made."""


class LiveRunBusy(RuntimeError):
    """A live run was queued or running before a Metaculus read, so the cards job reads no more and plans nothing."""


@dataclass(frozen=True)
class ShadowSettings:
    """Every shadow setting (A1 design, section 5). Unset means off, or nothing starts."""

    on: bool
    caps: ShadowCaps
    credit_floor_usd: Decimal | None
    seal_public_key: str | None
    handoff_key: bytes | None
    parallel: int
    effort: str
    search_route: str
    news_price_usd: Decimal | None
    python_switch: bool
    live_daily_cap: DailyCapSetting
    season: Season

    def live_cap_on(self, day: str) -> Decimal:
        return self.live_daily_cap.for_day(day)[0]

    def floor_on(self, day: str) -> Decimal:
        """The credit floor in force: max(the setting, 2 x the live daily cap that day)."""
        floor = self.credit_floor_usd if self.credit_floor_usd is not None else ZERO
        return max(floor, 2 * self.live_cap_on(day))

    def missing_for_cards(self, day: str) -> list[str]:
        """Why the cards job plans nothing, or [] when it may plan."""
        missing = []
        if not self.on:
            missing.append(f"{SWITCH_ENV} is not true")
        daily, total = self.caps.for_day(day)
        if daily <= ZERO or total <= ZERO:
            missing.append("a shadow cap is 0.00, unset or past its end day")
        if self.handoff_key is None:
            missing.append(f"{HANDOFF_KEY_ENV} is unset")
        if self.seal_public_key is None:
            missing.append(f"{shadow_seal.PUBLIC_KEY_ENV} is unset")
        if self.credit_floor_usd is None:
            missing.append(f"{CREDIT_FLOOR_ENV} is unset")
        return missing

    def missing_for_loop(self) -> list[str]:
        """Why the loop job starts nothing, or [] when it may start."""
        missing = []
        if not self.on:
            missing.append(f"{SWITCH_ENV} is not true")
        if self.handoff_key is None:
            missing.append(f"{HANDOFF_KEY_ENV} is unset")
        if self.seal_public_key is None:
            missing.append(f"{shadow_seal.PUBLIC_KEY_ENV} is unset")
        if self.credit_floor_usd is None:
            missing.append(f"{CREDIT_FLOOR_ENV} is unset")
        return missing


def _unset(raw: str | None) -> bool:
    # GitHub passes an unset repository variable as an empty string.
    return raw is None or raw.strip() == ""


def _switch(raw: str | None, name: str) -> bool:
    if _unset(raw):
        return False
    text = raw.strip().lower()  # type: ignore[union-attr]
    if text == "true":
        return True
    if text == "false":
        return False
    raise ShadowSettingError(f"{name} must be true or false, but it is {raw!r}. Leave it unset for off.")


def handoff_key_from_text(raw: str | None) -> bytes | None:
    """The handoff key: base64 of 32 bytes, or None when unset. The error never repeats the value."""
    if _unset(raw):
        return None
    try:
        return shadow_seal.key_bytes_from_text(raw, HANDOFF_KEY_ENV)
    except shadow_seal.ShadowSealError as error:
        raise ShadowSettingError(str(error)) from None


def live_daily_cap_from_env(environ: Mapping[str, str]) -> DailyCapSetting:
    """The live daily cap, read only for the credit floor: GLASS_EARTH_DAILY_CAP_USD and its end day."""
    raw = environ.get(CAP_ENV)
    cap = DEFAULT_DAILY_CAP_USD if _unset(raw) else amount_setting(raw or "", CAP_ENV)
    until = utc_day_setting(environ.get(CAP_UNTIL_ENV))
    if cap < ZERO:
        raise ShadowSettingError(f"{CAP_ENV} cannot be negative")
    return DailyCapSetting(cap=cap, until_utc_day=until)


def settings_from_env(environ: Mapping[str, str]) -> ShadowSettings:
    """Every shadow setting from the environment. A value the shadow cannot use stops the job."""
    try:
        on = _switch(environ.get(SWITCH_ENV), SWITCH_ENV)
        caps = shadow_caps_from_env(environ)
        raw_floor = environ.get(CREDIT_FLOOR_ENV)
        floor = None
        if not _unset(raw_floor):
            floor = amount_setting(raw_floor or "", CREDIT_FLOOR_ENV)
            if floor < ZERO:
                raise ShadowSettingError(f"{CREDIT_FLOOR_ENV} cannot be negative, but it is {raw_floor!r}.")
        raw_public = environ.get(shadow_seal.PUBLIC_KEY_ENV)
        public = None
        if not _unset(raw_public):
            shadow_seal.public_key_from_text(raw_public)
            public = (raw_public or "").strip()
        handoff = handoff_key_from_text(environ.get(HANDOFF_KEY_ENV))
        raw_parallel = environ.get(PARALLEL_ENV)
        parallel = DEFAULT_PARALLEL
        if not _unset(raw_parallel):
            text = (raw_parallel or "").strip()
            if not text.isdigit() or not 1 <= int(text) <= MAX_PARALLEL:
                raise ShadowSettingError(
                    f"{PARALLEL_ENV} must be a whole number from 1 to {MAX_PARALLEL}, but it is {raw_parallel!r}."
                )
            parallel = int(text)
        raw_effort = environ.get(EFFORT_ENV)
        effort = DEFAULT_EFFORT
        if not _unset(raw_effort):
            effort = (raw_effort or "").strip().lower()
            if effort not in EFFORTS:
                raise ShadowSettingError(
                    f"{EFFORT_ENV} must be one of {', '.join(EFFORTS)}, but it is {raw_effort!r}."
                )
        return ShadowSettings(
            on=on,
            caps=caps,
            credit_floor_usd=floor,
            seal_public_key=public,
            handoff_key=handoff,
            parallel=parallel,
            effort=effort,
            search_route=web_tools.search_route_from_env(environ),
            news_price_usd=web_tools.news_settings_from_env(environ),
            python_switch=python_tool.switch_from_env(environ),
            live_daily_cap=live_daily_cap_from_env(environ),
            season=season_from_env(environ),
        )
    except ShadowSettingError:
        raise
    except shadow_seal.ShadowSealError as error:
        raise ShadowSettingError(str(error)) from None
    except ValueError as error:
        raise ShadowSettingError(str(error)) from error


# ------------------------------------------------------------------ the cards job: what is due


def _parse_utc(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        moment = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return moment.replace(tzinfo=timezone.utc)


def _is_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def posted_lines(ledger: Path, *, now: datetime, lookback: timedelta = LOOKBACK) -> list[dict[str, Any]]:
    """
    The ledger's sealed lines recorded in the last `lookback`, each with
    SEALED_LINE_FIELDS only. Nothing else in the ledger is kept.
    """
    found: list[dict[str, Any]] = []
    for line in read_json_lines(ledger):
        if not is_sealed_line(line) or not _is_id(line.get("question_id")):
            continue
        moment = _parse_utc(line.get("recorded_at_utc"))
        if moment is None or not now - lookback <= moment <= now:
            continue
        found.append({name: line.get(name) for name in SEALED_LINE_FIELDS})
    return found


def post_id_from_url(url: Any) -> int | None:
    """The post id in a question's page address, with or without its last slash; None for anything else."""
    if not isinstance(url, str):
        return None
    match = POST_URL.fullmatch(url)
    return int(match.group(1)) if match else None


def shadowed_ids(status_path: Path) -> set[int]:
    """The question ids with a shadow status line of any kind."""
    return {line["question_id"] for line in read_json_lines(status_path) if _is_id(line.get("question_id"))}


def strip_crowd_json(value: Any) -> Any:
    """
    A copy of a post's JSON with every CROWD_KEYS key deleted at any depth,
    and every my_forecasts replaced by an empty history (deleting it would
    break the library's conditional parser).
    """
    if isinstance(value, dict):
        stripped: dict[str, Any] = {}
        for key, item in value.items():
            if key in CROWD_KEYS:
                continue
            if key == MY_FORECASTS:
                stripped[key] = {"history": [], "latest": None}
                continue
            stripped[key] = strip_crowd_json(item)
        return stripped
    if isinstance(value, list):
        return [strip_crowd_json(item) for item in value]
    return value


class MetaculusReader:
    """
    The shadow's only Metaculus client: one GET a post, METACULUS_GAP_S
    apart, METACULUS_TIMEOUT_S each, never retried. A 403 or 429 stops every
    later request of the job.
    """

    def __init__(
        self,
        *,
        token: str | None,
        base_url: str = METACULUS_API,
        get: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = time.sleep,
        gap_s: float = METACULUS_GAP_S,
        timeout_s: float = METACULUS_TIMEOUT_S,
    ) -> None:
        if not token or not token.strip():
            raise ShadowSettingError("METACULUS_TOKEN is not set, so the cards job cannot read a post")
        self._token = token.strip()
        self.base_url = base_url.rstrip("/")
        self._get = get if get is not None else requests.get
        self.clock = clock
        self.sleep = sleep
        self.gap_s = gap_s
        self.timeout_s = timeout_s
        self.requests = 0
        self.stopped: str | None = None
        self._last: float | None = None

    def wait_turn(self) -> None:
        """Waits until gap_s has passed since the last request."""
        if self._last is not None:
            wait = self.gap_s - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)

    def post(self, post_id: int) -> dict[str, Any] | None:
        """The post's JSON, or None when it could not be read (or the reader has stopped)."""
        if self.stopped is not None:
            return None
        self.wait_turn()
        self.requests += 1
        try:
            response = self._get(
                f"{self.base_url}/posts/{int(post_id)}/",
                headers={"Authorization": f"Token {self._token}", "Accept-Language": "en"},
                timeout=self.timeout_s,
            )
        except Exception as error:  # one failed read must not stop the job
            logger.warning("Reading post %s failed: %s", post_id, type(error).__name__)
            return None
        finally:
            self._last = self.clock()
        status = getattr(response, "status_code", None)
        if status in METACULUS_STOP_STATUSES:
            self.stopped = f"Metaculus answered {status}"
            logger.warning("Metaculus answered %s: no further request is made in this job.", status)
            return None
        if status != 200:
            logger.warning("Reading post %s gave status %s", post_id, status)
            return None
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            logger.warning("Reading post %s gave no JSON object", post_id)
            return None
        return data


def questions_from_post(post_json: dict[str, Any]) -> list[MetaculusQuestion]:
    """The library's own parser, with group posts unpacked. No client is built: no token, no address."""
    parser = MetaculusClient.__new__(MetaculusClient)
    return parser._post_json_to_questions_while_handling_groups(copy.deepcopy(post_json), "unpack_subquestions")


# ------------------------------------------------------------------ cards

PART_FIELDS = ("parent", "child", "question_yes", "question_no")
KEPT_FIELDS: frozenset[str] = frozenset(
    {
        "question_text", "background_info", "resolution_criteria", "fine_print", "unit_of_measure",
        "open_time", "published_time", "close_time", "scheduled_resolution_time",
        "id_of_question", "id_of_post", "page_url", "group_question_option", "conditional_type", "question_type",
        "options", "option_is_instance_of",
        "lower_bound", "upper_bound", "open_lower_bound", "open_upper_bound", "zero_point", "cdf_size",
        "nominal_lower_bound", "nominal_upper_bound",
        *PART_FIELDS,
    }
)
DROPPED_FIELDS: frozenset[str] = frozenset(
    {
        "api_json", "community_prediction_at_access_time", "previous_forecasts", "already_forecasted",
        "cp_reveal_time", "num_forecasters", "num_predictions", "includes_bots_in_aggregates",
        "resolution_string", "actual_resolution_time", "custom_metadata", "question_weight",
        "tournament_slugs", "default_project_id", "categories", "question_ids_of_group", "state",
        # Not in the design's lists: when the library read the question. Not needed to forecast it.
        "date_accessed",
    }
)
CARD_CLASSES: dict[str, type[MetaculusQuestion]] = {
    cls.__name__: cls
    for cls in (
        BinaryQuestion,
        MultipleChoiceQuestion,
        NumericQuestion,
        DiscreteQuestion,
        DateQuestion,
        ConditionalQuestion,
    )
}


def shadow_card(question: MetaculusQuestion) -> dict[str, Any]:
    """The question with KEPT_FIELDS only, as JSON; a conditional's four parts carded the same way."""
    name = type(question).__name__
    if name not in CARD_CLASSES:
        raise ValueError(f"The shadow cards no {name}")
    fields = {
        name_ for name_ in type(question).model_fields if name_ in KEPT_FIELDS and name_ not in PART_FIELDS
    }
    card: dict[str, Any] = {"class": name, **question.model_dump(mode="json", include=fields)}
    if isinstance(question, ConditionalQuestion):
        for part in PART_FIELDS:
            card[part] = shadow_card(getattr(question, part))
    return card


def question_from_card(card: Mapping[str, Any]) -> MetaculusQuestion:
    """The question a card describes, with an empty api_json and nothing from the crowd."""
    cls = CARD_CLASSES.get(str(card.get("class")))
    if cls is None:
        raise ValueError(f"Not a card class: {card.get('class')!r}")
    values = {key: value for key, value in card.items() if key != "class" and key not in PART_FIELDS}
    unknown = set(values) - KEPT_FIELDS
    if unknown:
        raise ValueError(f"A card holds fields it may not: {sorted(unknown)}")
    if cls is ConditionalQuestion:
        for part in PART_FIELDS:
            values[part] = question_from_card(card[part])
    values["api_json"] = {}
    return cls.model_validate(values)


def card_ids(card: Mapping[str, Any]) -> list[int]:
    """The question ids a card's forecast would be posted to: four for a conditional."""
    if card.get("class") == ConditionalQuestion.__name__:
        return [card[part]["id_of_question"] for part in PART_FIELDS]
    return [card["id_of_question"]]


def card_close(card: Mapping[str, Any]) -> datetime:
    moment = datetime.fromisoformat(str(card["close_time"]).replace("Z", "+00:00"))
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def due_reason(question: MetaculusQuestion, *, now: datetime, season: Season) -> str | None:
    """None when the question is due for the shadow; else why it never will be."""
    if not season.is_minibench(question.tournament_slugs or []):
        return "not_minibench"
    close = question.close_time
    if close is not None and close.tzinfo is None:
        close = close.replace(tzinfo=timezone.utc)
    if question.state in (QuestionState.CLOSED, QuestionState.RESOLVED) or close is None or close <= now:
        return "closed"
    opens = question.open_time
    if opens is not None and opens.tzinfo is None:
        opens = opens.replace(tzinfo=timezone.utc)
    if question.state == QuestionState.UPCOMING or (opens is not None and opens > now):
        return "not_open"
    if close - now < START_MARGIN:
        return "closing_soon"
    return None


def plan_cards(
    due_lines: Sequence[Mapping[str, Any]],
    *,
    reader: MetaculusReader,
    now: datetime,
    season: Season,
    busy: Callable[[], bool] = lambda: False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    One GET a due post: its questions parsed after strip_crowd_json, then
    carded when due (a group's posted sub-question; a conditional's one card
    for its four ids) or listed as skipped with a reason code. A post that
    could not be read stays due for a later run. Before each GET, once the
    gap since the last has passed, busy() is asked; LiveRunBusy when it is.
    """
    by_post: dict[int, list[int]] = {}
    skipped: list[dict[str, Any]] = []
    for line in due_lines:
        post_id = post_id_from_url(line.get("url"))
        if post_id is None:
            skipped.append({"question_id": line["question_id"], "post_id": None, "reason": "no_post"})
            continue
        by_post.setdefault(post_id, []).append(line["question_id"])
    cards: list[dict[str, Any]] = []
    for post_id, ids in by_post.items():
        if reader.stopped is None:
            reader.wait_turn()
            if busy():
                raise LiveRunBusy(f"a live run was queued or running before post {post_id} was read")
        post = reader.post(post_id)
        if post is None:
            continue
        try:
            questions = questions_from_post(strip_crowd_json(post))
        except Exception as error:  # a post the library cannot read is not read again
            logger.warning("Post %s could not be parsed: %s", post_id, type(error).__name__)
            skipped += [{"question_id": qid, "post_id": post_id, "reason": "unreadable"} for qid in ids]
            continue
        wanted = set(ids)
        for question in questions:
            submitted = live_main._question_ids_submitted_for(question)
            hit = wanted.intersection(submitted)
            if not hit:
                continue
            reason = due_reason(question, now=now, season=season)
            if reason is None:
                cards.append(shadow_card(question))
            else:
                skipped += [{"question_id": qid, "post_id": post_id, "reason": reason} for qid in sorted(hit)]
            wanted -= set(submitted)
        skipped += [{"question_id": qid, "post_id": post_id, "reason": "not_found"} for qid in sorted(wanted)]
    return cards, skipped


# ------------------------------------------------------------------ the cards job: GitHub


class GitHubApi:
    """The few Actions API reads the cards job makes, with the job's read-only GITHUB_TOKEN."""

    def __init__(
        self,
        *,
        token: str,
        repository: str,
        base_url: str = GITHUB_API,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if not token or not repository:
            raise ShadowSettingError("GITHUB_TOKEN and GITHUB_REPOSITORY are needed to check the workflow runs")
        self._token = token
        self.repository = repository
        self.base_url = base_url.rstrip("/")
        self._open = opener

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "GitHubApi":
        return cls(token=environ.get("GITHUB_TOKEN", ""), repository=environ.get("GITHUB_REPOSITORY", ""))

    def _get(self, path: str, params: Mapping[str, Any]) -> Any:
        query = urllib.parse.urlencode({key: value for key, value in params.items() if value is not None})
        request = urllib.request.Request(
            f"{self.base_url}/repos/{self.repository}/{path}" + (f"?{query}" if query else ""),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with self._open(request, timeout=GITHUB_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))

    def workflow_runs(
        self, workflow: str, *, created_since: str | None = None, per_page: int = 100, max_pages: int | None = 6
    ) -> list[dict[str, Any]]:
        """
        The workflow's runs, newest first as GitHub lists them; max_pages None reads every page. A run made
        before created_since (a UTC date) is left out, and the pages stop at the first one. The date is
        checked here: GitHub lists at most 1,000 runs for a query that filters on it.
        """
        runs: list[dict[str, Any]] = []
        page = 0
        while max_pages is None or page < max_pages:
            page += 1
            data = self._get(f"actions/workflows/{workflow}/runs", {"per_page": per_page, "page": page})
            batch = data.get("workflow_runs", []) if isinstance(data, dict) else []
            batch = [run for run in batch if isinstance(run, dict)]
            older = [
                created_since is not None and isinstance(run.get("created_at"), str)
                and run["created_at"][:10] < created_since
                for run in batch
            ]
            runs += [run for run, old in zip(batch, older) if not old]
            if len(batch) < per_page or any(older):
                break
        return runs

    def jobs(self, run_id: int) -> list[dict[str, Any]]:
        """The run's jobs in every attempt: a re-run's jobs do not hide an earlier attempt's loop."""
        data = self._get(f"actions/runs/{int(run_id)}/jobs", {"per_page": 100, "filter": "all"})
        jobs = data.get("jobs", []) if isinstance(data, dict) else []
        return [job for job in jobs if isinstance(job, dict)]

    def branch_exists(self, branch: str) -> bool:
        """Whether the branch exists: GitHub answers 404 when it does not. Any other failure raises."""
        try:
            self._get(f"branches/{urllib.parse.quote(branch, safe='')}", {})
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            raise
        return True


def log_unreadable(api: Any, log_dir: Path, checkout_outcome: str) -> str | None:
    """
    Why the shadow log cannot be read, or None when it can, or when there is
    none yet (the branch does not exist before the first record run). The
    log is read when its folder is there and its checkout did not fail. A
    checkout that succeeded with no folder in it holds an empty log: a record
    job that wrote no line pushes the branch with .gitattributes alone, and
    the check for unrecorded runs then names that run. Otherwise GitHub is
    asked whether the branch exists.
    """
    if log_dir.is_dir() and checkout_outcome in ("", "success"):
        return None
    if checkout_outcome == "success" and log_dir.parent.is_dir():
        return None
    try:
        exists = api.branch_exists(LOG_BRANCH)
    except Exception as error:  # nothing can be planned without knowing
        return (f"the shadow log was not read and GitHub did not say whether {LOG_BRANCH} exists "
                f"({type(error).__name__})")
    if exists:
        return f"{LOG_BRANCH} exists but its log was not read (checkout: {checkout_outcome or 'not known'})"
    return None


def live_runs_busy(api: Any) -> bool:
    """Whether a run of a live workflow is queued, waiting or running."""
    for workflow in LIVE_WORKFLOWS:
        for run in api.workflow_runs(workflow, per_page=20, max_pages=1):
            if run.get("status") != "completed":
                return True
    return False


def _run_id_of(value: Any) -> int | None:
    if _is_id(value):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def recorded_run_ids(runs_path: Path) -> set[int]:
    return {run_id for line in read_json_lines(runs_path) if (run_id := _run_id_of(line.get("run_id"))) is not None}


def unrecorded_runs(
    api: Any, runs_path: Path, *, now: datetime | None = None, current_run_id: int | None = None
) -> list[int]:
    """
    The runs of this workflow whose loop or record job was not skipped, that
    did not succeed, and that runs.jsonl does not hold. A run that succeeded
    recorded itself: its record job pushed. The jobs come from the Actions
    API, so the check needs no artifact. Runs are looked for back to the day
    before the newest run the record job recorded, with no limit on age or
    count: no run after a lost one records until it is recovered, so the
    halt lasts until then. (now is not used.)
    """
    lines = read_json_lines(runs_path)
    recorded = {run_id for line in lines if (run_id := _run_id_of(line.get("run_id"))) is not None}
    # A recovered run's line is written by hand, so its time does not move the start.
    times = [
        when for line in lines
        if line.get("outcome") != "recovered" and (when := _parse_utc(line.get("recorded_at_utc"))) is not None
    ]
    since = (max(times) - UNRECORDED_MARGIN).date().isoformat() if times else None
    found: list[int] = []
    for run in api.workflow_runs(SHADOW_WORKFLOW, created_since=since, max_pages=None):
        run_id = _run_id_of(run.get("id"))
        if run_id is None or run_id == current_run_id or run_id in recorded:
            continue
        if run.get("status") != "completed" or run.get("conclusion") in ("success", "skipped"):
            continue
        jobs = api.jobs(run_id)
        if any(job.get("name") in ("loop", "record") and job.get("conclusion") != "skipped" for job in jobs):
            found.append(run_id)
    return sorted(found)


def day_stopped(runs_path: Path, day: str) -> bool:
    """Whether a run this UTC day met a 402 (OpenRouter out of credit): later runs that day plan nothing."""
    return any(line.get("day_stop") == day for line in read_json_lines(runs_path))


# ------------------------------------------------------------------ the handoff


def seal_handoff(plan_and_cards: Mapping[str, Any], key: bytes, run_id: str) -> bytes:
    """AES-GCM under the handoff key: a random 12-byte nonce, then the ciphertext; the run id is associated data."""
    if not isinstance(key, bytes) or len(key) != HANDOFF_KEY_BYTES:
        raise ShadowHandoffError("The handoff key must be 32 bytes")
    nonce = secrets.token_bytes(HANDOFF_NONCE_BYTES)
    plaintext = json.dumps(plan_and_cards, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return nonce + AESGCM(key).encrypt(nonce, plaintext, str(run_id).encode("ascii"))


def open_handoff(blob: bytes, key: bytes, run_id: str) -> dict[str, Any]:
    if not isinstance(key, bytes) or len(key) != HANDOFF_KEY_BYTES:
        raise ShadowHandoffError("The handoff key must be 32 bytes")
    if len(blob) <= HANDOFF_NONCE_BYTES:
        raise ShadowHandoffError("The cards file is too short")
    try:
        plaintext = AESGCM(key).decrypt(
            blob[:HANDOFF_NONCE_BYTES], blob[HANDOFF_NONCE_BYTES:], str(run_id).encode("ascii")
        )
    except InvalidTag:
        raise ShadowHandoffError("The cards do not open with this key and run id, or they were changed") from None
    value = json.loads(plaintext.decode("utf-8"))
    if not isinstance(value, dict):
        raise ShadowHandoffError("The cards file holds no object")
    return value


# ------------------------------------------------------------------ the cards job


@dataclass(frozen=True)
class CardsPaths:
    ledger: Path
    log_dir: Path
    out_dir: Path


def run_id_from_env(environ: Mapping[str, str]) -> str:
    run_id = (environ.get("GITHUB_RUN_ID") or "").strip()
    return run_id if run_id.isdigit() else "0"


def run_attempt_from_env(environ: Mapping[str, str]) -> int:
    """
    The run's attempt: 1, or more for a re-run, which keeps the run id. Unset
    outside Actions (1); a value that is not a whole number counts as a re-run.
    """
    attempt = (environ.get("GITHUB_RUN_ATTEMPT") or "").strip()
    if not attempt:
        return 1
    return int(attempt) if attempt.isdigit() and int(attempt) >= 1 else 2


def _re_run_text(environ: Mapping[str, str]) -> str:
    attempt = (environ.get("GITHUB_RUN_ATTEMPT") or "").strip()
    return (f"run {run_id_from_env(environ)} is a re-run (attempt {attempt}), "
            "which would spend again under a run id already planned")


def run_url_from_env(environ: Mapping[str, str]) -> str | None:
    server, repository, run_id = (
        environ.get("GITHUB_SERVER_URL"),
        environ.get("GITHUB_REPOSITORY"),
        environ.get("GITHUB_RUN_ID"),
    )
    return f"{server}/{repository}/actions/runs/{run_id}" if server and repository and run_id else None


def write_outputs(environ: Mapping[str, str], outputs: Mapping[str, str]) -> None:
    """The job's outputs, for the workflow's later jobs (GITHUB_OUTPUT)."""
    path = environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8", newline="\n") as file:
        for name, value in outputs.items():
            file.write(f"{name}={value}\n")


def read_spend_lines(path: Path) -> list[dict[str, Any]]:
    """
    The shadow's spend lines. A line that cannot be read counts as one
    question's cap on every day (shadow_spent errs high on it).
    """
    if not path.exists():
        return []
    lines: list[dict[str, Any]] = []
    for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not text.strip():
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = None
        if not isinstance(value, dict):
            value = {"event": "run_lost", "cap_basis_usd": None, "utc_day": None}
        lines.append(value)
    return lines


def _show(text: str) -> None:
    run_log.show(text)


def cards_command(
    environ: Mapping[str, str],
    *,
    now: datetime,
    paths: CardsPaths,
    reader: MetaculusReader | None = None,
    api: Any = None,
) -> int:
    """
    The cards job (section 11): settings, the halt on a log it cannot read
    and on an unrecorded run, the yield to a live run, the due lines, one GET
    a due post, the cards and skips, the run budget, plan.json, cards.bin and
    the outputs.
    """
    outputs = {"loop": "no", "record": "no"}
    today = utc_day(now)
    settings = settings_from_env(environ)
    missing = settings.missing_for_cards(today)
    if missing:
        _show("Shadow: nothing planned: " + "; ".join(missing) + ".")
        write_outputs(environ, outputs)
        return 0
    if run_attempt_from_env(environ) > 1:
        _show(f"Shadow halted: {_re_run_text(environ)}. Nothing is planned; a new run plans afresh.")
        write_outputs(environ, outputs)
        return 1
    run_id = run_id_from_env(environ)
    api = api if api is not None else GitHubApi.from_env(environ)
    unreadable = log_unreadable(api, paths.log_dir, (environ.get(LOG_CHECKOUT_ENV) or "").strip())
    if unreadable:
        _show(f"Shadow halted: {unreadable}. Nothing is planned until the log can be read.")
        write_outputs(environ, outputs)
        return 1
    runs_path = paths.log_dir / RUNS_FILE
    unrecorded = unrecorded_runs(api, runs_path, now=now, current_run_id=int(run_id))
    if unrecorded:
        _show(
            "Shadow halted: earlier runs spent and were not recorded: "
            + ", ".join(str(run) for run in unrecorded)
            + ". Record each with: python shadow.py recover --run-id N --log shadow."
        )
        write_outputs(environ, outputs)
        return 1
    if live_runs_busy(api):
        _show("Shadow: a live run is queued or running, so nothing is planned.")
        write_outputs(environ, outputs)
        return 0
    if day_stopped(runs_path, today):
        _show("Shadow: OpenRouter answered 402 earlier this UTC day, so nothing is planned until tomorrow.")
        write_outputs(environ, outputs)
        return 0
    shadowed = shadowed_ids(paths.log_dir / STATUS_FILE)
    due_lines: list[dict[str, Any]] = []
    seen: set[int] = set()
    for line in posted_lines(paths.ledger, now=now):
        question_id = line["question_id"]
        if question_id in shadowed or question_id in seen:
            continue
        seen.add(question_id)
        due_lines.append(line)
    if not due_lines:
        _show("Shadow: no posted question is due.")
        write_outputs(environ, outputs)
        return 0
    spend_lines = read_spend_lines(paths.log_dir / SPEND_FILE)
    spent_today = shadow_spent(spend_lines, day=today)
    spent_total = shadow_spent(spend_lines, day=None)

    def budget_for(n_due: int) -> Decimal:
        return shadow_run_budget(
            settings.caps, spent_today=spent_today, spent_total=spent_total, n_due=n_due, today=today
        )

    # A post gives at most one card a due line, so this is the most the run
    # could have. Under one question's cap, no post is read: every read uses
    # the token the live path posts with.
    if budget_for(len(due_lines)) < SHADOW_QUESTION_CAP_USD:
        _show(
            f"Shadow: the shadow caps have under one question's US${money_text(SHADOW_QUESTION_CAP_USD)} left, "
            "so nothing is planned and no post is read."
        )
        write_outputs(environ, outputs)
        return 0
    reader = reader if reader is not None else MetaculusReader(token=environ.get("METACULUS_TOKEN"))
    try:
        cards, skipped = plan_cards(
            due_lines, reader=reader, now=now, season=settings.season, busy=lambda: live_runs_busy(api)
        )
    except LiveRunBusy:
        _show(f"Shadow: a live run was queued while the posts were read, so nothing is planned "
              f"({reader.requests} post(s) read).")
        write_outputs(environ, outputs)
        return 0
    budget = budget_for(len(cards))
    planned = cards if budget >= SHADOW_QUESTION_CAP_USD else []
    plan = {
        "plan_version": PLAN_VERSION,
        "run_id": run_id,
        "created_at_utc": utc_text(now),
        "due": [
            {
                "question_ids": card_ids(card),
                "post_id": card.get("id_of_post"),
                "close_time_utc": utc_text(card_close(card)),
            }
            for card in planned
        ],
        "skipped": skipped,
        "run_budget_usd": money_text(budget if planned else ZERO),
    }
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    (paths.out_dir / PLAN_FILE).write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if planned:
        assert settings.handoff_key is not None
        blob = seal_handoff({"run_id": run_id, "cards": planned}, settings.handoff_key, run_id)
        (paths.out_dir / CARDS_FILE).write_bytes(blob)
    outputs["loop"] = "yes" if planned else "no"
    outputs["record"] = "yes" if planned or skipped else "no"
    write_outputs(environ, outputs)
    stopped = f" Metaculus reads stopped: {reader.stopped}." if reader.stopped else ""
    _show(
        f"Shadow plan: {len(planned)} due, {len(cards) - len(planned)} left for a later run, {len(skipped)} skipped, "
        f"{reader.requests} post(s) read, run budget US${money_text(budget if planned else ZERO)}.{stopped}"
    )
    return 0


# ------------------------------------------------------------------ the loop job: what one question did


@dataclass
class Outcome:
    card: dict[str, Any]
    question_ids: list[int]
    status: str = "not_started"
    # For a failed or not-started question: why (a reason code).
    reason: str | None = None
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    seconds: float = 0.0
    run: QuestionRun | None = None
    cost_usd: Decimal = ZERO
    cost_by_purpose: dict[str, Decimal] = field(default_factory=dict)
    python_on: bool = False
    python_why: str | None = None
    search_route: str = "online"
    search_off: int | None = None
    error_kind: str | None = None

    @property
    def stop_reason(self) -> str | None:
        if self.status == "completed" and self.run is not None and self.run.state is not None:
            return self.run.state.stop_reason or None
        return self.reason


def _in_chain(error: BaseException, kinds: tuple[type[BaseException], ...]) -> bool:
    return any(isinstance(item, kinds) for item in agent_loop._chain(error))


def failure_reason(error: BaseException) -> str:
    """
    The reason code of a failed question. The live _make_prediction_with
    wraps every error of its last try in RuntimeError, so the cause chain is
    read, not the error itself.
    """
    if _in_chain(error, (SpendCapReached,)):
        return "money"
    if _in_chain(error, (RateLimited,)):
        return "rate_limited"
    if _in_chain(error, (OutOfCredit,)):
        return "out_of_credit"
    if _in_chain(error, (KeyRefused,)):
        return "key_refused"
    if _in_chain(error, (InputRefused,)):
        return "refused"
    if _in_chain(error, (FinalTurnFailed, live_main.EmptyForecast)):
        return "final_turn"
    if _in_chain(error, (ModelTimedOut,)) or agent_loop.status_of(error) is not None or agent_loop.is_timeout(error):
        return "model_error"
    if _in_chain(error, (ValueError,)):
        return "parse_failure"
    return "error"


def costs_from_log(log_path: Path, question_id: int | None) -> tuple[Decimal, dict[str, Decimal]]:
    """What one question booked on the shadow's spend log, in all and by purpose."""
    total = ZERO
    by_purpose: dict[str, Decimal] = {}
    for line in read_json_lines(log_path):
        if line.get("event") != "model_call" or line.get("question_id") != question_id:
            continue
        try:
            amount = to_decimal(line.get("cap_basis_usd"))
        except (TypeError, ValueError, ArithmeticError):
            continue
        total += amount
        purpose = str(line.get("purpose") or "unknown")
        by_purpose[purpose] = by_purpose.get(purpose, ZERO) + amount
    return total, by_purpose


async def shadow_one(
    card: dict[str, Any],
    *,
    forecaster: ShadowForecaster,
    toolbox_factory: Callable[[], Any],
    meter: ShadowSpendMeter,
    limits: LoopLimits,
    clock: Callable[[], float],
    now_utc: Callable[[], datetime],
    complete: Callable[..., Awaitable[Any]] = metered_completion,
    search_route: str = "online",
    python_why: str | None = None,
) -> Outcome:
    """
    One question in shadow: inside meter.shadow_question, the brief, the
    research with a fresh toolbox, and the forecast through the live
    functions, by a deadline of min(start + 20 minutes, close - 2 minutes)
    on the loop's clock. Never raises: every end is an Outcome.
    """
    # The question's own text goes into every request: half of a UTF-16 pair in it could have each one refused.
    card = shadow_seal.without_surrogates(card)
    outcome = Outcome(card=card, question_ids=[], search_route=search_route, python_why=python_why)
    started = clock()
    started_utc = now_utc()
    outcome.started_at_utc = utc_text(started_utc)
    tag_question_id: int | None = None
    by_close: bool | None = None
    toolbox: Any = None
    try:
        outcome.question_ids = card_ids(card)
        question = question_from_card(card)
        tag = live_main._question_tag(question)
        tag_question_id = tag.question_id
        close = question.close_time
        if close is None:
            raise ValueError("A card has no close time")
        if close.tzinfo is None:
            close = close.replace(tzinfo=timezone.utc)
        to_close = (close - started_utc).total_seconds() - CLOSE_GAP.total_seconds()
        by_close = to_close < limits.wall_s
        deadline = started + min(limits.wall_s, to_close)
        try:
            holding = meter.shadow_question(tag)
            holding.__enter__()
        except QuestionCapReached as error:
            outcome.reason = "no_budget"
            logger.info("Question %s not started: %s", tag_question_id, error)
            return outcome
        try:
            outcome.status = "running"
            run = QuestionRun(question=question)
            outcome.run = run
            toolbox = toolbox_factory()
            outcome.python_on = "run_python" in schema_names(toolbox.schemas())
            try:
                async with asyncio.timeout_at(deadline):
                    await run_question(
                        question,
                        forecaster=forecaster,
                        toolbox=toolbox,
                        limits=limits,
                        clock=clock,
                        deadline=deadline,
                        now_utc=started_utc,
                        complete=complete,
                        run=run,
                    )
                outcome.status = "completed"
            except TimeoutError:
                outcome.status = "late" if by_close else "overrun"
                outcome.reason = "close" if by_close else "time"
        finally:
            holding.__exit__(None, None, None)
    except asyncio.CancelledError:
        outcome.status = "failed"
        outcome.reason = "cancelled"
        raise
    except Exception as error:  # every other end is an outcome
        outcome.error_kind = type(error).__name__
        if by_close is not None and _in_chain(error, (ModelTimedOut,)):
            # A final turn with no time left: the live functions wrap it in RuntimeError.
            outcome.status = "late" if by_close else "overrun"
            outcome.reason = "close" if by_close else "time"
        else:
            outcome.status = "failed"
            outcome.reason = failure_reason(error)
        logger.warning("Question %s ended %s (%s): %s", tag_question_id, outcome.status, outcome.reason,
                       type(error).__name__)
    finally:
        finished_utc = now_utc()
        outcome.finished_at_utc = utc_text(finished_utc)
        outcome.seconds = round(max(0.0, clock() - started), 1)
        outcome.search_off = getattr(toolbox, "search_off", None)
        if outcome.status == "running":
            outcome.status = "failed"
            outcome.reason = outcome.reason or "error"
        try:
            outcome.cost_usd, outcome.cost_by_purpose = costs_from_log(meter.log_path, tag_question_id)
        except Exception:  # the cost is a report; it must not end the run
            logger.warning("The cost of question %s could not be read back", tag_question_id)
    return outcome


class ShadowRunner:
    """
    Runs the cards, at most `at_once` at a time, soonest close first. At each
    free slot it skips a card closing within START_MARGIN (closing_soon) and
    refuses a start after a 402 (out_of_credit), after a 401
    (key_refused), past stop_starting_at (run_time, or rate_limited while a
    429 pause is on), or when credit_ok gives a reason. While a 429 pause is
    on it starts nothing and waits. Each outcome is written as it ends.
    """

    def __init__(
        self,
        *,
        forecaster: ShadowForecaster,
        toolbox_factory: Callable[[], Any],
        meter: ShadowSpendMeter,
        limits: LoopLimits,
        at_once: int,
        clock: Callable[[], float],
        sleep: Callable[[float], Awaitable[Any]],
        credit_ok: Callable[[], Any],
        now_utc: Callable[[], datetime],
        write_outcome: Callable[[Outcome], Any],
        complete: Callable[..., Awaitable[Any]] = metered_completion,
        search_route: str = "online",
        python_why: str | None = None,
    ) -> None:
        if isinstance(at_once, bool) or not isinstance(at_once, int) or not 1 <= at_once <= MAX_PARALLEL:
            raise ValueError(f"at_once must be a whole number from 1 to {MAX_PARALLEL}")
        self.forecaster = forecaster
        self.toolbox_factory = toolbox_factory
        self.meter = meter
        self.limits = limits
        self.at_once = at_once
        self.clock = clock
        self.sleep = sleep
        self.credit_ok = credit_ok
        self.now_utc = now_utc
        self.write_outcome = write_outcome
        self.complete = complete
        self.search_route = search_route
        self.python_why = python_why
        self.paused_until: float | None = None
        self.stop_all: str | None = None
        self.started_order: list[list[int]] = []

    def _paused(self) -> bool:
        return self.paused_until is not None and self.clock() < self.paused_until

    def _not_started(self, card: dict[str, Any], reason: str) -> Outcome:
        now = utc_text(self.now_utc())
        try:
            ids = card_ids(card)
        except (KeyError, TypeError):
            ids = []
        outcome = Outcome(
            card=card, question_ids=ids, status="not_started", reason=reason, started_at_utc=None,
            finished_at_utc=now, search_route=self.search_route, python_why=self.python_why,
        )
        self._write(outcome)
        return outcome

    def _write(self, outcome: Outcome) -> None:
        try:
            self.write_outcome(outcome)
        except Exception as error:  # a record that cannot be written must not stop the other questions
            logger.error("An outcome could not be written: %s", type(error).__name__)

    async def _refusal(self, card: dict[str, Any], stop_starting_at: float) -> str | None:
        if self.stop_all is not None:
            return self.stop_all
        if self.clock() >= stop_starting_at:
            return "rate_limited" if self._paused() else "run_time"
        try:
            close = card_close(card)
        except (KeyError, TypeError, ValueError):
            return "closing_soon"
        if close - self.now_utc() < START_MARGIN:
            return "closing_soon"
        reason = self.credit_ok()
        if inspect.isawaitable(reason):
            reason = await reason
        return reason

    def _learn(self, outcome: Outcome) -> None:
        """A 429 pauses the starts; a 402 or a 401 stops them for the run. A 403 fails its own call only."""
        if outcome.reason == "rate_limited":
            self.paused_until = self.clock() + RATE_PAUSE_S
        elif outcome.reason in ("out_of_credit", "key_refused"):
            self.stop_all = outcome.reason

    async def run(self, cards: Sequence[dict[str, Any]], *, stop_starting_at: float) -> list[Outcome]:
        queue = sorted(cards, key=card_close)
        running: dict[asyncio.Future[Outcome], dict[str, Any]] = {}
        outcomes: list[Outcome] = []
        while queue or running:
            while queue and len(running) < self.at_once and not (self._paused() and self.stop_all is None
                                                                 and self.clock() < stop_starting_at):
                card = queue.pop(0)
                reason = await self._refusal(card, stop_starting_at)
                if reason is not None:
                    outcomes.append(self._not_started(card, reason))
                    continue
                self.started_order.append(card_ids(card))
                task = asyncio.ensure_future(
                    shadow_one(
                        card,
                        forecaster=self.forecaster,
                        toolbox_factory=self.toolbox_factory,
                        meter=self.meter,
                        limits=self.limits,
                        clock=self.clock,
                        now_utc=self.now_utc,
                        complete=self.complete,
                        search_route=self.search_route,
                        python_why=self.python_why,
                    )
                )
                running[task] = card
            if not running:
                if queue and self._paused():
                    # Nothing runs: wait out the pause (or the start limit, if sooner).
                    assert self.paused_until is not None
                    await self.sleep(max(0.0, min(self.paused_until, stop_starting_at) - self.clock()))
                    continue
                break
            timeout = None
            if queue and self._paused():
                assert self.paused_until is not None
                timeout = max(0.0, min(self.paused_until, stop_starting_at) - self.clock())
            done, _ = await asyncio.wait(list(running), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                running.pop(task)
                outcome = task.result()
                self._learn(outcome)
                self._write(outcome)
                outcomes.append(outcome)
        return outcomes


# ------------------------------------------------------------------ records


_WORD = re.compile(r"[0-9a-z]+")
_SENTENCE_END = re.compile(r"((?<=[.!?])\s+|\n+)")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _card_parts(card: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    parts = [card]
    for name in PART_FIELDS:
        part = card.get(name)
        if isinstance(part, Mapping):
            parts.append(part)
    return parts


def card_text_fields(card: Mapping[str, Any]) -> list[str]:
    fields = ("question_text", "background_info", "resolution_criteria", "fine_print", "unit_of_measure")
    return [part[name] for part in _card_parts(card) for name in fields if isinstance(part.get(name), str)]


def card_options(card: Mapping[str, Any]) -> list[str]:
    for part in _card_parts(card):
        options = part.get("options")
        if isinstance(options, list) and options:
            return [str(option) for option in options]
    return []


def without_copied_text(text: str, card: Mapping[str, Any]) -> tuple[str, int]:
    """
    The text without the card's own words: a sentence that shares
    COPIED_WORDS (8, e) or more consecutive words with a card text field
    (case-folded, punctuation removed), or that holds a title, is dropped;
    each option label becomes "[option i]"; then key-like strings and
    secrets are removed. Returns the text and how many changes were made.
    """
    if not text:
        return text, 0
    grams: set[tuple[str, ...]] = set()
    for field_text in card_text_fields(card):
        words = _words(field_text)
        for start in range(len(words) - COPIED_WORDS + 1):
            grams.add(tuple(words[start : start + COPIED_WORDS]))
    titles = [
        " ".join(_words(part["question_text"]))
        for part in _card_parts(card)
        if isinstance(part.get("question_text"), str) and _words(part["question_text"])
    ]
    pieces = _SENTENCE_END.split(text)
    kept: list[str] = []
    changes = 0
    for index in range(0, len(pieces), 2):
        sentence = pieces[index]
        separator = pieces[index + 1] if index + 1 < len(pieces) else ""
        words = _words(sentence)
        joined = f" {' '.join(words)} "
        copied = any(
            tuple(words[start : start + COPIED_WORDS]) in grams for start in range(len(words) - COPIED_WORDS + 1)
        ) or any(f" {title} " in joined for title in titles)
        if copied:
            changes += 1
            continue
        kept.append(sentence + separator)
    result = "".join(kept)
    for position, label in sorted(enumerate(card_options(card)), key=lambda item: -len(item[1])):
        if not label.strip():
            continue
        result, count = re.subn(rf"(?<!\w){re.escape(label)}(?!\w)", f"[option {position}]", result)
        changes += count
    result, removed = comments.without_key_like_strings(result, comments.known_secrets())
    return result, changes + removed


def _scrubbed(text: str, card: Mapping[str, Any], limit: int) -> str:
    # Mended first, so the card's own words are found even where a character came as two halves.
    cleaned, _ = without_copied_text(shadow_seal.without_surrogates(text or ""), card)
    return cleaned[:limit]


def _part_of(card: Mapping[str, Any], question_id: int) -> Mapping[str, Any]:
    for part in _card_parts(card):
        if part.get("id_of_question") == question_id and part.get("class") != ConditionalQuestion.__name__:
            return part
    return card


def _record_size(record: Mapping[str, Any]) -> int:
    return len(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _fit(record: dict[str, Any]) -> dict[str, Any]:
    """At most RECORD_BYTES (e): the notes are cut first, then the reasoning, the tool log and the loop calls."""
    for name in ("research_notes", "reasoning"):
        while _record_size(record) > RECORD_BYTES and record.get(name):
            text = record[name]
            record[name] = text[: len(text) // 2] if len(text) > 200 else ""
    for name in ("tool_log", "loop_calls"):
        while _record_size(record) > RECORD_BYTES and record.get(name):
            record[name] = record[name][: len(record[name]) // 2]
    return record


def build_records(
    outcome: Outcome,
    card: Mapping[str, Any],
    *,
    run_url: str | None,
    code_commit: str | None,
    effort: str = DEFAULT_EFFORT,
) -> list[dict[str, Any]]:
    """
    One record per question id the forecast would be posted to (ledger
    version "shadow-1"), for a question that completed. Text is scrubbed of
    the card's own words; multiple choice options are indices. For a
    conditional, the notes, the tool log and the loop calls (each call's
    input bound and reported counts, agent_loop.call_record) are in the
    parent's record only.
    """
    run = outcome.run
    if outcome.status != "completed" or run is None or run.answer is None:
        return []
    state = run.state
    answer = run.answer
    parent_id = card[PART_FIELDS[0]]["id_of_question"] if card.get("class") == ConditionalQuestion.__name__ else None
    tool_log = []
    for entry in (state.tool_log if state is not None else [])[:TOOL_LOG_ENTRIES]:
        tool_log.append(
            {
                **{key: entry.get(key) for key in ("name", "ok", "kind", "characters", "seconds", "cost_usd")},
                "arguments": _scrubbed(str(entry.get("arguments") or ""), card, ARGUMENT_CHARS),
            }
        )
    loop_calls = [dict(entry) for entry in (state.calls if state is not None else [])[:LOOP_CALL_ENTRIES]]
    notes = _scrubbed("\n\n".join(state.notes) if state is not None else "", card, NOTES_CHARS)
    reasoning = _scrubbed(answer.reasoning, card, REASONING_CHARS)
    records: list[dict[str, Any]] = []
    for question_id in outcome.question_ids:
        part = _part_of(card, question_id)
        payload = answer.payloads.get(question_id)
        options = part.get("options")
        first = parent_id is None or question_id == parent_id
        record = {
            "ledger_version": shadow_seal.SHADOW_LEDGER_VERSION,
            "recorded_at_utc": outcome.finished_at_utc,
            "question_id": question_id,
            "post_id": part.get("id_of_post"),
            "url": public_url(part.get("page_url"), part.get("id_of_post")),
            "type": part.get("question_type"),
            "run_mode": SHADOW_RUN_MODE,
            "final_forecast": payload,
            "option_count": len(options) if isinstance(options, list) else None,
            "loop_status": outcome.status,
            "stop_reason": outcome.stop_reason,
            "started_at_utc": outcome.started_at_utc,
            "finished_at_utc": outcome.finished_at_utc,
            "seconds": outcome.seconds,
            "close_time_utc": utc_text(card_close(card)),
            "turns": state.turns if state is not None else 0,
            "tool_calls": state.tool_calls if state is not None else 0,
            "tool_counts": dict(state.tool_counts) if state is not None else {},
            "tool_log": tool_log if first else None,
            "loop_calls": loop_calls if first else None,
            "rolled_back": state.rolled_back if state is not None else 0,
            "cost_usd": money_text(outcome.cost_usd),
            "cost_by_purpose_usd": {key: money_text(value) for key, value in sorted(outcome.cost_by_purpose.items())},
            "model": agent_loop.LOOP_MODEL,
            "effort": effort,
            "search_route": outcome.search_route,
            "python_on": outcome.python_on,
            "python_why": outcome.python_why,
            "prompt_fingerprint": run.fingerprint,
            "code_commit": code_commit,
            "run_url": run_url,
            "reasoning": reasoning,
            "research_notes": notes if first else None,
        }
        # Before _fit, which measures the record in UTF-8; the seal does it again for whatever it is given.
        records.append(_fit(shadow_seal.without_surrogates(record)))
    return records


def status_lines(
    outcome: Outcome, *, run_id: str, seals: Mapping[int, str], recorded_at: str
) -> list[dict[str, Any]]:
    """
    One public, content-free line per question id. A conditional's turns,
    calls and cost are on its first id's line only, so a sum counts them once.
    """
    state = outcome.run.state if outcome.run is not None else None
    lines = []
    for index, question_id in enumerate(outcome.question_ids):
        part = _part_of(outcome.card, question_id)
        first = index == 0
        lines.append(
            {
                "question_id": question_id,
                "url": public_url(part.get("page_url"), part.get("id_of_post")),
                "run_id": run_id,
                "status": outcome.status,
                "stop_reason": outcome.stop_reason,
                "started_at_utc": outcome.started_at_utc,
                "finished_at_utc": outcome.finished_at_utc,
                "seconds": outcome.seconds if first else 0.0,
                "turns": (state.turns if state is not None else 0) if first else 0,
                "tool_calls": (state.tool_calls if state is not None else 0) if first else 0,
                "cost_usd": money_text(outcome.cost_usd if first else ZERO),
                "python_on": outcome.python_on,
                "search_route": outcome.search_route,
                "search_off": outcome.search_off,
                "seal_sha256": seals.get(question_id),
                "recorded_at_utc": recorded_at,
            }
        )
    return lines


class OutcomeWriter:
    """
    Seals each outcome's records to Alex's public key and writes them, with
    the status lines, to out/. A status line of any kind is final, so
    "completed" has to mean a sealed forecast for every question id: a
    completed outcome without one is changed to failed (not_sealed) before
    its status lines are written, and the run's own counts see it so.
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        public_key: Any,
        run_id: str,
        run_url: str | None,
        code_commit: str | None,
        now_utc: Callable[[], datetime],
        effort: str = DEFAULT_EFFORT,
    ) -> None:
        self.out_dir = out_dir
        self.public_key = public_key
        self.run_id = run_id
        self.run_url = run_url
        self.code_commit = code_commit
        self.now_utc = now_utc
        self.effort = effort

    def __call__(self, outcome: Outcome) -> None:
        seals: dict[int, str] = {}
        try:
            records = build_records(
                outcome, outcome.card, run_url=self.run_url, code_commit=self.code_commit, effort=self.effort
            )
            # Every record is sealed before a line is written: a record that cannot be sealed leaves no line of
            # its question. A write that fails part way can still leave some ids written. Their status lines
            # keep the seal, and the whole question is failed (not_sealed) all the same.
            sealed = [
                shadow_seal.seal_shadow_record(record, self.public_key, now=self.now_utc()) for record in records
            ]
            for record, item in zip(records, sealed):
                # The box first, so a sealed line never exists without its box.
                append_json_line(self.out_dir / BOXES_FILE, item.box_line)
                append_json_line(self.out_dir / SEALED_FILE, item.line)
                seals[record["question_id"]] = item.line["seal_sha256"]
        except Exception as error:  # the status line is still written
            logger.error("A record could not be sealed: %s", type(error).__name__)
        if outcome.status == "completed" and set(seals) != set(outcome.question_ids):
            logger.error("A completed question has no sealed forecast: it is recorded as failed (not_sealed)")
            outcome.status = "failed"
            outcome.reason = "not_sealed"
        for line in status_lines(outcome, run_id=self.run_id, seals=seals, recorded_at=utc_text(self.now_utc())):
            append_json_line(self.out_dir / STATUS_FILE, line)


class QuietAlertBook(AlertBook):
    """
    The shadow's alerts: out/alerts.jsonl keeps their kind, level and ids
    only. The detail, which can hold model text, goes only to the run's
    private log file.
    """

    def add(self, kind: str, *, question_id: int | None = None, post_id: int | None = None,
            url: str | None = None, detail: Any = None) -> Any:
        if detail is not None:
            logger.info("Shadow alert %s on question %s: %s", kind, question_id, safe_detail(detail))
        return super().add(kind, question_id=question_id, post_id=post_id, url=url, detail=None)


# ------------------------------------------------------------------ the loop job


def credit_reason(
    credit_now: credit.Credit, *, held: Decimal, floor: Decimal, question_cap: Decimal = SHADOW_QUESTION_CAP_USD
) -> str | None:
    """
    "credit_floor" when the key's credit is unknown, or when what is left,
    less what the running questions may still add to the bill (held: their
    calls in flight included) and one more question's cap, is under the
    floor; None when a question may start.
    """
    if credit_now.remaining_usd is None:
        logger.info("Credit unknown (%s): no question starts", credit_now.unknown_because)
        return "credit_floor"
    if credit_now.remaining_usd - held - question_cap < floor:
        logger.info("Credit under the floor of US$%s: no question starts", money_text(floor))
        return "credit_floor"
    return None


def _news_search(settings: ShadowSettings, environ: Mapping[str, str], meter: ShadowSpendMeter,
                 now_utc: Callable[[], datetime]) -> web_tools.NewsSearch | None:
    """search_news, only when its switch and price are set and AskNews's keys are given."""
    if settings.news_price_usd is None:
        return None
    client_id, secret = environ.get("ASKNEWS_CLIENT_ID"), environ.get("ASKNEWS_SECRET")
    if not client_id or not secret:
        logger.info("search_news stays off: the AskNews keys are not set")
        return None
    from asknews_sdk import AsyncAskNewsSDK

    sdk = AsyncAskNewsSDK(client_id=client_id, client_secret=secret, scopes=["news"])
    return web_tools.NewsSearch(
        sdk=sdk, meter=meter, price_usd=settings.news_price_usd, clock=now_utc,
        timer=asyncio.get_running_loop().time,
    )


def run_in_shadow(
    environ: Mapping[str, str],
    settings: ShadowSettings,
    *,
    cards: Sequence[dict[str, Any]],
    budget: Decimal,
    out_dir: Path,
    run_id: str,
    at_once: int,
    now_utc: Callable[[], datetime],
    complete: Callable[..., Awaitable[Any]] = metered_completion,
    toolbox_factory: Callable[[ShadowSpendMeter], Callable[[], Any]] | None = None,
    credit_fetch: Callable[[str], dict[str, Any]] | None = None,
    python_status: python_tool.SandboxStatus | None = None,
    runner_loop: Callable[[Awaitable[Any]], Any] | None = None,
) -> tuple[list[Outcome], ShadowSpendMeter]:
    """
    Runs the cards in shadow (ShadowRunner), at most at_once at a time, under
    the run budget, the question cap and the credit floor, each outcome sealed
    and written to out_dir as it ends. The loop job and the smoke test
    (scripts/shadow_smoke.py) both run their cards here.
    """
    if settings.seal_public_key is None:
        raise ShadowSettingError(f"{shadow_seal.PUBLIC_KEY_ENV} is unset")
    out_dir.mkdir(parents=True, exist_ok=True)
    meter = ShadowSpendMeter(run_budget=budget, log_path=out_dir / SPEND_FILE, at_once=at_once, clock=now_utc)
    alerts = QuietAlertBook(
        path=out_dir / ALERTS_FILE, run_mode=SHADOW_RUN_MODE, dry_run=False, github_actions=False,
        enabled=True, out=lambda line: None, clock=now_utc,
    )
    forecaster = ShadowForecaster(meter=meter, alerts=alerts, clock=now_utc, parallel=at_once)
    limits = LoopLimits(effort=settings.effort)
    writer = OutcomeWriter(
        out_dir,
        public_key=shadow_seal.public_key_from_text(settings.seal_public_key),
        run_id=run_id,
        run_url=run_url_from_env(environ),
        code_commit=environ.get("GITHUB_SHA"),
        now_utc=now_utc,
        effort=settings.effort,
    )
    api_key = environ.get("OPENROUTER_API_KEY")
    fetch = credit_fetch if credit_fetch is not None else credit.fetch_key_info
    status = python_status if python_status is not None else python_tool.sandbox_status(switch=settings.python_switch)

    async def go() -> list[Outcome]:
        loop = asyncio.get_running_loop()
        client = None
        if toolbox_factory is not None:
            factory = toolbox_factory(meter)
        else:
            news = _news_search(settings, environ, meter, now_utc)
            client = web_tools.make_fetch_client()
            fetcher = web_tools.Fetcher(resolve=web_tools.system_resolve, client=client, clock=loop.time)
            gate = python_tool.make_gate()
            hidden = comments.known_secrets(environ)

            def factory() -> Any:
                # A search of its own for each question: one question's refusal never turns off another's.
                search = web_tools.WebSearch(meter=meter, route=settings.search_route)
                return web_tools.WebToolBox(
                    search=search, news=news, fetcher=fetcher, python_status=status, python_gate=gate,
                    secrets=hidden, boundary=web_tools.new_boundary(),
                )

        async def credit_ok() -> str | None:
            if credit_fetch is None:
                credit_now = await asyncio.to_thread(credit.read_credit, api_key, fetch)
            else:
                credit_now = credit.read_credit(api_key, fetch)
            return credit_reason(credit_now, held=meter.unbilled_worst_case(),
                                 floor=settings.floor_on(utc_day(now_utc())))

        runner = ShadowRunner(
            forecaster=forecaster,
            toolbox_factory=factory,
            meter=meter,
            limits=limits,
            at_once=at_once,
            clock=loop.time,
            sleep=asyncio.sleep,
            credit_ok=credit_ok,
            now_utc=now_utc,
            write_outcome=writer,
            complete=complete,
            search_route=settings.search_route,
            python_why=status.why,
        )
        try:
            return await runner.run(cards, stop_starting_at=loop.time() + STOP_STARTING_S)
        finally:
            if client is not None:
                await client.aclose()

    return (runner_loop or asyncio.run)(go()), meter


def loop_command(
    environ: Mapping[str, str],
    *,
    plan_path: Path,
    cards_path: Path,
    out_dir: Path,
    now_utc: Callable[[], datetime] | None = None,
    complete: Callable[..., Awaitable[Any]] = metered_completion,
    toolbox_factory: Callable[[ShadowSpendMeter], Callable[[], Any]] | None = None,
    credit_fetch: Callable[[str], dict[str, Any]] | None = None,
    python_status: python_tool.SandboxStatus | None = None,
    runner_loop: Callable[[Awaitable[Any]], Any] | None = None,
) -> int:
    """
    The loop job: open the cards, then run them in shadow (ShadowRunner),
    writing each outcome to out/ as it ends. The fakes the tests give stand
    in for the model, the tools and OpenRouter's key check.
    """
    now_utc = now_utc if now_utc is not None else (lambda: datetime.now(timezone.utc))
    settings = settings_from_env(environ)
    missing = settings.missing_for_loop()
    if missing:
        _show("Shadow loop: nothing started: " + "; ".join(missing) + ".")
        return 1
    if run_attempt_from_env(environ) > 1:
        # The job fails, so a record job re-run with it is told the loop failed (needs.loop.result is
        # the latest attempt's) and books the rest of the run budget as lost, as after a lost loop.
        _show(f"Shadow loop: nothing started: {_re_run_text(environ)}.")
        return 1
    run_id = run_id_from_env(environ)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if str(plan.get("run_id")) != run_id:
        _show("Shadow loop: the plan is for another run.")
        return 1
    assert settings.handoff_key is not None and settings.seal_public_key is not None
    handoff = open_handoff(cards_path.read_bytes(), settings.handoff_key, run_id)
    cards = [card for card in handoff.get("cards", []) if isinstance(card, dict)]
    budget = to_decimal(plan.get("run_budget_usd"))
    outcomes, meter = run_in_shadow(
        environ,
        settings,
        cards=cards,
        budget=budget,
        out_dir=out_dir,
        run_id=run_id,
        at_once=settings.parallel,
        now_utc=now_utc,
        complete=complete,
        toolbox_factory=toolbox_factory,
        credit_fetch=credit_fetch,
        python_status=python_status,
        runner_loop=runner_loop,
    )
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    _show(
        "Shadow loop: "
        + (", ".join(f"{count} {status}" for status, count in sorted(counts.items())) or "nothing to run")
        + f"; booked US${money_text(meter.spent_this_run)} of the run budget of US${money_text(budget)}."
    )
    return 0


# ------------------------------------------------------------------ the record job


def _keys_at_any_depth(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found |= _keys_at_any_depth(item)
    elif isinstance(value, list):
        for item in value:
            found |= _keys_at_any_depth(item)
    return found


def _read_out_file(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The lines of an out/ file, and how many could not be read as JSON objects."""
    if not path.exists():
        return [], 0
    lines: list[dict[str, Any]] = []
    bad = 0
    for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not text.strip():
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(value, dict):
            lines.append(value)
        else:
            bad += 1
    return lines, bad


def plan_due_ids(plan: Mapping[str, Any]) -> set[int]:
    return {qid for entry in plan.get("due", []) for qid in entry.get("question_ids", []) if _is_id(qid)}


def record_gate(out_dir: Path, plan: Mapping[str, Any]) -> list[str]:
    """
    Why the loop's out/ files may not go into the public log; [] means they
    may. Each line must hold its file's allowed fields only, every sealed id
    must be in the plan, every seal must have its box, no box may pass
    BOX_BYTES (e), and no forecast key may appear outside a box.
    """
    reasons: list[str] = []
    due = plan_due_ids(plan)
    files = {name: _read_out_file(out_dir / name) for name in OUT_FILES}
    for name, (_, bad) in files.items():
        if bad:
            reasons.append(f"{name}: {bad} line(s) are not JSON objects")
    allowed = {
        SEALED_FILE: set(SEALED_LINE_FIELDS),
        BOXES_FILE: set(BOX_LINE_FIELDS),
        STATUS_FILE: set(STATUS_FIELDS),
        SPEND_FILE: set(SPEND_FIELDS),
        ALERTS_FILE: set(ALERT_FIELDS),
    }
    for name, (lines, _) in files.items():
        for number, line in enumerate(lines, start=1):
            extra = set(line) - allowed[name]
            if extra:
                reasons.append(f"{name} line {number}: fields not allowed: {sorted(extra)}")
            if name != BOXES_FILE and _keys_at_any_depth(line) & FORECAST_KEYS:
                reasons.append(f"{name} line {number}: a forecast key outside a box")
    boxes: dict[str, int] = {}
    for number, line in enumerate(files[BOXES_FILE][0], start=1):
        seal, box = line.get("seal_sha256"), line.get("box")
        if set(line) != set(BOX_LINE_FIELDS) or not isinstance(seal, str) or not isinstance(box, str):
            reasons.append(f"{BOXES_FILE} line {number}: not a box line")
            continue
        if len(box) > BOX_BYTES:
            reasons.append(f"{BOXES_FILE} line {number}: the box is over {BOX_BYTES} bytes")
        try:
            base64.b64decode(box, validate=True)
        except (binascii.Error, ValueError):
            reasons.append(f"{BOXES_FILE} line {number}: the box is not base64")
        boxes[seal] = number
    for number, line in enumerate(files[SEALED_FILE][0], start=1):
        if set(line) != set(SEALED_LINE_FIELDS) or line.get("sealed") is not True:
            reasons.append(f"{SEALED_FILE} line {number}: not a sealed line")
        if line.get("ledger_version") != shadow_seal.SHADOW_LEDGER_VERSION:
            reasons.append(f"{SEALED_FILE} line {number}: not a shadow line")
        if line.get("question_id") not in due:
            reasons.append(f"{SEALED_FILE} line {number}: question {line.get('question_id')} is not in the plan")
        if line.get("seal_sha256") not in boxes:
            reasons.append(f"{SEALED_FILE} line {number}: its box is missing")
        url = line.get("url")
        if url is not None and post_id_from_url(url) is None:
            reasons.append(f"{SEALED_FILE} line {number}: the address is not a question address")
    for number, line in enumerate(files[STATUS_FILE][0], start=1):
        if line.get("question_id") not in due:
            reasons.append(f"{STATUS_FILE} line {number}: question {line.get('question_id')} is not in the plan")
        if line.get("status") not in STATUSES:
            reasons.append(f"{STATUS_FILE} line {number}: not a status")
    for number, line in enumerate(files[SPEND_FILE][0], start=1):
        if line.get("run_mode") != SHADOW_RUN_MODE:
            reasons.append(f"{SPEND_FILE} line {number}: not a shadow spend line")
    for number, line in enumerate(files[ALERTS_FILE][0], start=1):
        if line.get("detail") is not None:
            reasons.append(f"{ALERTS_FILE} line {number}: an alert with a detail")
    return reasons


def _append_lines(path: Path, lines: Iterable[Mapping[str, Any]]) -> None:
    for line in lines:
        append_json_line(path, line)


def _spend_line(run_id: str, amount: Decimal, *, budget: Decimal, booked: Decimal, now: datetime,
                environ: Mapping[str, str]) -> dict[str, Any]:
    return {
        "spend_version": SPEND_VERSION,
        "recorded_at_utc": utc_text(now),
        "utc_day": utc_day(now),
        "run_mode": SHADOW_RUN_MODE,
        "dry_run": False,
        "event": "run_lost",
        "run_id": run_id,
        "cap_basis_usd": money_text(amount),
        "run_budget_usd": money_text(budget),
        "booked_usd": money_text(booked),
        "code_commit": environ.get("GITHUB_SHA"),
        "run_url": run_url_from_env(environ),
    }


def record_command(
    environ: Mapping[str, str],
    *,
    plan_path: Path,
    out_dir: Path,
    log_dir: Path,
    loop_result: str,
    now: datetime | None = None,
    recovering: bool = False,
) -> int:
    """
    The record job. When the gate fails, or due cards met a loop result other
    than "success", or the loop's files are missing, the rest of the run
    budget is booked as run_lost. A failed gate appends only that spend line
    and the runs line, and exits 1. Otherwise every line goes into shadow/,
    with a not_due status line for each skipped id.
    """
    now = now if now is not None else datetime.now(timezone.utc)
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _show("Shadow record: the plan is missing or unreadable, so nothing is recorded.")
        return 1
    run_id = str(plan.get("run_id"))
    if _run_id_of(run_id) in recorded_run_ids(log_dir / RUNS_FILE):
        _show(f"Shadow record: run {run_id} is already recorded.")
        return 0
    budget = to_decimal(plan.get("run_budget_usd") or "0")
    due = plan_due_ids(plan)
    skipped = [entry for entry in plan.get("skipped", []) if isinstance(entry, dict)]
    present = out_dir.is_dir()
    reasons = record_gate(out_dir, plan) if present else []
    rejected = bool(reasons)
    missing = bool(due) and not present
    lost = rejected or missing or (bool(due) and loop_result != "success")
    log_dir.mkdir(parents=True, exist_ok=True)
    booked = ZERO
    day_stop = None
    if present and not rejected:
        files = {name: _read_out_file(out_dir / name)[0] for name in OUT_FILES}
        booked = shadow_spent(files[SPEND_FILE], day=None)
        # Boxes before sealed lines, as the live ledger does.
        for name in (BOXES_FILE, SEALED_FILE, STATUS_FILE, SPEND_FILE, ALERTS_FILE):
            _append_lines(log_dir / name, files[name])
        if any(line.get("stop_reason") == "out_of_credit" for line in files[STATUS_FILE]):
            day_stop = utc_day(now)
    if not rejected:
        _append_lines(
            log_dir / STATUS_FILE,
            [
                {
                    **{name: None for name in STATUS_FIELDS},
                    "question_id": entry.get("question_id"),
                    "url": public_url(None, entry.get("post_id")),
                    "run_id": run_id,
                    "status": "not_due",
                    "stop_reason": entry.get("reason"),
                    "seconds": 0.0,
                    "turns": 0,
                    "tool_calls": 0,
                    "cost_usd": money_text(ZERO),
                    "python_on": False,
                    "recorded_at_utc": utc_text(now),
                }
                for entry in skipped
                if _is_id(entry.get("question_id"))
            ],
        )
    run_lost = max(ZERO, budget - booked) if lost else ZERO
    if run_lost > ZERO:
        append_json_line(
            log_dir / SPEND_FILE, _spend_line(run_id, run_lost, budget=budget, booked=booked, now=now, environ=environ)
        )
    if rejected:
        outcome = "rejected"
    elif recovering:
        # A recovered run keeps its name; run_lost_usd shows what was booked as lost.
        outcome = "recovered"
    else:
        outcome = "lost" if lost else "recorded"
    append_json_line(
        log_dir / RUNS_FILE,
        {
            "runs_version": RUNS_VERSION,
            "run_id": _run_id_of(run_id),
            "due_ids": sorted(due),
            "skipped_ids": sorted(entry["question_id"] for entry in skipped if _is_id(entry.get("question_id"))),
            "run_budget_usd": money_text(budget),
            "booked_usd": money_text(booked),
            "run_lost_usd": money_text(run_lost),
            "loop_result": loop_result,
            "outcome": outcome,
            "day_stop": day_stop,
            "recorded_at_utc": utc_text(now),
            "code_commit": environ.get("GITHUB_SHA"),
        },
    )
    if rejected:
        logger.error("Shadow record gate: %s", "; ".join(reasons))
        _show(f"Shadow record: run {run_id} rejected by the gate ({len(reasons)} reason(s)); "
              f"US${money_text(run_lost)} booked as lost.")
        return 1
    _show(f"Shadow record: run {run_id} {outcome}; {len(due)} due id(s), {len(skipped)} skipped, "
          f"US${money_text(booked)} booked, US${money_text(run_lost)} lost.")
    return 0


def recover_command(
    run_id: int,
    *,
    log_dir: Path,
    artifact_dir: Path | None,
    lost_usd: Decimal | None = None,
    environ: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> int:
    """
    Records a run that spent and was not recorded, so the cards job stops
    halting. With its artifacts (plan.json and out/), they pass the gate as
    the record job would, and the rest of the run budget is booked as lost.
    Without them, `lost_usd` is booked: what the run may have spent.
    """
    environ = environ if environ is not None else os.environ
    now = now if now is not None else datetime.now(timezone.utc)
    if run_id in recorded_run_ids(log_dir / RUNS_FILE):
        _show(f"Shadow recover: run {run_id} is already recorded.")
        return 0
    if artifact_dir is not None and (artifact_dir / PLAN_FILE).exists():
        plan = json.loads((artifact_dir / PLAN_FILE).read_text(encoding="utf-8"))
        if _run_id_of(plan.get("run_id")) != run_id:
            _show("Shadow recover: the plan is for another run.")
            return 1
        return record_command(
            environ, plan_path=artifact_dir / PLAN_FILE, out_dir=artifact_dir / "out", log_dir=log_dir,
            loop_result="recovered", now=now, recovering=True,
        )
    if lost_usd is None or not lost_usd.is_finite() or lost_usd < ZERO:
        _show("Shadow recover: give the run's artifacts, or --lost-usd with what the run may have spent.")
        return 2
    log_dir.mkdir(parents=True, exist_ok=True)
    if lost_usd > ZERO:
        append_json_line(
            log_dir / SPEND_FILE,
            _spend_line(str(run_id), lost_usd, budget=lost_usd, booked=ZERO, now=now, environ=environ),
        )
    append_json_line(
        log_dir / RUNS_FILE,
        {
            "runs_version": RUNS_VERSION, "run_id": run_id, "due_ids": [], "skipped_ids": [],
            "run_budget_usd": money_text(lost_usd), "booked_usd": money_text(ZERO),
            "run_lost_usd": money_text(lost_usd), "loop_result": "unknown", "outcome": "recovered",
            "day_stop": None, "recorded_at_utc": utc_text(now), "code_commit": environ.get("GITHUB_SHA"),
        },
    )
    _show(f"Shadow recover: run {run_id} recorded, US${money_text(lost_usd)} booked as lost.")
    return 0


# ------------------------------------------------------------------ the command line


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description="The research loop in shadow: it posts nothing.")
    commands = parser.add_subparsers(dest="command", required=True)
    cards = commands.add_parser("cards")
    cards.add_argument("--ledger", type=Path, required=True)
    cards.add_argument("--log", type=Path, required=True)
    cards.add_argument("--out", type=Path, required=True)
    loop = commands.add_parser("loop")
    loop.add_argument("--plan", type=Path, required=True)
    loop.add_argument("--cards", type=Path, required=True)
    loop.add_argument("--out", type=Path, required=True)
    record = commands.add_parser("record")
    record.add_argument("--plan", type=Path, required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--log", type=Path, required=True)
    record.add_argument("--loop-result", required=True)
    recover = commands.add_parser("recover")
    recover.add_argument("--run-id", type=int, required=True)
    recover.add_argument("--log", type=Path, required=True)
    recover.add_argument("--artifacts", type=Path)
    recover.add_argument("--lost-usd")
    args = parser.parse_args(argv)
    if environ.get("GITHUB_ACTIONS") == "true":
        # Workflow logs of a public repository are public: counts, ids and money only.
        run_log.start_quiet(environ)
    try:
        if args.command == "cards":
            return cards_command(
                environ, now=datetime.now(timezone.utc), paths=CardsPaths(args.ledger, args.log, args.out)
            )
        if args.command == "loop":
            return loop_command(environ, plan_path=args.plan, cards_path=args.cards, out_dir=args.out)
        if args.command == "record":
            return record_command(
                environ, plan_path=args.plan, out_dir=args.out, log_dir=args.log, loop_result=args.loop_result
            )
        lost = to_decimal(args.lost_usd) if args.lost_usd is not None else None
        return recover_command(args.run_id, log_dir=args.log, artifact_dir=args.artifacts, lost_usd=lost,
                               environ=environ)
    except (ShadowSettingError, ShadowHandoffError) as error:
        _show(f"Shadow {args.command}: stopped by a setting or key: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
