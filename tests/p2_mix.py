"""
The P2 dry run (P2 design, section 9): 60 SYNTHETIC MiniBench questions run
through the whole forecasting path, with fake models (SyntheticModels and
MixAnswers) and a fake Metaculus (FakeMetaculus), on a virtual clock
(tests/virtual_time.py). Nothing here calls a model, spends, or opens a
network connection, and nothing in the fixtures is from Metaculus or from a
forecast record: tests/fixtures/p2_mix/ is made up.

- questions.json: the mix, ids 95001 to 95060, opening at LAUNCH.
- answers.json: what the fake forecaster answers each question: "live" for
  today's prompts, "p2_first" for P2's first ask and "p2_again" for its one
  re-ask (null where none is scripted).
- golden_off.json: what today's path posted with GLASS_EARTH_P2_NUMERIC unset,
  recorded by tests/record_p2_golden.py and pinned by tests/test_p2_dry_run.py.

The clocks: the meter and the bot run on the virtual clock from LAUNCH; the
date in the research prompt (main._utc_now) and the library's timer for the
comment's "Time Spent" (forecasting_tools.forecast_bots.forecast_bot.time)
are put on it too. Two fields keep the real clock or a random value and are
masked in the golden view (MASKED).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import math
import os
import re
import types
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

# First: support refuses the network, keeps .env unread and installs the
# fakes before anything imports litellm, the library or main.py.
from support import OfflineTestCase  # isort: skip

import requests
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
import forecasting_tools.forecast_bots.forecast_bot as library_forecast_bot

from spend import current_question
from virtual_time import VirtualTimeLoop, run_virtual

MIX = Path(__file__).resolve().parent / "fixtures" / "p2_mix"
QUESTIONS_FILE = MIX / "questions.json"
ANSWERS_FILE = MIX / "answers.json"
GOLDEN_FILE = MIX / "golden_off.json"

# The SYNTHETIC launch: the questions open here, at virtual second 0.
LAUNCH = datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)
TOURNAMENT = "minibench"
# The launch settings of tests/test_minibench_launch.py, copied so that the
# golden does not move with that test: the launch cap (calculated), the
# high-value reserve (RESERVE, :42) and the side allowance (SIDE_ALLOWANCE, :43).
CAP = "19.40"
RESERVE = "1.00"
SIDE_ALLOWANCE = Decimal("0.30")
# SYNTHETIC costs each call reports, in US dollars, for the runs whose cap
# binds: tests/test_bot_batch.py's TYPICAL_COSTS (research, one Opus forecast,
# one Fable forecast, a summary or parsing call), copied as CAP is, and the
# cheaper path's forecaster. Unset, a call reports US$0.001 per 1,000 tokens.
TYPICAL_COSTS = {
    "openrouter/openai/gpt-6.1-terra:online": "0.039",
    "openrouter/anthropic/claude-opus-5.5": "0.076",
    "openrouter/anthropic/claude-fable-5.1": "0.19",
    "openrouter/openai/gpt-6-luna": "0.0004",
    "openrouter/openai/gpt-6.1-terra": "0.02",
}
# The most a run may take, in virtual seconds; a run that waits on nothing
# but this timer is stopped by it instead of hanging.
RUN_LIMIT_SECONDS = 3600

P2_ENV = "GLASS_EARTH_P2_NUMERIC"
P2_FLOOR_ENV = "GLASS_EARTH_P2_EVEN_FLOOR"
P2_ALLOWANCE_ENV = "GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD"
# At shadow, P2's pass runs after the batch (main.GlassEarthBot.p2_shadow_pass),
# in a window far past the mix's run, so that the window never cuts it here
# (tests/test_p2_shadow_pass.py tries the window itself).
PASS_START_BY = LAUNCH + timedelta(hours=12)
PASS_STOP_AT = LAUNCH + timedelta(hours=13)
# P2's shadow records and the event of its spend lines.
SHADOW_LEDGER = "forecasts/p2_shadow.jsonl"
SHADOW_BOXES = "forecasts/p2_shadow_boxes.jsonl"
SHADOW_EVENT = "p2_shadow_call"
# Kept for a run: support.py sets it so that no test reads a real .env.
_KEEP_ENV = frozenset({"GLASS_EARTH_SKIP_DOTENV"})

# Fields of the golden view that keep a real clock or a random value, with why.
MASKED = {
    "record.salt": "a fresh random salt each time a record is sealed (sealed_ledger.seal_entry)",
    "record.recorded_at_utc": "the real clock when the ledger line is made (ledger.ledger_entry)",
}
MASK = "MASKED"
# What the dry run puts on the virtual clock instead of the real one.
ON_THE_VIRTUAL_CLOCK = {
    "comment Time Spent": "forecasting_tools.forecast_bots.forecast_bot.time, the library's question timer",
    "spend recorded_at_utc and utc_day": "the meter's clock",
    "the date in the research prompt": "main._utc_now",
    "the date in the forecast prompts": "the bot's clock",
}

_COMMON = {
    "background_info": "SYNTHETIC background.",
    "resolution_criteria": "SYNTHETIC criteria.",
    "fine_print": "SYNTHETIC fine print.",
}
_START = "START TEXT <><><><><><><><><><><>"
_END = "<><><><><><><><><><><> END TEXT"


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


# ------------------------------------------------------------ the fixtures


def load_questions() -> list[MetaculusQuestion]:
    """The 60 SYNTHETIC questions, made fresh each call (a run marks them)."""
    document = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    launch = _utc(document["launch_utc"])
    groups: dict[int, list[int]] = {}
    for item in document["questions"]:
        if item.get("group") is not None:
            groups.setdefault(item["group"], []).append(item["id"])
    questions: list[MetaculusQuestion] = []
    for item in document["questions"]:
        common: dict[str, Any] = dict(
            question_text=item["text"],
            id_of_post=item["post"],
            id_of_question=item["id"],
            page_url=f"https://www.metaculus.com/questions/{item['post']}/",
            tournament_slugs=[TOURNAMENT],
            open_time=launch,
            close_time=launch + timedelta(minutes=item["close_minutes"]),
            **_COMMON,
        )
        if item.get("group") is not None:
            common["group_question_option"] = item["group_option"]
            common["question_ids_of_group"] = list(groups[item["group"]])
        kind = item["type"]
        if kind == "binary":
            question: MetaculusQuestion = BinaryQuestion(**common)
        elif kind == "multiple_choice":
            question = MultipleChoiceQuestion(options=list(item["options"]), **common)
        elif kind in ("numeric", "discrete"):
            made = NumericQuestion if kind == "numeric" else DiscreteQuestion
            question = made(
                lower_bound=float(item["lower"]),
                upper_bound=float(item["upper"]),
                open_lower_bound=item["open_lower"],
                open_upper_bound=item["open_upper"],
                zero_point=None if item.get("zero_point") is None else float(item["zero_point"]),
                cdf_size=201 if kind == "numeric" else item["outcomes"] + 1,
                unit_of_measure=item["unit"],
                **common,
            )
        elif kind == "date":
            question = DateQuestion(
                lower_bound=_utc(item["lower_utc"]),
                upper_bound=_utc(item["upper_utc"]),
                open_lower_bound=item["open_lower"],
                open_upper_bound=item["open_upper"],
                **common,
            )
        else:
            raise ValueError(f"Unknown question type {kind!r} in {QUESTIONS_FILE.name}")
        question.already_forecasted = False
        questions.append(question)
    return questions


def load_answers() -> dict[str, dict[str, str | None]]:
    return json.loads(ANSWERS_FILE.read_text(encoding="utf-8"))


class MixAnswers:
    """
    The fake forecaster (it replaces SyntheticModels.forecast_answer). The
    question comes from spend.current_question, the kind of call from the
    prompt, in this order:
    1. "There is a problem with your answer:": P2's re-ask, answered p2_again;
    2. "Percentile 99:" or "Give one probability for each outcome below": P2's
       first ask, answered p2_first;
    3. anything else that reached the forecast role: today's prompt, live.
    Today's prompts hold none of the markers of 1 and 2. A kind with no
    scripted answer raises, so an unexpected call cannot pass unseen.
    """

    REASK = "There is a problem with your answer:"
    P2_FIRST = ("Percentile 99:", "Give one probability for each outcome below")

    def __init__(self, answers: dict[str, dict[str, str | None]]) -> None:
        self.answers = answers
        self.calls: list[tuple[int, str]] = []

    @classmethod
    def kind_of(cls, prompt: str) -> str:
        if cls.REASK in prompt:
            return "p2_again"
        if any(marker in prompt for marker in cls.P2_FIRST):
            return "p2_first"
        return "live"

    def __call__(self, model: str, prompt: str, n: int) -> str:
        tag = current_question.get()
        if tag is None or tag.question_id is None:
            raise AssertionError("SYNTHETIC: a forecast call outside any question")
        kind = self.kind_of(prompt)
        self.calls.append((tag.question_id, kind))
        answer = self.answers.get(str(tag.question_id), {}).get(kind)
        if answer is None:
            raise AssertionError(f"SYNTHETIC: no {kind} answer is scripted for question {tag.question_id}")
        return answer


def _date_parse_answer(original):
    """
    The parsing model's answer: a date question's percentiles as ISO dates at
    midnight UTC (SyntheticModels reads numbers only); anything else as before.
    """

    def parse(prompt: str) -> str:
        if "DatePercentile" not in prompt:
            return original(prompt)
        start = prompt.find(_START)
        end = prompt.find(_END, start + len(_START))
        text = prompt[start + len(_START) : end] if start >= 0 and end >= 0 else prompt
        found = re.findall(r"Percentile (\d+): (\d{4}-\d{2}-\d{2})", text)
        return json.dumps([{"percentile": int(p) / 100, "value": f"{d}T00:00:00+00:00"} for p, d in found])

    return parse


# ------------------------------------------------------------ the site's rules


def site_problems(cdf: list[float], *, open_lower: bool, open_upper: bool, outcomes: int) -> list[str]:
    """
    The site's limits on a submitted CDF, written here from the rules and not
    from numeric.py: N + 1 points; every step, rounded to 10 places, at least
    round(0.01 / N, 10) and at most 0.2 x 200 / N; an open lower bound at
    least 0.001; an open upper bound at most 0.999; a closed bound exactly 0
    or 1. An empty list when the CDF passes.
    """
    problems: list[str] = []
    if len(cdf) != outcomes + 1:
        return [f"{len(cdf)} points for {outcomes} outcomes"]
    for i, v in enumerate(cdf):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            return [f"point {i} is not a probability"]
    least, most = round(0.01 / outcomes, 10), 0.2 * 200 / outcomes
    for i, (a, b) in enumerate(zip(cdf, cdf[1:])):
        step = round(b - a, 10)
        if step < least:
            problems.append(f"step {i + 1} is under the least allowed")
        if step > most:
            problems.append(f"step {i + 1} is over the most allowed")
    if open_lower and cdf[0] < 0.001:
        problems.append("under 0.001 at the open lower bound")
    if not open_lower and cdf[0] != 0.0:
        problems.append("not 0 at the closed lower bound")
    if open_upper and cdf[-1] > 0.999:
        problems.append("over 0.999 at the open upper bound")
    if not open_upper and cdf[-1] != 1.0:
        problems.append("not 1 at the closed upper bound")
    return problems


# ------------------------------------------------------------ the run


@dataclass
class MixResult:
    forecasts: dict[int, dict]
    comments: dict[int, str]
    records: dict[int, dict]
    calls: dict[int, list[tuple[str, str]]]
    kinds: dict[int, list[str]]
    spend: list[dict]
    worst_case: dict[int, str]
    reservation: dict[int, str]
    # The type of each exception forecast_questions returned (never its
    # message, which can hold model output), and any question posted twice.
    exceptions: list[str] = field(default_factory=list)
    posted_twice: list[int] = field(default_factory=list)
    # At shadow: P2's pass after the batch. Its records (forecasts/p2_shadow.jsonl,
    # opened), its spend lines, its calls and its line for the run log. calls,
    # kinds aside, and spend above hold the batch's own (the live path's).
    shadow_records: dict[int, dict] = field(default_factory=dict)
    shadow_spend: list[dict] = field(default_factory=list)
    shadow_calls: dict[int, list[tuple[str, str]]] = field(default_factory=dict)
    pass_line: str | None = None


def _plain(value: Any) -> Any:
    """What the request would carry: the value through JSON."""
    return json.loads(json.dumps(value))


def _set_or_unset(case: OfflineTestCase, name: str, value: str | None) -> None:
    """Set a variable for this test, or (None) make sure it is unset for it."""
    if value is not None:
        case.set_env(**{name: value})
        return
    previous = os.environ.pop(name, None)
    if previous is not None:
        case.addCleanup(os.environ.__setitem__, name, previous)


def _fresh_folder() -> Path:
    """A new folder for one run's ledger, spend log and alerts, inside the test's own folder."""
    n = 1
    while Path(f"p2-mix-run-{n}").exists():
        n += 1
    folder = Path(f"p2-mix-run-{n}")
    folder.mkdir()
    return folder


def run_mix(
    case: OfflineTestCase,
    *,
    switch: str | None,
    floor: str | None = None,
    at_once: int = 1,
    cap: str = CAP,
    costs: dict[str, str] | None = None,
    allowance: str | None = None,
) -> MixResult:
    """
    Runs the 60 questions once, as the launch would (tests/test_minibench_launch.py,
    bot()), and returns what was posted and spent. switch, floor and allowance
    set GLASS_EARTH_P2_NUMERIC, GLASS_EARTH_P2_EVEN_FLOOR and
    GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD for this test; None leaves them unset.
    cap is the daily cap (the launch cap unless given), and costs what each
    model's calls report (TYPICAL_COSTS), for this run only. At shadow, P2's
    pass runs after the batch, on the same virtual clock, as main.run runs it.
    Each run starts in a new folder, so a test can run the mix more than once.
    """
    import main

    # The golden is recorded on the defaults: no other GLASS_EARTH_ setting of
    # the shell reaches the run (support.py clears most of them, not all).
    for name in [n for n in os.environ if n.startswith("GLASS_EARTH_") and n not in _KEEP_ENV]:
        _set_or_unset(case, name, None)
    _set_or_unset(case, P2_ENV, switch)
    _set_or_unset(case, P2_FLOOR_ENV, floor)
    _set_or_unset(case, P2_ALLOWANCE_ENV, allowance)
    case.set_env(
        GLASS_EARTH_PARALLEL_QUESTIONS=str(at_once),
        GLASS_EARTH_MINIBENCH_FULL_VALUE="true",
        GLASS_EARTH_DEGRADE_BEFORE_SKIP="true",
    )
    answers = MixAnswers(load_answers())
    questions = load_questions()
    loop = VirtualTimeLoop()

    def now() -> datetime:
        return LAUNCH + timedelta(seconds=loop.time())

    first_call = len(case.models.calls)
    posted: list[tuple[int | None, str, Any, int]] = []
    held: dict[int, tuple[str, str]] = {}
    real_post = requests.post
    real_forecast_answer = case.models.forecast_answer
    had_parse = "parse_answer" in vars(case.models)
    real_parse = case.models.parse_answer
    real_costs = case.models.cost_by_model

    def capturing_post(url, json=None, **kwargs):
        tag = current_question.get()
        response = real_post(url, json=json, **kwargs)
        posted.append((tag.question_id if tag is not None else None, url, _plain(json), response.status_code))
        return response

    cwd = os.getcwd()
    os.chdir(_fresh_folder())
    try:
        if costs is not None:
            case.models.cost_by_model = dict(costs)
        meter = case.make_meter(
            cap=cap,
            reserve=RESERVE,
            run_mode="tournament",
            side_allowance=SIDE_ALLOWANCE,
            clock=now,
        )
        bot = case.make_bot(publish=True, meter=meter, run_mode="tournament")
        bot.clock = now
        real_running = meter.question_running

        @contextlib.contextmanager
        def holding(**kwargs):
            tag = current_question.get()
            if tag is not None and tag.question_id is not None and tag.question_id not in held:
                held[tag.question_id] = (str(kwargs["worst_case"]), str(kwargs["reservation"]))
            with real_running(**kwargs) as allowance:
                yield allowance

        meter.question_running = holding
        case.models.forecast_answer = answers
        case.models.parse_answer = _date_parse_answer(real_parse)
        requests.post = capturing_post
        batch_end: list[int] = []
        pass_lines: list[str] = []

        async def batch_then_pass():
            reports = await bot.forecast_questions(questions, return_exceptions=True)
            batch_end.append(len(case.models.calls))
            if bot.p2_numeric == "shadow":
                pass_lines.append(await bot.p2_shadow_pass(start_by=PASS_START_BY, stop_at=PASS_STOP_AT))
            return reports

        with (
            mock.patch.object(main, "_utc_now", now),
            mock.patch.object(library_forecast_bot, "time", types.SimpleNamespace(time=loop.time)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            reports = run_virtual(asyncio.wait_for(batch_then_pass(), RUN_LIMIT_SECONDS), loop)
        records = case.sealed_records()
        shadow_records = case.sealed_records(SHADOW_LEDGER, SHADOW_BOXES)
        every_line = case.read_jsonl("forecasts/spend.jsonl")
        spend = [line for line in every_line if line.get("event") != SHADOW_EVENT]
        shadow_spend = [line for line in every_line if line.get("event") == SHADOW_EVENT]
    finally:
        requests.post = real_post
        case.models.cost_by_model = real_costs
        case.models.forecast_answer = real_forecast_answer
        if had_parse:
            case.models.parse_answer = real_parse
        else:
            vars(case.models).pop("parse_answer", None)
        os.chdir(cwd)

    forecasts: dict[int, dict] = {}
    posted_twice: list[int] = []
    comments: dict[int, str] = {}
    comment_posts: list[tuple[int | None, dict]] = []
    for question_id, url, body, status in posted:
        if status >= 300:
            continue
        if url.endswith("/questions/forecast/"):
            for item in body:
                if item["question"] in forecasts:
                    posted_twice.append(item["question"])
                forecasts[item["question"]] = item
        elif url.endswith("/comments/create/"):
            comment_posts.append((question_id, body))
    # A comment is the question's that was running when it was posted; one
    # posted outside a question (a retry at the end of the run) goes to the
    # first question of its post that has none, in the order of their forecasts.
    by_post: dict[int, list[int]] = {}
    for question in questions:
        if question.id_of_question in forecasts:
            by_post.setdefault(question.id_of_post, []).append(question.id_of_question)
    for question_id, body in comment_posts:
        if question_id is None:
            waiting = [q for q in by_post.get(body["on_post"], []) if q not in comments]
            question_id = waiting[0] if waiting else 0
        comments[question_id] = body["text"]

    def by_question(made: list[dict]) -> dict[int, list[tuple[str, str]]]:
        out: dict[int, list[tuple[str, str]]] = {}
        for record in made:
            key = record["question_id"] if record["question_id"] is not None else 0
            out.setdefault(key, []).append(
                (record["model"], hashlib.sha256(record["prompt"].encode("utf-8")).hexdigest())
            )
        return out

    calls = by_question(case.models.calls[first_call : batch_end[0]])
    shadow_calls = by_question(case.models.calls[batch_end[0] :])
    kinds: dict[int, list[str]] = {}
    for question_id, kind in answers.calls:
        kinds.setdefault(question_id, []).append(kind)
    return MixResult(
        forecasts=forecasts,
        comments=comments,
        records={record["question_id"]: record for record in records},
        calls=calls,
        kinds=kinds,
        spend=spend,
        worst_case={q: w for q, (w, _) in held.items()},
        reservation={q: r for q, (_, r) in held.items()},
        exceptions=[type(r).__name__ for r in reports if isinstance(r, BaseException)],
        posted_twice=posted_twice,
        shadow_records={record["question_id"]: record for record in shadow_records},
        shadow_spend=shadow_spend,
        shadow_calls=shadow_calls,
        pass_line=pass_lines[0] if pass_lines else None,
    )


# ------------------------------------------------------------ the golden


def _masked(record: dict | None) -> dict | None:
    if record is None:
        return None
    out = dict(record)
    for name in MASKED:
        key = name.split(".", 1)[1]
        if key in out:
            out[key] = MASK
    return out


def golden_view(result: MixResult) -> dict:
    """What the golden holds of a run: per question, then the run's spend lines, in order."""
    ids = set(result.forecasts) | set(result.comments) | set(result.records) | set(result.worst_case)
    ids |= {q for q in result.calls if q != 0}
    questions = {}
    for q in sorted(ids):
        questions[str(q)] = {
            "forecast": result.forecasts.get(q),
            "comment": result.comments.get(q),
            "record": _masked(result.records.get(q)),
            "calls": [[model, digest] for model, digest in result.calls.get(q, [])],
            "worst_case_usd": result.worst_case.get(q),
            "reservation_usd": result.reservation.get(q),
        }
    view: dict[str, Any] = {"questions": questions, "spend": result.spend}
    if 0 in result.calls:
        view["calls_outside_questions"] = [[m, d] for m, d in result.calls[0]]
    return view


def golden_text(view: dict, *, commit: str) -> str:
    """The golden file: a few lines about it, then one line a question and one a spend line, so a review diff is short."""
    header = [
        ("about", "The P2 dry run's switch-off golden: what today's path posted for the 60 SYNTHETIC questions of "
                  "tests/fixtures/p2_mix/questions.json, answered from answers.json by the fake models. "
                  "Recorded by tests/record_p2_golden.py, compared by tests/test_p2_dry_run.py."),
        ("recorded_at_commit", commit),
        ("recorded_with", "python tests/record_p2_golden.py"),
        ("run", {"GLASS_EARTH_P2_NUMERIC": "unset", "GLASS_EARTH_P2_EVEN_FLOOR": "unset", "questions_at_once": 1,
                 "cap_usd": CAP, "reserve_usd": RESERVE, "side_allowance_usd": str(SIDE_ALLOWANCE),
                 "launch_utc": LAUNCH.strftime("%Y-%m-%dT%H:%M:%SZ")}),
        ("masked", sorted(MASKED)),
        ("masked_why", MASKED),
        ("on_the_virtual_clock", ON_THE_VIRTUAL_CLOCK),
    ]
    lines = ["{"]
    for key, value in header:
        lines.append(f" {canonical(key)}: {canonical(value)},")
    if "calls_outside_questions" in view:
        lines.append(f' "calls_outside_questions": {canonical(view["calls_outside_questions"])},')
    lines.append(' "questions": {')
    items = list(view["questions"].items())
    for i, (key, value) in enumerate(items):
        lines.append(f"  {canonical(key)}: {canonical(value)}" + ("," if i < len(items) - 1 else ""))
    lines.append(" },")
    lines.append(' "spend": [')
    for i, line in enumerate(view["spend"]):
        lines.append(f"  {canonical(line)}" + ("," if i < len(view["spend"]) - 1 else ""))
    lines.append(" ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def file_sha256(path: Path) -> str:
    """SHA-256 of a text file's bytes with LF line endings (git may check it out with CRLF on Windows)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_golden(path: Path = GOLDEN_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def golden_differences(
    view: dict, golden: dict, *, ids: set[int] | None = None, fields: set[str] | None = None
) -> list[str]:
    """
    Where a run's golden view differs from the golden, by question and field,
    canonical JSON text against text: question ids and field names only, never
    the contents. ids and fields narrow the comparison; the spend lines are
    compared only when neither is given.
    """
    out: list[str] = []
    want, got = golden["questions"], view["questions"]
    for key in sorted(set(want) | set(got), key=int):
        if ids is not None and int(key) not in ids:
            continue
        if key not in got:
            out.append(f"{key}: not posted")
            continue
        if key not in want:
            out.append(f"{key}: not in the golden")
            continue
        for name in sorted(set(want[key]) | set(got[key])):
            if fields is not None and name not in fields:
                continue
            if canonical(want[key].get(name)) != canonical(got[key].get(name)):
                out.append(f"{key}.{name}")
    if ids is None and fields is None:
        if canonical(golden.get("calls_outside_questions")) != canonical(view.get("calls_outside_questions")):
            out.append("calls_outside_questions")
        spend_want, spend_got = golden["spend"], view["spend"]
        if len(spend_want) != len(spend_got):
            out.append(f"spend: {len(spend_got)} lines, the golden has {len(spend_want)}")
        for i, (a, b) in enumerate(zip(spend_want, spend_got)):
            if canonical(a) != canonical(b):
                out.append(f"spend line {i + 1}")
    return out
