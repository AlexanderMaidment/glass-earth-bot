"""
F1: the replay of gate 2 for tickets N1, N2 and N4, on resolved questions only.

Written and tested on made-up numbers only. It has not been run on the bot's
own forecasts: that waits for the owner's yes.

Two commands, from the top of the repository:

    python scripts/f1_replay.py fetch --ledger forecasts/ledger.jsonl --out PATH
    python scripts/f1_replay.py score --ledger forecasts/ledger.jsonl --resolutions PATH
        [--seed 20261210] [--draws 4000] [--details PATH]

With P2's switch at shadow the ledger holds no P2 notes: they are sealed in
forecasts/p2_shadow.jsonl, beside the live record of each question P2's pass
asked about. Then take R1 and R3 from the ledger, as above, and R2 and R4
from the shadow file, scored with the same resolutions:

    python scripts/f1_replay.py score --ledger forecasts/p2_shadow.jsonl --resolutions PATH

Its R1 and R3 cover only the questions the pass asked about, so read them from
the ledger's run.

fetch makes Metaculus requests. Of each ledger line it reads three public
fields (question_id, url and post_id), never a record, a forecast or a box. It
asks for each post once (GET /posts/<id>/) through the learning loop's
MetaculusReader: one request at a time, 4 s apart (rule, learning_loop.py),
never retried, and the first 429, refusal or error stops it. For each of our
questions in a post it writes one line: status, resolution, times, scaling and
bounds, the group post and when the post was read. That is site data, so --out
must lie outside the repository, which is public. It takes METACULUS_TOKEN
from the environment, never from .env, and never prints it.

score makes no network request, calls no model and opens only the files it is
given. It reads the resolutions file first and keeps the questions that are
resolved, with a resolution that is not annulled or ambiguous and a resolve
time no later than the time their line was fetched. A line marked resolved
without a resolution or a resolve time, or resolved after it was fetched,
stops score (exit 2) before the ledger is opened. Of every other question's
ledger lines score reads the question id and nothing more. A sealed line is
never opened: score takes no key, so a forecast still sealed at the close is
left out.

For each resolved question the forecast used is the latest recorded at or
before the close (the actual close, else the scheduled one), as the learning
loop takes it, and test-area questions are left out. The gain on a question is
100 x k x (ln p_new - ln p_old), k = 0.5 (rule) for numeric and discrete
questions, where p is a CDF's mass in the outcome's bucket, floored at 1e-12
(rule). Each row's 95% interval comes from 4,000 (rule) bootstrap draws over
units with random.Random(20261210) (rule). A unit is a post, so the questions
of a group are drawn together.

The rows, each printed with its rule (paraphrased) and the reading used (e):
  R1   the even floor (N1): numeric questions rebuilt from the members' stated
       percentiles with numeric.py at even floors of 1, 2 and 5% (rule); the
       floor with the highest sum of gains against 5% wins, and a tie keeps 5%.
       The same on discrete questions prints for information.
  R1b  the same on the answers in P2's own notes, for information.
  R2   P2 against the live CDF (N2), on numeric questions with a shadow note
       (at shadow, in forecasts/p2_shadow.jsonl).
  R3   the 2% tail floor against the site's least, 0.1% (rule), on R1's
       questions with an open bound. R3b: the same on P2's own answers, for
       information.
  R4   P2 against the live CDF on discrete questions (N4), as R2.
R1, R1b and R3 need numeric.to_submission_p2 to take even_floor and
tail_floor; until it does, those rows print NOT AVAILABLE.

Exit codes: score 0 when done, 2 when refused or the arguments are wrong.
fetch 0 when every post was read, 1 when the requests stopped early (what was
read is written), 2 when refused or the arguments are wrong.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numeric  # noqa: E402  (plain Python: it opens no file and no connection)

SEED = 20261210
DRAWS = 4000
# Below 40 draws the lower end of the interval would be the smallest draw itself (c).
MIN_DRAWS = 40
# Numeric and discrete questions count half in the site's scores (rule).
K = 0.5
# Keeps the log finite on a mass of zero (rule).
P_FLOOR = 1e-12
FLOORS = (0.01, 0.02, 0.05)
DEFAULT_FLOOR = 0.05
# Sums of gains this close count as a tie (rule).
TIE_POINTS = 0.05
TAIL_FLOOR = numeric.TAIL_FLOOR
SITE_LEAST_TAIL = numeric.OPEN_BOUND_MIN
CONTINUOUS_BINS = 200
PERCENTILES = numeric.PERCENTILES
# As the learning loop names them (a test keeps the two in step).
TEST_AREA_RUN_MODE = "test_questions"
CANCELLED = ("annulled", "ambiguous")
SCORED_TYPES = ("numeric", "discrete")
NOTE_VERSION = 1
FLOOR_KEYWORDS = ("even_floor", "tail_floor")
EXIT_DONE = 0
EXIT_STOPPED = 1
EXIT_REFUSED = 2

# Each row's rule, paraphrased from the design (P2 design, F1) and printed as "Rule (paraphrased)". It holds only what
# the rule says; how this script reads it, with the choices still open, is the row's reading (READINGS).
RULES = {
    "R1": "The even floor with the highest sum of gains on our own resolved numeric questions is picked; "
    "a tie keeps 5%.",
    "R2": "P2's CDFs must not score below the live ones on our own resolved numeric questions, "
    "with the interval stated.",
    "R3": "The 2% tail floor is read as a row of its own: its sign is not settled.",
    "R4": "N4's forecasts must not score below the live ones on our own resolved discrete questions.",
    "info": "For information only: no verdict rests on this row.",
}
NOT_AVAILABLE = "NOT AVAILABLE: numeric.to_submission_p2 takes no even_floor and tail_floor yet"


class Refused(Exception):
    """F1 stops with exit 2. The message holds ids and reasons, never question text."""


class Unreadable(ValueError):
    """One question cannot be scored or rebuilt. The message is a short reason, never question text."""


# ---------------------------------------------------------------- small helpers


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any) -> float | None:
    """A finite number from a number or a numeric string."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def parse_time(value: Any) -> datetime | None:
    """A UTC time from ISO text or seconds since 1970, as the learning loop reads one."""
    if _is_number(value):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def utc_text(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json_lines(path: Path) -> tuple[list[tuple[int, Any]], list[int]]:
    """Each line's JSON value with its line number, and the numbers of the lines that are not JSON."""
    values: list[tuple[int, Any]] = []
    bad: list[int] = []
    with open(path, encoding="utf-8") as file:
        for number, text in enumerate(file, start=1):
            if not text.strip():
                continue
            try:
                values.append((number, json.loads(text)))
            except json.JSONDecodeError:
                bad.append(number)
    return values, bad


def inside_repository(path: Path) -> bool:
    target = os.path.normcase(os.path.realpath(path))
    repo = os.path.normcase(os.path.realpath(REPO))
    try:
        return os.path.commonpath([target, repo]) == repo
    except ValueError:  # another drive
        return False


def _check_new_file_outside(path: Path, what: str) -> None:
    if inside_repository(path):
        raise Refused(
            f"F1 refused: {what} must lie outside the repository, which is public; it would hold "
            "data from the site or about our forecasts."
        )
    if path.exists():
        raise Refused(f"F1 refused: {what} already exists ({path}); give a new path, so nothing is overwritten.")


# ---------------------------------------------------------------- resolutions


@dataclass(frozen=True)
class Resolution:
    """A question the resolutions file says has resolved, with a resolution that is not annulled or ambiguous."""

    question_id: int
    line: Mapping[str, Any]
    resolution: str
    close: datetime | None

    @property
    def unit(self) -> tuple[str, int]:
        """The bootstrap's unit: the group post, else the question's own post, else the question."""
        group = self.line.get("group_post")
        if _is_int(group):
            return ("post", group)
        post = self.line.get("post_id")
        if _is_int(post):
            return ("post", post)
        return ("question", self.question_id)


@dataclass
class Resolutions:
    resolved: dict[int, Resolution] = field(default_factory=dict)
    cancelled: set[int] = field(default_factory=set)
    not_resolved: set[int] = field(default_factory=set)


def _refuse(question_id: int, reason: str) -> Refused:
    return Refused(
        f"F1 refused: question {question_id} is marked resolved but {reason}. "
        "F1 reads resolved questions only."
    )


def read_resolutions(lines: Iterable[tuple[int, Any]]) -> Resolutions:
    """
    The resolved questions, checked before any ledger line is read. A line
    marked resolved that has no resolution or no resolve time, or that resolved
    after its line was fetched, stops F1. So does a line that is not a question
    line, or a question with two lines: the file is then not one fetch wrote.
    """
    found = Resolutions()
    seen: set[int] = set()
    for number, line in lines:
        if not isinstance(line, Mapping):
            raise Refused(f"F1 refused: line {number} of the resolutions file is not a JSON object.")
        question_id = line.get("question_id")
        if not _is_int(question_id):
            raise Refused(f"F1 refused: line {number} of the resolutions file has no question id.")
        if question_id in seen:
            raise Refused(f"F1 refused: question {question_id} has more than one line in the resolutions file.")
        seen.add(question_id)
        if line.get("status") != "resolved":
            found.not_resolved.add(question_id)
            continue
        resolution = line.get("resolution")
        if not isinstance(resolution, str) or not resolution.strip():
            raise _refuse(question_id, "it has no resolution")
        resolved_at = parse_time(line.get("actual_resolve_time"))
        if resolved_at is None:
            raise _refuse(question_id, "it has no resolve time")
        fetched_at = parse_time(line.get("fetched_at_utc"))
        if fetched_at is None:
            raise _refuse(question_id, "its line has no fetch time")
        if resolved_at > fetched_at:
            raise _refuse(question_id, "its resolve time is after the time its line was fetched")
        if resolution in CANCELLED:
            found.cancelled.add(question_id)
            continue
        close = parse_time(line.get("actual_close_time")) or parse_time(line.get("scheduled_close_time"))
        found.resolved[question_id] = Resolution(question_id, line, resolution, close)
    return found


# ---------------------------------------------------------------- ledger


@dataclass(frozen=True)
class Forecast:
    """One forecast of a resolved question. record is None while it is still sealed."""

    recorded_at: datetime | None
    record: Mapping[str, Any] | None
    order: int


@dataclass
class LedgerRead:
    seen: set[int] = field(default_factory=set)
    forecasts: dict[int, list[Forecast]] = field(default_factory=dict)
    test_area: set[int] = field(default_factory=set)


def read_ledger(lines: Sequence[tuple[int, Any]], wanted: set[int] | frozenset[int]) -> LedgerRead:
    """
    Every question id in the ledger, and the forecasts of the questions in
    `wanted` only, read as the learning loop reads them. To find a line's
    question F1 reads its "revealed" and "sealed" marks and its question_id (a
    reveal line's is in its record); a line of any other question is read no
    further. A sealed line gives its time and seal, and its record comes from
    the reveal line of the same seal and question, if there is one.
    """
    read = LedgerRead()
    sealed: list[tuple[int, Mapping[str, Any], int]] = []
    reveals: dict[str, tuple[int, Mapping[str, Any], int]] = {}
    full: list[tuple[int, Mapping[str, Any], int]] = []
    for order, (_, line) in enumerate(lines):
        if not isinstance(line, Mapping):
            continue
        if line.get("revealed") is True:
            record = line.get("record")
            question_id = record.get("question_id") if isinstance(record, Mapping) else None
            if not _is_int(question_id):
                continue
            read.seen.add(question_id)
            if question_id not in wanted or line.get("dry_run"):
                continue
            seal = line.get("seal_sha256")
            if isinstance(seal, str):
                # The last reveal of a seal wins, as in the learning loop.
                reveals[seal] = (question_id, record, order)
        elif line.get("sealed") is True:
            question_id = line.get("question_id")
            if not _is_int(question_id):
                continue
            read.seen.add(question_id)
            if question_id not in wanted or line.get("dry_run"):
                continue
            sealed.append((question_id, line, order))
        else:
            question_id = line.get("question_id")
            if not _is_int(question_id):
                continue
            read.seen.add(question_id)
            if question_id not in wanted or line.get("dry_run"):
                continue
            full.append((question_id, line, order))

    def add(question_id: int, recorded_at: datetime | None, record: Mapping[str, Any] | None, run_mode: Any,
            order: int) -> None:
        read.forecasts.setdefault(question_id, []).append(Forecast(recorded_at, record, order))
        if run_mode == TEST_AREA_RUN_MODE:
            read.test_area.add(question_id)

    matched: set[str] = set()
    for question_id, line, order in sealed:
        seal = line.get("seal_sha256")
        record = None
        if isinstance(seal, str) and seal in reveals and reveals[seal][0] == question_id:
            record = reveals[seal][1]
            matched.add(seal)
        recorded_at = parse_time(line.get("recorded_at_utc"))
        if recorded_at is None and record is not None:
            recorded_at = parse_time(record.get("recorded_at_utc"))
        run_mode = line.get("run_mode") or (record.get("run_mode") if record is not None else None)
        add(question_id, recorded_at, record, run_mode, order)
    # A reveal whose sealed line is missing still names its forecast.
    for seal, (question_id, record, order) in reveals.items():
        if seal not in matched:
            add(question_id, parse_time(record.get("recorded_at_utc")), record, record.get("run_mode"), order)
    for question_id, line, order in full:
        add(question_id, parse_time(line.get("recorded_at_utc")), line, line.get("run_mode"), order)
    return read


def forecast_at_close(forecasts: Sequence[Forecast], close: datetime | None) -> Forecast | None:
    """The latest forecast recorded at or before the close (any, if the close is unknown), as the learning loop."""
    best: Forecast | None = None
    for forecast in forecasts:
        if forecast.recorded_at is None:
            continue
        if close is not None and forecast.recorded_at > close:
            continue
        if best is None or (forecast.recorded_at, forecast.order) >= (best.recorded_at, best.order):
            best = forecast
    return best


# ---------------------------------------------------------------- where the outcome fell


@dataclass(frozen=True)
class Scale:
    range_min: float
    range_max: float
    zero_point: float | None
    bins: int
    inbound: int | None
    open_lower: bool | None
    open_upper: bool | None


def scale_of(line: Mapping[str, Any]) -> Scale:
    """The question's range and grid from its resolutions line; bins as the learning loop counts them."""
    low, high = _number(line.get("range_min")), _number(line.get("range_max"))
    if low is None or high is None or not low < high:
        raise Unreadable("range")
    zero = line.get("zero_point")
    zero_point = None if zero is None else _number(zero)
    if zero is not None and zero_point is None:
        raise Unreadable("zero point")
    count = line.get("inbound_outcome_count")
    if count is not None and (not _is_int(count) or count < 1):
        raise Unreadable("outcome count")
    open_lower, open_upper = line.get("open_lower_bound"), line.get("open_upper_bound")
    return Scale(
        low,
        high,
        zero_point,
        count if count is not None else CONTINUOUS_BINS,
        count,
        open_lower if isinstance(open_lower, bool) else None,
        open_upper if isinstance(open_upper, bool) else None,
    )


def _ratio(range_min: float, range_max: float, zero_point: float | None) -> float | None:
    """The log-scale ratio of a question with a zero point, or None for a linear one (the learning loop's)."""
    if zero_point is None:
        return None
    ratio = (range_max - zero_point) / (range_min - zero_point)
    return ratio if ratio > 0 and ratio != 1 else None


def unscaled_location(value: float, range_min: float, range_max: float, zero_point: float | None) -> float:
    """A value's place on the forecast's axis, 0 at the lower bound and 1 at the upper (the learning loop's formula)."""
    ratio = _ratio(range_min, range_max, zero_point)
    if ratio is not None:
        return math.log((value - range_min) * (ratio - 1) / (range_max - range_min) + 1) / math.log(ratio)
    return (value - range_min) / (range_max - range_min)


def outcome_location(resolution: str, scale: Scale) -> float:
    if resolution == "below_lower_bound":
        return -math.inf
    if resolution == "above_upper_bound":
        return math.inf
    try:
        value = float(resolution)
    except ValueError:
        raise Unreadable("outcome") from None
    if not math.isfinite(value):
        raise Unreadable("outcome")
    if value < scale.range_min:
        return -math.inf
    if value > scale.range_max:
        return math.inf
    try:
        location = unscaled_location(value, scale.range_min, scale.range_max, scale.zero_point)
    except (ValueError, ZeroDivisionError):
        raise Unreadable("outcome") from None
    # A value inside the range lies inside it: on a log scale the formula can put the upper bound itself a hair above
    # 1, which would score it beyond the bound.
    return min(1.0, max(0.0, location))


def bucket_index(location: float, bins: int) -> int:
    """0 below the range, 1 to bins inside (an edge counts in the lower bin, the lower bound in bin 1), bins + 1 above."""
    if location < 0:
        return 0
    if location > 1:
        return bins + 1
    if location == 1:
        return bins
    return max(int(location * bins + 1 - 1e-10), 1)


def mass_at(cdf: Sequence[float], bucket: int) -> float:
    """The CDF's mass in one bucket: cdf[0] below, 1 - cdf[-1] above, a step inside."""
    if bucket <= 0:
        return cdf[0]
    if bucket >= len(cdf):
        return 1.0 - cdf[-1]
    return cdf[bucket] - cdf[bucket - 1]


def paired_gain(p_new: float, p_old: float, k: float = K) -> float:
    """100 x k x (ln p_new - ln p_old), each mass floored at 1e-12 (rule)."""
    return 100.0 * k * (math.log(max(p_new, P_FLOOR)) - math.log(max(p_old, P_FLOOR)))


def read_cdf(value: Any, points: int) -> list[float]:
    """A CDF as sent: `points` numbers from 0 to 1 that never fall."""
    if not isinstance(value, list) or len(value) != points:
        raise Unreadable("distribution")
    heights = []
    for height in value:
        if not _is_number(height) or not 0.0 <= height <= 1.0:
            raise Unreadable("distribution")
        heights.append(float(height))
    if any(b < a for a, b in zip(heights, heights[1:])):
        raise Unreadable("distribution")
    return heights


# ---------------------------------------------------------------- one question


@dataclass(frozen=True)
class Case:
    """A resolved question with a forecast at its close. Numeric and discrete ones carry their scale and outcome."""

    question_id: int
    unit: tuple[str, int]
    type: str
    record: Mapping[str, Any]
    scale: Scale | None = None
    bucket: int | None = None
    posted: tuple[float, ...] | None = None

    @property
    def p_posted(self) -> float:
        assert self.posted is not None and self.bucket is not None
        return mass_at(self.posted, self.bucket)

    @property
    def open_bound(self) -> bool:
        return bool(self.scale and (self.scale.open_lower or self.scale.open_upper))


def make_case(resolution: Resolution, record: Mapping[str, Any]) -> Case:
    question_type = record.get("type")
    if not isinstance(question_type, str) or question_type != resolution.line.get("type"):
        raise Unreadable("type")
    if question_type not in SCORED_TYPES:
        return Case(resolution.question_id, resolution.unit, question_type, record)
    scale = scale_of(resolution.line)
    final = record.get("final_forecast")
    posted = read_cdf(final.get("continuous_cdf") if isinstance(final, Mapping) else None, scale.bins + 1)
    bucket = bucket_index(outcome_location(resolution.resolution, scale), scale.bins)
    return Case(resolution.question_id, resolution.unit, question_type, record, scale, bucket, tuple(posted))


def note_of(record: Mapping[str, Any]) -> tuple[str, Mapping[str, Any] | None]:
    """P2's note in a record: ("none", None), ("on", note), ("shadow", note) or ("unreadable", None)."""
    note = record.get("p2")
    if note is None:
        return "none", None
    if not isinstance(note, Mapping) or note.get("version") != NOTE_VERSION:
        return "unreadable", None
    mode = note.get("mode")
    if mode not in ("on", "shadow"):
        return "unreadable", None
    return mode, note


# ---------------------------------------------------------------- rebuilding with numeric.py


def floors_available() -> bool:
    """True when numeric.to_submission_p2 takes the even floor and the tail floor as settings."""
    try:
        parameters = inspect.signature(numeric.to_submission_p2).parameters
    except (TypeError, ValueError):
        return False
    return all(name in parameters for name in FLOOR_KEYWORDS)


def grid_for(case: Case) -> numeric.Grid:
    """numeric.py's grid for the question: 201 points for a numeric one, one per outcome plus one for a discrete one."""
    scale = case.scale
    if scale is None or scale.open_lower is None or scale.open_upper is None:
        raise Unreadable("bounds")
    if case.type == "numeric":
        if scale.bins != CONTINUOUS_BINS:
            raise Unreadable("grid")
        inbound = None
    else:
        if scale.inbound is None:
            raise Unreadable("grid")
        inbound = scale.inbound
    try:
        bounds = numeric.Bounds(
            scale.range_min,
            scale.range_max,
            scale.open_lower,
            scale.open_upper,
            zero_point=scale.zero_point,
            inbound_outcome_count=inbound,
        )
        bounds.check()
    except ValueError:
        raise Unreadable("bounds") from None
    grid = numeric.Grid(bounds)
    if grid.points != scale.bins + 1:
        raise Unreadable("grid")
    return grid


def _percent_key(value: float) -> float:
    """A percentile in percent, as a whole number when it is one (round(100 x p) on a stored fraction)."""
    whole = round(value)
    return int(whole) if abs(value - whole) < 1e-6 else value


def stated_of(forecast: Any) -> dict[float, float]:
    """A live member's stated percentiles, keyed in percent. The record holds fractions (ledger.forecast_as_json)."""
    items = forecast.get("percentiles") if isinstance(forecast, Mapping) else None
    if not isinstance(items, list) or not items:
        raise Unreadable("percentiles")
    stated: dict[float, float] = {}
    for item in items:
        percentile = item.get("percentile") if isinstance(item, Mapping) else None
        value = item.get("value") if isinstance(item, Mapping) else None
        if not (_is_number(percentile) and _is_number(value)) or not 0.0 < percentile < 1.0:
            raise Unreadable("percentiles")
        key = _percent_key(100.0 * percentile)
        if key in stated:
            raise Unreadable("percentiles")
        stated[key] = float(value)
    return stated


def _built(make: Callable[[], list[float]]) -> list[float]:
    try:
        return make()
    except (ValueError, ArithmeticError):
        raise Unreadable("not rebuilt") from None


def live_mixture(case: Case, grid: numeric.Grid) -> list[float]:
    """The members' mean CDF, each member rebuilt from its stated percentiles with numeric.cdf_from_percentiles."""
    members = case.record.get("model_forecasts")
    if not isinstance(members, list) or not members:
        raise Unreadable("members")
    cdfs = []
    for member in members:
        forecast = member.get("forecast") if isinstance(member, Mapping) else None
        stated = stated_of(forecast)
        cdfs.append(_built(lambda: numeric.cdf_from_percentiles(stated, grid)))
    return _built(lambda: numeric.mixture(cdfs))


def _tail(value: Any) -> float | None:
    if value is None:
        return None
    if not _is_number(value):
        raise Unreadable("note")
    return float(value)


def _note_stated(pairs: Any) -> dict[float, float]:
    """A note's stated percentiles, [[percentile, value], ...], in percent or as fractions, keyed in percent."""
    if not isinstance(pairs, list) or not pairs:
        raise Unreadable("note")
    raw = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not all(_is_number(x) for x in pair):
            raise Unreadable("note")
        raw.append((float(pair[0]), float(pair[1])))
    keys = [p for p, _ in raw]
    if all(_percent_key(p) in PERCENTILES for p in keys):
        scale = 1.0
    elif all(_percent_key(100.0 * p) in PERCENTILES for p in keys):
        scale = 100.0
    else:
        raise Unreadable("note")
    stated = {_percent_key(scale * p): v for p, v in raw}
    if len(stated) != len(raw):
        raise Unreadable("note")
    return stated


def note_mixture(note: Mapping[str, Any], grid: numeric.Grid) -> list[float]:
    """The mean CDF of P2's own answers in a note, when every member's answer was used."""
    members = note.get("members")
    answer = note.get("answer")
    if not isinstance(members, list) or not members:
        raise Unreadable("note")
    cdfs = []
    for member in members:
        if not isinstance(member, Mapping) or member.get("result") != "used":
            raise Unreadable("not every member used")
        below, above = _tail(member.get("below")), _tail(member.get("above"))
        if answer == "percentiles":
            stated = _note_stated(member.get("stated"))
            cdfs.append(
                _built(
                    lambda: numeric.cdf_from_percentiles(
                        numeric.with_tails(stated, grid.bounds, below=below, above=above), grid
                    )
                )
            )
        elif answer == "pmf":
            pmf = member.get("pmf")
            if not isinstance(pmf, list) or not all(_is_number(x) for x in pmf):
                raise Unreadable("note")
            values = [float(x) for x in pmf]
            cdfs.append(_built(lambda: numeric.cdf_from_pmf(values, grid, below=below or 0.0, above=above or 0.0)))
        else:
            raise Unreadable("note")
    return _built(lambda: numeric.mixture(cdfs))


def submitted(mix: Sequence[float], grid: numeric.Grid, even_floor: float, tail_floor: float) -> list[float]:
    """What P2 would send at these floors (numeric.to_submission_p2)."""
    return _built(lambda: numeric.to_submission_p2(list(mix), grid, even_floor=even_floor, tail_floor=tail_floor))


# ---------------------------------------------------------------- scores and the bootstrap


@dataclass(frozen=True)
class Scored:
    question_id: int
    unit: tuple[str, int]
    gain: float
    p_new: float
    p_old: float


@dataclass(frozen=True)
class Summary:
    questions: int
    units: int
    total: float
    mean: float | None
    low: float | None
    high: float | None
    above: float | None  # the share of draws above 0


def interval_indices(draws: int) -> tuple[int, int]:
    """The sorted draws that bound the 95% interval: 100 and 3,899 of 4,000 (c)."""
    return int(0.025 * draws), int(0.975 * draws) - 1


def bootstrap_means(units: Sequence[Sequence[float]], *, seed: int, draws: int) -> list[float]:
    """
    Each draw takes as many units as there are, with replacement, and its
    statistic is the mean gain per question in them. A unit's questions are
    always drawn together. Returned sorted.
    """
    rnd = random.Random(seed)
    count = len(units)
    means = []
    for _ in range(draws):
        total, questions = 0.0, 0
        for _ in range(count):
            unit = rnd.choice(units)
            total += sum(unit)
            questions += len(unit)
        means.append(total / questions)
    means.sort()
    return means


def summarize(scored: Sequence[Scored], *, seed: int, draws: int) -> Summary:
    groups: dict[tuple[str, int], list[float]] = {}
    for item in sorted(scored, key=lambda s: (s.unit, s.question_id)):
        groups.setdefault(item.unit, []).append(item.gain)
    units = [groups[key] for key in sorted(groups)]
    gains = [gain for unit in units for gain in unit]
    if not gains:
        return Summary(0, 0, 0.0, None, None, None, None)
    total = sum(gains)
    means = bootstrap_means(units, seed=seed, draws=draws)
    low_index, high_index = interval_indices(draws)
    above = sum(1 for m in means if m > 0) / float(draws)
    return Summary(len(gains), len(units), total, total / len(gains), means[low_index], means[high_index], above)


# ---------------------------------------------------------------- verdicts


def pick_floor(sums: Mapping[float, float]) -> float:
    """
    The even floor with the highest sum of gains against 5%. A floor within
    TIE_POINTS of the highest sum ties with it; among the tied, 5% is kept,
    else 2% is taken.
    """
    best = max(sums[floor] for floor in FLOORS)
    tied = [floor for floor in FLOORS if sums[floor] >= best - TIE_POINTS]
    for floor in (0.05, 0.02, 0.01):
        if floor in tied:
            return floor
    raise AssertionError("no floor")


def not_negative(summary: Summary) -> str:
    if summary.questions == 0:
        return "NO DATA"
    assert summary.mean is not None
    return "PASS" if summary.mean >= 0 else "FAIL"


def tail_verdict(summary: Summary) -> str:
    if summary.questions == 0:
        return "NO DATA"
    return "KEEP" if summary.total >= 0 else "FOR ALEX"


# ---------------------------------------------------------------- rows


@dataclass(frozen=True)
class Comparison:
    label: str
    scored: tuple[Scored, ...]
    summary: Summary


@dataclass(frozen=True)
class Row:
    name: str
    title: str
    questions: int
    units: int
    left_out: tuple[tuple[str, int], ...]
    comparisons: tuple[Comparison, ...]
    verdict: str
    rule: str
    reading: str


READINGS = {
    "R1": "Numeric questions whose record was not posted by P2: each member's stated percentiles through "
    "numeric.cdf_from_percentiles, the members' mean, then numeric.to_submission_p2 at each even floor with "
    "the 2% tail floor; gains at the outcome against 5%, k = 0.5. The highest sum wins; sums within 0.05 "
    "points tie (a choice still open), a tie with 5% keeps 5%, and a tie of 1% with 2% takes 2%.",
    "R1 discrete": "As R1, on discrete questions.",
    "R1b": "As R1, on the answers in P2's own notes (both modes), when every member's answer was used.",
    "R1b discrete": "As R1b, on discrete questions.",
    "R2": "Numeric questions whose record holds a shadow note: the note's CDF against the posted one at the "
    "outcome, k = 0.5, whenever the note holds one, used or not (a note whose members were not all used holds "
    "P2's members beside the live ones); a note with none (skipped) counts 0, as it would have sent the live "
    "forecast. Not below means a mean gain of 0 or more, a choice still open; the 95% interval is printed beside it.",
    "R3": "R1's rebuilt questions, numeric and discrete, with an open bound: at the 5% even floor, a 2% tail "
    "floor against 0.1%, the site's least beyond an open bound. KEEP when the gains sum to 0 or more, else the "
    "call is Alex's: the ticket gives no threshold.",
    "R3b": "As R3, on R1b's rebuilt questions.",
    "R4": "Discrete questions whose record holds a shadow note, as R2: not below means a mean gain of 0 or more.",
}

TITLES = {
    "R1": "the even floor (N1), numeric questions",
    "R1 discrete": "the even floor, discrete questions",
    "R1b": "the even floor on P2's own answers, numeric questions",
    "R1b discrete": "the even floor on P2's own answers, discrete questions",
    "R2": "P2 against the live CDF (N2), numeric questions",
    "R3": "the 2% tail floor, numeric and discrete questions with an open bound",
    "R3b": "the 2% tail floor on P2's own answers",
    "R4": "P2 against the live CDF (N4), discrete questions",
}


def _percent(floor: float) -> str:
    return f"{floor * 100:g}%"


def _row(name: str, cases: Sequence[Case], left_out: Counter, comparisons: Sequence[Comparison], verdict: str,
         rule: str) -> Row:
    return Row(name, TITLES[name], len(cases), len({case.unit for case in cases}),
               tuple(sorted((reason, count) for reason, count in left_out.items() if count)),
               tuple(comparisons), verdict, rule, READINGS[name])


@dataclass(frozen=True)
class Rebuilt:
    case: Case
    grid: numeric.Grid
    mix: tuple[float, ...]
    masses: Mapping[float, float]  # the mass at the outcome at each even floor, with the 2% tail floor


def rebuild(cases: Sequence[Case], source: str) -> tuple[list[Rebuilt], Counter]:
    """
    Each question's P2 forecast at the even floors of 1, 2 and 5%. source
    "live": from the members' stated percentiles, for records not posted by
    P2. source "notes": from the answers in P2's own note.
    """
    rebuilt: list[Rebuilt] = []
    left_out: Counter = Counter()
    for case in cases:
        mode, note = note_of(case.record)
        if mode == "unreadable":
            left_out["unreadable note"] += 1
            continue
        if source == "live" and mode == "on":
            left_out["posted by P2"] += 1
            continue
        if source == "notes" and note is None:
            continue
        try:
            grid = grid_for(case)
            mix = live_mixture(case, grid) if source == "live" else note_mixture(note, grid)
            masses = {floor: mass_at(submitted(mix, grid, floor, TAIL_FLOOR), case.bucket) for floor in FLOORS}
        except Unreadable:
            left_out["not rebuilt"] += 1
            continue
        rebuilt.append(Rebuilt(case, grid, tuple(mix), masses))
    return rebuilt, left_out


def _floor_row(name: str, rebuilt: Sequence[Rebuilt], left_out: Counter, *, decides: bool, seed: int,
               draws: int) -> Row:
    comparisons = []
    for floor, label in ((0.01, "1% against 5%"), (0.02, "2% against 5%")):
        scored = tuple(
            Scored(r.case.question_id, r.case.unit, paired_gain(r.masses[floor], r.masses[DEFAULT_FLOOR]),
                   r.masses[floor], r.masses[DEFAULT_FLOOR])
            for r in rebuilt
        )
        comparisons.append(Comparison(label, scored, summarize(scored, seed=seed, draws=draws)))
    if not rebuilt:
        verdict = "NO DATA: 5% stays" if decides else "NO DATA"
    else:
        sums = {0.01: comparisons[0].summary.total, 0.02: comparisons[1].summary.total, 0.05: 0.0}
        chosen = _percent(pick_floor(sums))
        if decides:
            verdict = f"{chosen}. Sums of gains against 5%: 1% {sums[0.01]:+.2f}, 2% {sums[0.02]:+.2f}, 5% +0.00"
        else:
            verdict = f"FOR INFORMATION (by R1's rule it would pick {chosen})"
    return _row(name, [r.case for r in rebuilt], left_out, comparisons, verdict,
                RULES["R1"] if decides else RULES["info"])


def _tail_row(name: str, rebuilt: Sequence[Rebuilt], *, decides: bool, seed: int, draws: int) -> Row:
    cases: list[Case] = []
    left_out: Counter = Counter()
    scored = []
    for r in rebuilt:
        if not r.case.open_bound:
            continue
        try:
            least = mass_at(submitted(r.mix, r.grid, DEFAULT_FLOOR, SITE_LEAST_TAIL), r.case.bucket)
        except Unreadable:
            left_out["not rebuilt"] += 1
            continue
        tail = r.masses[DEFAULT_FLOOR]
        cases.append(r.case)
        scored.append(Scored(r.case.question_id, r.case.unit, paired_gain(tail, least), tail, least))
    label = f"tail floor {_percent(TAIL_FLOOR)} against {_percent(SITE_LEAST_TAIL)}, at the 5% even floor"
    comparison = Comparison(label, tuple(scored), summarize(scored, seed=seed, draws=draws))
    verdict = tail_verdict(comparison.summary)
    if not decides and verdict != "NO DATA":
        verdict = f"FOR INFORMATION (by R3's rule it would read {verdict})"
    return _row(name, cases, left_out, [comparison], verdict, RULES["R3"] if decides else RULES["info"])


def _shadow_row(name: str, cases: Sequence[Case], question_type: str, rule: str, *, seed: int, draws: int) -> Row:
    used_cases: list[Case] = []
    left_out: Counter = Counter()
    scored = []
    for case in cases:
        if case.type != question_type:
            continue
        mode, note = note_of(case.record)
        if mode == "unreadable":
            left_out["unreadable note"] += 1
            continue
        if mode != "shadow":
            continue
        used = note.get("used")
        if not isinstance(used, bool):
            left_out["unreadable note"] += 1
            continue
        if used is False and note.get("cdf") is None:
            # Skipped (late, or no room): it would have sent the live forecast.
            p = case.p_posted
            scored.append(Scored(case.question_id, case.unit, 0.0, p, p))
        else:
            # The would-be CDF whenever the note holds one: P2's own when every member was used, else P2's members
            # beside the live ones (P2 design, section 8).
            try:
                cdf = read_cdf(note.get("cdf"), len(case.posted))
            except Unreadable:
                left_out["unreadable note"] += 1
                continue
            p_new = mass_at(cdf, case.bucket)
            scored.append(Scored(case.question_id, case.unit, paired_gain(p_new, case.p_posted), p_new, case.p_posted))
        used_cases.append(case)
    comparison = Comparison("P2 against the live CDF", tuple(scored), summarize(scored, seed=seed, draws=draws))
    return _row(name, used_cases, left_out, [comparison], not_negative(comparison.summary), rule)


def build_rows(cases: Sequence[Case], *, seed: int, draws: int) -> list[Row]:
    by_type = {t: [c for c in cases if c.type == t] for t in SCORED_TYPES}
    options = {"seed": seed, "draws": draws}
    shadow_n = _shadow_row("R2", cases, "numeric", RULES["R2"], **options)
    shadow_d = _shadow_row("R4", cases, "discrete", RULES["R4"], **options)
    if not floors_available():
        def missing(name: str, rule: str) -> Row:
            return _row(name, [], Counter(), [], NOT_AVAILABLE, rule)

        return [
            missing("R1", RULES["R1"]),
            missing("R1 discrete", RULES["info"]),
            missing("R1b", RULES["info"]),
            missing("R1b discrete", RULES["info"]),
            shadow_n,
            missing("R3", RULES["R3"]),
            missing("R3b", RULES["info"]),
            shadow_d,
        ]
    live_n, live_left_n = rebuild(by_type["numeric"], "live")
    live_d, live_left_d = rebuild(by_type["discrete"], "live")
    note_n, note_left_n = rebuild(by_type["numeric"], "notes")
    note_d, note_left_d = rebuild(by_type["discrete"], "notes")
    return [
        _floor_row("R1", live_n, live_left_n, decides=True, **options),
        _floor_row("R1 discrete", live_d, live_left_d, decides=False, **options),
        _floor_row("R1b", note_n, note_left_n, decides=False, **options),
        _floor_row("R1b discrete", note_d, note_left_d, decides=False, **options),
        shadow_n,
        _tail_row("R3", live_n + live_d, decides=True, **options),
        _tail_row("R3b", note_n + note_d, decides=False, **options),
        shadow_d,
    ]


# ---------------------------------------------------------------- the replay


LEFT_OUT_ORDER = (
    "not resolved",
    "annulled or ambiguous",
    "test area",
    "no forecast at the close",
    "not revealed",
    "unreadable",
)


@dataclass(frozen=True)
class Report:
    seed: int
    draws: int
    ledger_questions: int
    resolved: int
    with_forecast: int
    left_out: Mapping[str, int]
    by_type: Mapping[str, int]
    unreadable_lines: int
    rows: tuple[Row, ...]


def replay(
    ledger_lines: Sequence[tuple[int, Any]],
    resolutions: Resolutions,
    *,
    seed: int = SEED,
    draws: int = DRAWS,
    unreadable_lines: int = 0,
) -> Report:
    """Every row, from ledger lines and the resolutions already checked. Reads no file and makes no request."""
    wanted = frozenset(resolutions.resolved)
    read = read_ledger(ledger_lines, wanted)
    left_out: Counter = Counter({reason: 0 for reason in LEFT_OUT_ORDER})
    by_type: Counter = Counter()
    cases: list[Case] = []
    resolved = 0
    for question_id in sorted(read.seen):
        if question_id in resolutions.cancelled:
            left_out["annulled or ambiguous"] += 1
            continue
        if question_id not in wanted:
            left_out["not resolved"] += 1
            continue
        resolved += 1
        if question_id in read.test_area:
            left_out["test area"] += 1
            continue
        resolution = resolutions.resolved[question_id]
        chosen = forecast_at_close(read.forecasts.get(question_id, []), resolution.close)
        if chosen is None:
            left_out["no forecast at the close"] += 1
            continue
        if chosen.record is None:
            left_out["not revealed"] += 1
            continue
        try:
            case = make_case(resolution, chosen.record)
        except Unreadable:
            left_out["unreadable"] += 1
            continue
        cases.append(case)
        by_type[case.type if case.type in SCORED_TYPES else "other"] += 1
    rows = build_rows(cases, seed=seed, draws=draws)
    return Report(seed, draws, len(read.seen), resolved, len(cases), dict(left_out), dict(by_type),
                  unreadable_lines, tuple(rows))


def _points(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def render(report: Report) -> str:
    """The report as printed: ids, counts and numbers only, never question text."""
    lines = [
        f"F1 replay (gate 2). Every number below is calculated (c) from the inputs. Seed {report.seed}, "
        f"{report.draws:,} draws, 95% intervals, groups drawn whole.",
        f"Questions in the ledger: {report.ledger_questions}. Resolved: {report.resolved}, of which "
        f"{report.with_forecast} with a forecast at the close.",
        "Left out: " + ", ".join(f"{report.left_out.get(reason, 0)} {reason}" for reason in LEFT_OUT_ORDER)
        + f". Unreadable ledger lines: {report.unreadable_lines}.",
        "With a forecast, by type: "
        + ", ".join(f"{name} {report.by_type.get(name, 0)}" for name in ("numeric", "discrete", "other"))
        + ".",
    ]
    for row in report.rows:
        left = "; ".join(f"{count} {reason}" for reason, count in row.left_out)
        lines.append("")
        lines.append(
            f"{row.name}, {row.title}: {row.questions} questions in {row.units} units"
            + (f"; left out: {left}" if left else "")
        )
        for comparison in row.comparisons:
            s = comparison.summary
            if s.questions == 0:
                lines.append(f"  {comparison.label}: no questions")
                continue
            lines.append(
                f"  {comparison.label}: {s.questions} questions in {s.units} units, sum {_points(s.total)}, "
                f"mean {_points(s.mean)}, 95% interval [{_points(s.low)}, {_points(s.high)}], "
                f"share of draws above 0 {s.above:.3f}"
            )
        lines.append(f"  Verdict: {row.verdict}")
        lines.append(f'  Rule (paraphrased): "{row.rule}"')
        lines.append(f"  Reading (e): {row.reading}")
    return "\n".join(lines)


def details_lines(report: Report) -> list[dict[str, Any]]:
    """One line a question and comparison: the row, the question id, the gain and the two masses."""
    out = []
    for row in report.rows:
        for comparison in row.comparisons:
            for s in sorted(comparison.scored, key=lambda item: item.question_id):
                out.append({
                    "row": row.name,
                    "comparison": comparison.label,
                    "question_id": s.question_id,
                    "gain": s.gain,
                    "p_new": s.p_new,
                    "p_old": s.p_old,
                })
    return out


# ---------------------------------------------------------------- fetch


def _learning_loop() -> Any:
    """scripts/learning_loop.py, for fetch only, imported so that it never reads .env."""
    if "learning_loop" in sys.modules:
        return sys.modules["learning_loop"]
    # main.py (which the learning loop imports) reads .env unless told not to,
    # and litellm downloads its price list unless told not to.
    os.environ["GLASS_EARTH_SKIP_DOTENV"] = "1"
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import learning_loop  # noqa: PLC0415

    return learning_loop


def posts_to_ask(lines: Iterable[tuple[int, Any]]) -> dict[int, set[int]]:
    """Each post in the ledger with our question ids in it, from three public fields: question_id, post_id, url."""
    found: dict[int, set[int]] = {}
    for _, line in lines:
        if not isinstance(line, Mapping):
            continue
        question_id = line.get("question_id")
        if not _is_int(question_id):
            continue
        post_id = line.get("post_id")
        if not _is_int(post_id):
            match = re.search(r"/questions/(\d+)", str(line.get("url") or ""))
            post_id = int(match.group(1)) if match else None
        if post_id is None:
            continue
        found.setdefault(post_id, set()).add(question_id)
    return found


def _either(question: Mapping[str, Any], scaling: Mapping[str, Any], key: str) -> Any:
    value = question.get(key)
    return value if value is not None else scaling.get(key)


def resolution_line(post: Mapping[str, Any], question: Mapping[str, Any], fetched_at: datetime) -> dict[str, Any]:
    """One question's line in the resolutions file. No question text: ids, status, times and scaling only."""
    scaling = question.get("scaling") if isinstance(question.get("scaling"), Mapping) else {}
    return {
        "question_id": question.get("id"),
        "post_id": post.get("id"),
        "type": question.get("type"),
        "status": question.get("status"),
        "resolution": question.get("resolution"),
        "actual_resolve_time": question.get("actual_resolve_time"),
        "actual_close_time": question.get("actual_close_time"),
        "scheduled_close_time": question.get("scheduled_close_time"),
        "range_min": scaling.get("range_min"),
        "range_max": scaling.get("range_max"),
        "zero_point": scaling.get("zero_point"),
        "inbound_outcome_count": scaling.get("inbound_outcome_count"),
        "open_lower_bound": _either(question, scaling, "open_lower_bound"),
        "open_upper_bound": _either(question, scaling, "open_upper_bound"),
        "group_post": post.get("id") if isinstance(post.get("group_of_questions"), Mapping) else None,
        "fetched_at_utc": utc_text(fetched_at),
    }


def fetch(
    ledger_path: Path,
    out_path: Path,
    *,
    reader: Any = None,
    now: Callable[[], datetime] | None = None,
    pause: Callable[[float], None] = time.sleep,
) -> int:
    _check_new_file_outside(out_path, "--out")
    if not ledger_path.is_file():
        raise Refused(f"F1 refused: the ledger {ledger_path} is not a file.")
    loop = _learning_loop()
    if reader is None:
        token = os.getenv("METACULUS_TOKEN", "").strip()
        if not token:
            raise Refused("F1 refused: METACULUS_TOKEN is not set, so Metaculus cannot be asked anything.")
        reader = loop.MetaculusReader(token, pause=pause)
    lines, _ = read_json_lines(ledger_path)
    posts = posts_to_ask(lines)
    clock = now or (lambda: datetime.now(timezone.utc))
    written: list[dict[str, Any]] = []
    asked = 0
    stopped = None
    for post_id in sorted(posts):
        try:
            post = reader.get_json(f"/posts/{post_id}/")
        except loop.FetchStopped as error:
            stopped = error
            break
        asked += 1
        if not isinstance(post, Mapping):
            continue  # not found
        fetched_at = clock()
        for question in loop.questions_in_post(post):
            question_id = question.get("id")
            if _is_int(question_id) and question_id in posts[post_id]:
                written.append(resolution_line(post, question, fetched_at))
    temporary = out_path.with_name(out_path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as file:
        for line in written:
            file.write(json.dumps(line, ensure_ascii=True) + "\n")
    os.replace(temporary, out_path)
    print(
        f"F1 fetch: {asked} of {len(posts)} posts read in {getattr(reader, 'requests_made', asked)} requests; "
        f"{len(written)} question lines written to {out_path}."
    )
    if stopped is not None:
        print(
            f"Stopped early: {getattr(stopped, 'reason', type(stopped).__name__)}. Nothing was retried; "
            f"{len(posts) - asked} posts were not asked."
        )
        return EXIT_STOPPED
    return EXIT_DONE


# ---------------------------------------------------------------- score and the command line


def score(ledger_path: Path, resolutions_path: Path, *, seed: int, draws: int, details_path: Path | None) -> int:
    if draws < MIN_DRAWS:
        raise Refused(f"F1 refused: --draws must be at least {MIN_DRAWS}.")
    if details_path is not None:
        _check_new_file_outside(details_path, "--details")
    for path, what in ((resolutions_path, "resolutions file"), (ledger_path, "ledger")):
        if not path.is_file():
            raise Refused(f"F1 refused: the {what} {path} is not a file.")
    # The resolutions first: nothing of the ledger is read until every resolved line has passed.
    resolution_lines, bad = read_json_lines(resolutions_path)
    if bad:
        raise Refused(f"F1 refused: line {bad[0]} of the resolutions file is not JSON.")
    resolutions = read_resolutions(resolution_lines)
    ledger_lines, unreadable = read_json_lines(ledger_path)
    report = replay(ledger_lines, resolutions, seed=seed, draws=draws, unreadable_lines=len(unreadable))
    print(render(report))
    if details_path is not None:
        with open(details_path, "w", encoding="utf-8", newline="\n") as file:
            for line in details_lines(report):
                file.write(json.dumps(line, ensure_ascii=True) + "\n")
    return EXIT_DONE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f1_replay.py",
        description="F1: the replay of gate 2 (N1, N2, N4) on resolved questions only.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="ask Metaculus about each post in the ledger (needs the owner's yes)")
    fetch_parser.add_argument("--ledger", required=True, type=Path)
    fetch_parser.add_argument("--out", required=True, type=Path)
    score_parser = commands.add_parser("score", help="score the rows; no network request")
    score_parser.add_argument("--ledger", required=True, type=Path)
    score_parser.add_argument("--resolutions", required=True, type=Path)
    score_parser.add_argument("--seed", type=int, default=SEED)
    score_parser.add_argument("--draws", type=int, default=DRAWS)
    score_parser.add_argument("--details", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as error:  # argparse: 2 for wrong arguments, 0 for --help
        return error.code if isinstance(error.code, int) else EXIT_REFUSED
    try:
        if args.command == "fetch":
            return fetch(args.ledger, args.out)
        return score(args.ledger, args.resolutions, seed=args.seed, draws=args.draws, details_path=args.details)
    except Refused as error:
        print(str(error), file=sys.stderr)
        return EXIT_REFUSED
    except OSError as error:
        print(f"F1 refused: a file could not be read or written ({type(error).__name__}).", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
