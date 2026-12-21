"""
F1, the gate 2 replay (scripts/f1_replay.py), on made-up numbers only.

Every ledger line, resolution and forecast here is built in this file and is
SYNTHETIC: the question ids (990001 on) and posts (991001 on) are invented,
and the links point at example.invalid. No test reads a file under forecasts/,
asks Metaculus anything or calls a model. Most rows that rebuild forecasts
run on a made-up stand-in for numeric.to_submission_p2 (StandIn), whose
numbers can be checked by hand; RealFloorTests run on the real one, which
takes the even_floor and tail_floor settings since part 1 of P2.
"""

from __future__ import annotations

import contextlib
import faulthandler
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import textwrap
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from support import FAKE_TOKEN, REPO, OfflineTestCase  # noqa: I001  (blocks the network first)

import requests

import numeric

SPEC = importlib.util.spec_from_file_location("f1_replay", REPO / "scripts" / "f1_replay.py")
f1 = importlib.util.module_from_spec(SPEC)
sys.modules["f1_replay"] = f1
SPEC.loader.exec_module(f1)

FIXTURES = REPO / "tests" / "fixtures" / "f1"
LEDGER_FIXTURE = FIXTURES / "ledger_made_up.jsonl"
RESOLUTIONS_FIXTURE = FIXTURES / "resolutions_made_up.jsonl"


def setUpModule() -> None:
    faulthandler.dump_traceback_later(120, exit=True)


def tearDownModule() -> None:
    faulthandler.cancel_dump_traceback_later()


# ---------------------------------------------------------------- made-up data

SYNTHETIC = "SYNTHETIC: made-up numbers for the F1 tests"
FETCHED = "2026-12-01T00:00:00Z"
CLOSE = "2026-11-15T00:00:00Z"
RESOLVED = "2026-11-20T00:00:00Z"
BEFORE = "2026-11-10T00:00:00Z"
AFTER = "2026-11-16T00:00:00Z"
# Two made-up members' stated percentiles on a range of 0 to 100.
A = {1: 20, 5: 30, 10: 40, 20: 44, 35: 47, 50: 50, 65: 53, 80: 56, 90: 60, 95: 70, 99: 80}
B = {1: 22, 5: 32, 10: 42, 20: 46, 35: 48, 50: 51, 65: 54, 80: 57, 90: 62, 95: 72, 99: 82}
# And on a discrete question of 11 outcomes, 0 to 10.
DISCRETE_A = {10: 1, 20: 2, 40: 3, 60: 4, 80: 5, 90: 6}
DISCRETE_B = {10: 2, 20: 3, 40: 4, 60: 5, 80: 6, 90: 8}
PUBLIC_RESOLUTION_FIELDS = {
    "question_id", "post_id", "type", "status", "resolution", "actual_resolve_time", "actual_close_time",
    "scheduled_close_time", "range_min", "range_max", "zero_point", "inbound_outcome_count", "open_lower_bound",
    "open_upper_bound", "group_post", "fetched_at_utc",
}


def url(post_id: int) -> str:
    return f"https://example.invalid/questions/{post_id}/"


def even_cdf(points: int, below: float, above: float, lump: tuple[int, ...] = (), share: float = 0.0) -> list[float]:
    """A made-up CDF: below and above beyond the bounds, the rest even over the buckets, share of it moved into lump."""
    buckets = points - 1
    masses = [(1.0 - below - above - share) / buckets] * buckets
    for bucket in lump:
        masses[bucket - 1] += share / len(lump)
    cdf = [below]
    for mass in masses:
        cdf.append(cdf[-1] + mass)
    return [round(value, 12) for value in cdf]


def member(name: str, stated: dict[int, float]) -> dict[str, Any]:
    """A live member as main.py records it: its stated percentiles as fractions (ledger.forecast_as_json)."""
    return {
        "model": name,
        "forecast": {"percentiles": [{"percentile": p / 100, "value": float(v)} for p, v in sorted(stated.items())]},
        "forecast_readable": SYNTHETIC,
    }


def note_member(name: str, stated: dict[int, float] | None = None, *, pmf: list[float] | None = None,
                below: float | None = None, above: float | None = None, result: str = "used") -> dict[str, Any]:
    return {
        "member": name,
        "stated": None if stated is None else [[p, float(v)] for p, v in sorted(stated.items())],
        "pmf": pmf,
        "below": below,
        "above": above,
        "asked_again": False,
        "first_problem": None,
        "result": result,
        "reason": None,
    }


def note(cdf: list[float] | None = None, *, mode: str = "shadow", used: bool = True, answer: str = "percentiles",
         members: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """P2's note in a record (part 2's shape): the shadow mode keeps the CDF it would have sent."""
    out = {
        "version": 1,
        "mode": mode,
        "even_floor": 0.05,
        "answer": answer,
        "used": used,
        "members": members if members is not None else [note_member("made-up/model-1", A),
                                                        note_member("made-up/model-2", B)],
    }
    if mode == "shadow":
        out["cdf"] = cdf
    return out


def record(question_id: int, post_id: int, *, kind: str = "numeric", cdf: list[float] | None = None,
           members: list[dict[str, Any]] | None = None, p2: dict[str, Any] | None = None, recorded: str = BEFORE,
           run_mode: str = "tournament", final: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "ledger_version": 2,
        "recorded_at_utc": recorded,
        "question_id": question_id,
        "post_id": post_id,
        "url": url(post_id),
        "type": kind,
        "run_mode": run_mode,
        "final_forecast": final if final is not None else {"continuous_cdf": cdf},
        "model_forecasts": members if members is not None else [],
        "synthetic": SYNTHETIC,
    }
    if p2 is not None:
        out["p2"] = p2
    return out


def sealed_lines(rec: dict[str, Any], *, revealed: bool = True) -> list[dict[str, Any]]:
    """A sealed line and, unless still sealed, its reveal line. F1 never checks a seal, so these are made up."""
    seal = f"made-up-seal-{rec['question_id']}-{rec['recorded_at_utc']}"
    lines = [{
        "ledger_version": 2,
        "sealed": True,
        "question_id": rec["question_id"],
        "url": rec["url"],
        "recorded_at_utc": rec["recorded_at_utc"],
        "seal_sha256": seal,
        "synthetic": SYNTHETIC,
    }]
    if revealed:
        lines.append({
            "revealed": True,
            "seal_sha256": seal,
            "revealed_at_utc": RESOLVED,
            "salt": SYNTHETIC,
            "record": rec,
            "synthetic": SYNTHETIC,
        })
    return lines


def resolution(question_id: int, post_id: int, *, kind: str = "numeric", status: str = "resolved",
               outcome: str | None = "50", resolved: str | None = RESOLVED, close: str | None = CLOSE,
               range_min: float | None = 0.0, range_max: float | None = 100.0, zero_point: float | None = None,
               inbound: int | None = None, open_lower: bool | None = True, open_upper: bool | None = True,
               group_post: int | None = None, fetched: str = FETCHED) -> dict[str, Any]:
    """A line as fetch writes it."""
    return {
        "question_id": question_id,
        "post_id": post_id,
        "type": kind,
        "status": status,
        "resolution": outcome if status == "resolved" else None,
        "actual_resolve_time": resolved if status == "resolved" else None,
        "actual_close_time": close,
        "scheduled_close_time": close,
        "range_min": range_min,
        "range_max": range_max,
        "zero_point": zero_point,
        "inbound_outcome_count": inbound,
        "open_lower_bound": open_lower,
        "open_upper_bound": open_upper,
        "group_post": group_post,
        "fetched_at_utc": fetched,
        "synthetic": SYNTHETIC,
    }


def live_members(*stated: dict[int, float]) -> list[dict[str, Any]]:
    return [member(f"made-up/model-{n}", s) for n, s in enumerate(stated or (A, B), start=1)]


def numeric_question(question_id: int, post_id: int, outcome: str, *, p2: dict[str, Any] | None = None,
                     open_lower: bool = True, open_upper: bool = True, group_post: int | None = None,
                     recorded: str = BEFORE, run_mode: str = "tournament",
                     posted: list[float] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A made-up numeric question on 0 to 100: its sealed and reveal lines, and its resolutions line."""
    posted = posted or even_cdf(201, 0.05 if open_lower else 0.0, 0.05 if open_upper else 0.0)
    rec = record(question_id, post_id, cdf=posted, members=live_members(), p2=p2, recorded=recorded, run_mode=run_mode)
    line = resolution(question_id, post_id, outcome=outcome, open_lower=open_lower, open_upper=open_upper,
                      group_post=group_post)
    return sealed_lines(rec), line


def discrete_question(question_id: int, post_id: int, outcome: str, *, p2: dict[str, Any] | None = None,
                      posted: list[float] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A made-up discrete question: outcomes 0 to 10 (range -0.5 to 10.5), closed below, open above."""
    posted = posted or even_cdf(12, 0.0, 0.05)
    rec = record(question_id, post_id, kind="discrete", cdf=posted, members=live_members(DISCRETE_A, DISCRETE_B),
                 p2=p2)
    line = resolution(question_id, post_id, kind="discrete", outcome=outcome, range_min=-0.5, range_max=10.5,
                      inbound=11, open_lower=False, open_upper=True)
    return sealed_lines(rec), line


def gather(*questions: tuple[list[dict[str, Any]], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ledger: list[dict[str, Any]] = []
    resolutions: list[dict[str, Any]] = []
    for lines, line in questions:
        ledger += lines
        resolutions.append(line)
    return ledger, resolutions


DISCRETE_PMF = [0.05, 0.1, 0.2, 0.25, 0.15, 0.1, 0.05, 0.03, 0.02, 0.01, 0.01]


def made_up_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The made-up ledger and resolutions kept in tests/fixtures/f1 (a test keeps the files in step with this)."""
    peak = even_cdf(201, 0.02, 0.02, lump=(99, 100, 101), share=0.3)
    ledger, resolutions = gather(
        # One group post of two questions, both with a shadow note.
        numeric_question(990001, 991001, "50", p2=note(peak), group_post=991001),
        numeric_question(990002, 991001, "above_upper_bound", p2=note(peak, used=False), group_post=991001),
        # A discrete question whose shadow note holds a probability for each outcome.
        discrete_question(990004, 991004, "3", p2=note(
            even_cdf(12, 0.0, 0.02, lump=(4,), share=0.5), answer="pmf",
            members=[note_member("made-up/model-1", pmf=DISCRETE_PMF[:-1] + [0.0], above=0.02),
                     note_member("made-up/model-2", pmf=DISCRETE_PMF, above=0.0)])),
        numeric_question(990005, 991005, "50"),
        numeric_question(990006, 991006, "annulled"),
        numeric_question(990008, 991008, "50", run_mode="test_questions"),
        numeric_question(990011, 991011, "60", p2=note(mode="on")),
        numeric_question(990012, 991012, "50", recorded=AFTER),
    )
    # A closed question, in an older full line, resolved at its lower bound.
    closed = record(990003, 991003, cdf=even_cdf(201, 0.0, 0.0), members=live_members())
    ledger.append(closed)
    resolutions.append(resolution(990003, 991003, outcome="0", open_lower=False, open_upper=False))
    # Still sealed at the close.
    ledger += sealed_lines(record(990007, 991007, cdf=even_cdf(201, 0.05, 0.05)), revealed=False)
    resolutions.append(resolution(990007, 991007))
    # Three forecasts: two before the close and one after it.
    for recorded, bucket in (("2026-11-01T00:00:00Z", 10), ("2026-11-12T00:00:00Z", 100), (AFTER, 150)):
        rec = record(990009, 991009, cdf=even_cdf(201, 0.05, 0.05), members=live_members(), recorded=recorded,
                     p2=note(even_cdf(201, 0.02, 0.02, lump=(bucket,), share=0.2)))
        ledger += sealed_lines(rec)
    resolutions.append(resolution(990009, 991009, outcome="50"))
    # A binary question: resolved, but not one F1 scores.
    ledger += sealed_lines(record(990010, 991010, kind="binary", final={"probability_yes": 0.7}))
    resolutions.append(resolution(990010, 991010, kind="binary", outcome="yes", range_min=None, range_max=None,
                                  open_lower=None, open_upper=None))
    # A forecast that cannot be read: 100 points on a grid of 201.
    ledger += sealed_lines(record(990013, 991013, cdf=even_cdf(100, 0.05, 0.05)))
    resolutions.append(resolution(990013, 991013))
    # Not resolved yet, and annulled.
    resolutions = [line for line in resolutions if line["question_id"] not in (990005, 990006)]
    resolutions.append(resolution(990005, 991005, status="open"))
    resolutions.append(resolution(990006, 991006, outcome="annulled"))
    return ledger, resolutions


def jsonl(lines: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(line) + "\n" for line in lines)


def write_lines(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.write_text(jsonl(lines), encoding="utf-8")
    return path


class StandIn:
    """
    Made up for these tests, so that a row's numbers can be checked by hand:
    at least the tail floor beyond each open bound, and an even share of the
    rest spread over the range. The real numeric.to_submission_p2 takes the
    same keywords (RealFloorTests).
    """

    def __init__(self) -> None:
        self.calls: list[tuple[float, float]] = []

    def __call__(self, cdf: list[float], grid: numeric.Grid, *, even_floor: float = 0.05,
                 tail_floor: float = numeric.TAIL_FLOOR) -> list[float]:
        self.calls.append((even_floor, tail_floor))
        bounds = grid.bounds
        start, end = cdf[0], cdf[-1]
        below = max(start, tail_floor) if bounds.open_lower else 0.0
        above = max(1.0 - end, tail_floor) if bounds.open_upper else 0.0
        inside = 1.0 - below - above
        last = len(cdf) - 1
        return [below + inside * ((1 - even_floor) * (h - start) / (end - start) + even_floor * i / last)
                for i, h in enumerate(cdf)]


def parsed(lines: list[dict[str, Any]]) -> list[tuple[int, Any]]:
    return [(number, json.loads(json.dumps(line))) for number, line in enumerate(lines, start=1)]


def replay(ledger: list[dict[str, Any]], resolutions: list[dict[str, Any]], *, draws: int = 40,
           submission: Any = None) -> Any:
    """f1.replay on made-up lines, with the stand-in for numeric.to_submission_p2 unless another is given."""
    with mock.patch.object(numeric, "to_submission_p2", submission or StandIn()):
        return f1.replay(parsed(ledger), f1.read_resolutions(parsed(resolutions)), seed=f1.SEED, draws=draws)


def row(report: Any, name: str) -> Any:
    return next(r for r in report.rows if r.name == name)


def scored(report: Any, name: str, comparison: int = 0) -> dict[int, Any]:
    return {s.question_id: s for s in row(report, name).comparisons[comparison].scored}


class Watched(dict):
    """A dict that notes each key read from it, to prove what F1 reads."""

    reads: list[tuple[Any, Any]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.owner: Any = None

    def _note(self, key: Any) -> None:
        Watched.reads.append((self.owner, key))

    def __getitem__(self, key: Any) -> Any:
        self._note(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._note(key)
        return super().get(key, default)

    def __contains__(self, key: Any) -> bool:
        self._note(key)
        return super().__contains__(key)

    def __iter__(self) -> Any:
        self._note("*")
        return super().__iter__()

    def keys(self) -> Any:
        self._note("*")
        return super().keys()

    def values(self) -> Any:
        self._note("*")
        return super().values()

    def items(self) -> Any:
        self._note("*")
        return super().items()


def _own(value: Any, owner: Any) -> None:
    if isinstance(value, Watched):
        value.owner = owner
        for item in dict.values(value):
            _own(item, owner)
    elif isinstance(value, list):
        for item in value:
            _own(item, owner)


def owner_of(line: dict[str, Any]) -> Any:
    if line.get("revealed") is True:
        return line["record"]["question_id"]
    return line.get("question_id", "no question")


def watched(lines: list[dict[str, Any]]) -> list[tuple[int, Any]]:
    """The lines as F1 would parse them, every dict in them Watched and owned by its line's question."""
    out = []
    for number, line in enumerate(lines, start=1):
        value = json.loads(json.dumps(line), object_hook=Watched)
        _own(value, owner_of(line))
        out.append((number, value))
    Watched.reads.clear()
    return out


def keys_read(owner: Any) -> set[Any]:
    return {key for who, key in Watched.reads if who == owner}


def response(status: int, payload: Any = None) -> requests.Response:
    made = requests.Response()
    made.status_code = status
    made._content = json.dumps(payload).encode("utf-8") if payload is not None else b""
    made.encoding = "utf-8"
    return made


# ---------------------------------------------------------------- the score on one question


class ScoreTests(OfflineTestCase):
    def test_the_paired_gain_is_fifty_times_the_log_ratio_at_the_outcome(self) -> None:
        self.assertAlmostEqual(f1.paired_gain(0.2, 0.1), 50 * math.log(2))
        self.assertAlmostEqual(f1.paired_gain(0.1, 0.2), -50 * math.log(2))
        self.assertAlmostEqual(f1.paired_gain(math.e * 0.01, 0.01), 50.0)
        self.assertEqual(f1.paired_gain(0.3, 0.3), 0.0)
        self.assertEqual(f1.K, 0.5)
        # On a made-up question: the note's mass and the posted mass in the outcome's bucket (100 for 50 on 0 to 100).
        posted = even_cdf(201, 0.05, 0.05)
        shadow = even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3)
        report = replay(*gather(numeric_question(990101, 991101, "50", p2=note(shadow), posted=posted)))
        item = scored(report, "R2")[990101]
        self.assertAlmostEqual(item.p_old, posted[100] - posted[99])
        self.assertAlmostEqual(item.p_new, shadow[100] - shadow[99])
        self.assertAlmostEqual(item.gain, 50 * math.log(item.p_new / item.p_old))

    def test_a_mass_of_zero_is_floored_at_1e_12(self) -> None:
        self.assertAlmostEqual(f1.paired_gain(0.0, 0.01), 50 * (math.log(1e-12) - math.log(0.01)))
        self.assertAlmostEqual(f1.paired_gain(-1e-15, 0.01), 50 * (math.log(1e-12) - math.log(0.01)))
        self.assertEqual(f1.paired_gain(0.0, 0.0), 0.0)
        # A note with nothing above an open upper bound, on a question that resolved above it.
        shadow = even_cdf(201, 0.05, 0.0)
        report = replay(*gather(numeric_question(990102, 991102, "above_upper_bound", p2=note(shadow))))
        item = scored(report, "R2")[990102]
        self.assertAlmostEqual(item.p_new, 0.0, places=12)
        self.assertAlmostEqual(item.gain, 50 * (math.log(1e-12) - math.log(0.05)))

    def test_the_outcome_bucket_matches_the_learning_loop_and_numeric(self) -> None:
        loop = f1._learning_loop()
        cases = (
            ({"range_min": 0.0, "range_max": 100.0, "zero_point": None}, "numeric", None,
             ("0", "0.2", "0.5", "37.3", "50", "99.9", "100", "-3", "250", "below_lower_bound", "above_upper_bound")),
            ({"range_min": 1.0, "range_max": 1000.0, "zero_point": 0.0}, "numeric", None,
             ("1", "3.7", "41", "999", "1000", "0.5", "2000")),
            ({"range_min": -0.5, "range_max": 10.5, "zero_point": None}, "discrete", 11,
             ("0", "3", "10", "-1", "11", "above_upper_bound")),
        )
        for scaling, kind, count, outcomes in cases:
            line = {**scaling, "inbound_outcome_count": count, "open_lower_bound": True, "open_upper_bound": True}
            scale = f1.scale_of(line)
            grid = numeric.Grid(numeric.Bounds(scaling["range_min"], scaling["range_max"], True, True,
                                               zero_point=scaling["zero_point"], inbound_outcome_count=count))
            cdf = even_cdf(grid.points, 0.03, 0.04, lump=(2, 5), share=0.2)
            for outcome in outcomes:
                with self.subTest(kind=kind, scaling=scaling, outcome=outcome):
                    mine = f1.bucket_index(f1.outcome_location(outcome, scale), scale.bins)
                    theirs = loop.bucket_index(loop.outcome_location(outcome, kind, scaling), scale.bins)
                    self.assertEqual(mine, theirs)
                    self.assertAlmostEqual(f1.mass_at(cdf, mine), numeric.mass_at(cdf, outcome, grid), places=12)

    def test_a_closed_and_an_open_bound_are_scored_in_the_right_bucket(self) -> None:
        # Closed: the lower bound itself is in bucket 1, and 0 is the most mass a closed bound can have beyond it.
        closed = even_cdf(201, 0.0, 0.0)
        closed_note = even_cdf(201, 0.0, 0.0, lump=(1,), share=0.5)
        # Open: below the lower bound is bucket 0, cdf[0].
        open_posted = even_cdf(201, 0.05, 0.05)
        open_note = even_cdf(201, 0.02, 0.05)
        report = replay(*gather(
            numeric_question(990111, 991111, "0", p2=note(closed_note), open_lower=False, open_upper=False,
                             posted=closed),
            numeric_question(990112, 991112, "below_lower_bound", p2=note(open_note), posted=open_posted),
        ))
        items = scored(report, "R2")
        self.assertAlmostEqual(items[990111].p_old, closed[1] - closed[0])
        self.assertAlmostEqual(items[990111].p_new, 0.5 + 0.5 / 200)
        self.assertGreater(items[990111].gain, 0)
        self.assertAlmostEqual(items[990112].p_old, 0.05)
        self.assertAlmostEqual(items[990112].p_new, 0.02)
        self.assertAlmostEqual(items[990112].gain, 50 * math.log(0.02 / 0.05))

    def test_a_discrete_question_is_scored_on_its_own_grid(self) -> None:
        posted = even_cdf(12, 0.0, 0.05)
        shadow = even_cdf(12, 0.0, 0.01, lump=(4,), share=0.5)
        report = replay(*gather(discrete_question(990121, 991121, "3", p2=note(shadow), posted=posted)))
        item = scored(report, "R4")[990121]
        # 3 on -0.5 to 10.5 with 11 outcomes is the fourth bucket (c).
        self.assertAlmostEqual(item.p_old, 0.95 / 11)
        self.assertAlmostEqual(item.p_new, 0.49 / 11 + 0.5)
        self.assertAlmostEqual(item.gain, 50 * math.log(item.p_new / item.p_old))
        self.assertEqual(row(report, "R2").questions, 0)
        # A CDF that is not on the question's grid of 12 points is unreadable.
        wrong = replay(*gather(discrete_question(990122, 991122, "3", posted=even_cdf(201, 0.0, 0.05))))
        self.assertEqual(wrong.left_out["unreadable"], 1)


# ---------------------------------------------------------------- the bootstrap


class BootstrapTests(OfflineTestCase):
    def test_a_group_is_drawn_whole(self) -> None:
        # A group of three questions that gained 1 each, and a lone question that lost 3.
        means = f1.bootstrap_means([[1.0, 1.0, 1.0], [-3.0]], seed=f1.SEED, draws=f1.DRAWS)
        self.assertEqual(set(means), {1.0, 0.0, -3.0})
        # Drawn one question at a time, the same gains give other means.
        loose = f1.bootstrap_means([[1.0], [1.0], [1.0], [-3.0]], seed=f1.SEED, draws=f1.DRAWS)
        self.assertTrue(set(loose) - {1.0, 0.0, -3.0})
        items = [f1.Scored(990131 + n, ("post", 991131), 1.0, 0.1, 0.1) for n in range(3)]
        items.append(f1.Scored(990134, ("post", 991134), -3.0, 0.1, 0.1))
        summary = f1.summarize(items, seed=f1.SEED, draws=f1.DRAWS)
        self.assertEqual((summary.questions, summary.units, summary.mean), (4, 2, 0.0))
        self.assertEqual((summary.low, summary.high), (means[100], means[3899]))
        # In a replay, the group post from the resolutions file makes the unit.
        peak = even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3)
        report = replay(*gather(
            numeric_question(990135, 991135, "50", p2=note(peak), group_post=991135),
            numeric_question(990136, 991135, "50", p2=note(peak), group_post=991135),
            numeric_question(990137, 991137, "50", p2=note(peak)),
        ))
        self.assertEqual((row(report, "R2").questions, row(report, "R2").units), (3, 2))

    def test_the_bootstrap_is_seeded_and_repeats(self) -> None:
        gains = [3.0, -1.0, 0.5, 2.0, -4.0, 1.5, 0.0, 2.5]
        items = [f1.Scored(990140 + n, ("post", 991140 + n), gain, 0.1, 0.1) for n, gain in enumerate(gains)]
        first = f1.summarize(items, seed=f1.SEED, draws=f1.DRAWS)
        again = f1.summarize(list(reversed(items)), seed=f1.SEED, draws=f1.DRAWS)
        self.assertEqual(first, again)
        other = f1.summarize(items, seed=f1.SEED + 1, draws=f1.DRAWS)
        self.assertNotEqual((first.low, first.high, first.above), (other.low, other.high, other.above))
        self.assertEqual(f1.SEED, 20261210)
        self.assertEqual(f1.DRAWS, 4000)

    def test_the_interval_is_the_101st_and_3900th_of_4000_sorted_draws(self) -> None:
        self.assertEqual(f1.interval_indices(4000), (100, 3899))
        units = [[g] for g in (3.0, -1.0, 0.5, 2.0, -4.0, 1.5)]
        means = f1.bootstrap_means(units, seed=f1.SEED, draws=4000)
        self.assertEqual(means, sorted(means))
        items = [f1.Scored(990150 + n, ("post", 991150 + n), u[0], 0.1, 0.1) for n, u in enumerate(units)]
        summary = f1.summarize(items, seed=f1.SEED, draws=4000)
        self.assertEqual((summary.low, summary.high), (means[100], means[3899]))
        self.assertEqual(summary.above, sum(1 for m in means if m > 0) / 4000)


# ---------------------------------------------------------------- the rows and their verdicts


class RowTests(OfflineTestCase):
    def test_the_floor_row_picks_the_highest_sum_and_a_tie_keeps_five_percent(self) -> None:
        cases = (
            ({0.01: 3.0, 0.02: 2.0, 0.05: 0.0}, 0.01),
            ({0.01: 1.0, 0.02: 2.0, 0.05: 0.0}, 0.02),
            ({0.01: -1.0, 0.02: -0.5, 0.05: 0.0}, 0.05),
            # Within 0.05 points of the highest is a tie: with 5% it keeps 5%, 1% with 2% takes 2%.
            ({0.01: 0.04, 0.02: 0.03, 0.05: 0.0}, 0.05),
            ({0.01: 0.05, 0.02: -1.0, 0.05: 0.0}, 0.05),
            ({0.01: 1.0, 0.02: 0.97, 0.05: 0.0}, 0.02),
            ({0.01: 0.0, 0.02: 0.0, 0.05: 0.0}, 0.05),
        )
        for sums, chosen in cases:
            with self.subTest(sums=sums):
                self.assertEqual(f1.pick_floor(sums), chosen)
        # In a replay: beyond the bound every floor gives the same mass, so the sums tie at 0 and 5% stays.
        report = replay(*gather(numeric_question(990201, 991201, "above_upper_bound")))
        self.assertTrue(row(report, "R1").verdict.startswith("5%. Sums of gains against 5%: 1% +0.00, 2% +0.00"))

    def test_the_floor_row_can_end_at_one_two_or_five_percent(self) -> None:
        # The members' mixture peaks near 50: there a smaller even floor leaves more mass, near 90 and 99 less.
        one = replay(*gather(*(numeric_question(990210 + n, 991210 + n, "50") for n in range(2))))
        five = replay(*gather(numeric_question(990220, 991220, "99")))
        two = replay(*gather(
            *(numeric_question(990230 + n, 991230 + n, "50") for n in range(24)),
            numeric_question(990260, 991260, "90"),
        ))
        for report, chosen in ((one, "1%"), (two, "2%"), (five, "5%")):
            with self.subTest(chosen=chosen):
                r1 = row(report, "R1")
                sums = {0.01: r1.comparisons[0].summary.total, 0.02: r1.comparisons[1].summary.total, 0.05: 0.0}
                self.assertEqual(f1._percent(f1.pick_floor(sums)), chosen)
                self.assertTrue(r1.verdict.startswith(f"{chosen}. Sums of gains against 5%"))
                self.assertEqual(r1.rule, f1.RULES["R1"])
        self.assertEqual(row(two, "R1").questions, 25)
        # Each gain is against the 5% forecast of the same question.
        item = scored(one, "R1")[990210]
        self.assertAlmostEqual(item.gain, 50 * math.log(item.p_new / item.p_old))

    def test_the_floor_row_leaves_out_forecasts_posted_by_p2_and_rebuilds_p2_notes_for_information(self) -> None:
        report = replay(*gather(
            numeric_question(990271, 991271, "50", p2=note(mode="on")),
            numeric_question(990272, 991272, "50", p2=note(even_cdf(201, 0.02, 0.02))),
            numeric_question(990273, 991273, "50", p2=note(even_cdf(201, 0.02, 0.02), members=[
                note_member("made-up/model-1", A), note_member("made-up/model-2", B, result="fell_back")])),
        ))
        r1 = row(report, "R1")
        self.assertEqual(r1.questions, 2)
        self.assertIn(("posted by P2", 1), r1.left_out)
        r1b = row(report, "R1b")
        self.assertEqual(r1b.questions, 2)
        self.assertIn(("not rebuilt", 1), r1b.left_out)
        self.assertTrue(r1b.verdict.startswith("FOR INFORMATION"))
        self.assertEqual(r1b.rule, f1.RULES["info"])

    def test_notes_with_and_without_a_fault_in_the_answers_lines_are_read_alike(self) -> None:
        # An old note, and one for each kind of problem a used member can have had, with no line for the upper bound.
        def noted(kind: str | None) -> dict[str, Any]:
            again = {"asked_again": kind is not None, "first_problem": kind}
            return note(mode="on", members=[note_member("made-up/model-1", A, below=0.005) | again])

        old = replay(*gather(numeric_question(990281, 991281, "50", p2=noted(None))))
        for kind in f1.numeric.PROBLEM_KINDS:
            with self.subTest(kind=kind):
                new = replay(*gather(numeric_question(990281, 991281, "50", p2=noted(kind))))
                self.assertEqual(row(new, "R1b").questions, 1)
                self.assertEqual(scored(new, "R1b"), scored(old, "R1b"))

    def test_the_p2_row_passes_when_the_mean_is_not_negative_and_prints_the_interval(self) -> None:
        near = even_cdf(201, 0.02, 0.02, lump=(99, 100, 101), share=0.3)
        report = replay(*gather(
            numeric_question(990301, 991301, "50", p2=note(near)),
            numeric_question(990302, 991302, "50", p2=note(near)),
        ))
        r2 = row(report, "R2")
        self.assertEqual(r2.verdict, "PASS")
        self.assertGreater(r2.comparisons[0].summary.mean, 0)
        self.assertEqual(r2.rule, f1.RULES["R2"])
        text = f1.render(report)
        self.assertIn("P2 against the live CDF: 2 questions in 2 units, sum +", text)
        self.assertIn("95% interval [", text)
        self.assertIn(f'Rule (paraphrased): "{f1.RULES["R2"]}"', text)

    def test_the_p2_row_fails_when_the_mean_is_negative(self) -> None:
        far = even_cdf(201, 0.02, 0.02, lump=(10, 11), share=0.6)
        report = replay(*gather(numeric_question(990311, 991311, "50", p2=note(far))))
        self.assertEqual(row(report, "R2").verdict, "FAIL")
        self.assertLess(row(report, "R2").comparisons[0].summary.mean, 0)

    def test_a_note_with_used_false_and_no_cdf_counts_zero(self) -> None:
        # Skipped (late, or no room): the note keeps no CDF, and P2 on would have sent the live forecast.
        report = replay(*gather(numeric_question(990321, 991321, "50", p2=note(None, used=False))))
        item = scored(report, "R2")[990321]
        self.assertEqual(item.gain, 0.0)
        self.assertEqual(item.p_new, item.p_old)
        self.assertEqual(row(report, "R2").verdict, "PASS")

    def test_a_note_with_used_false_and_a_would_be_cdf_is_scored_by_it(self) -> None:
        # Members not all used: the note keeps P2's members beside the live ones (P2 design, section 8), and that
        # CDF, not the live one, is what P2 on would have sent.
        far = even_cdf(201, 0.02, 0.02, lump=(10, 11), share=0.6)
        report = replay(*gather(numeric_question(990322, 991322, "50", p2=note(far, used=False))))
        item = scored(report, "R2")[990322]
        self.assertLess(item.gain, 0.0)
        self.assertAlmostEqual(item.gain, f1.paired_gain(item.p_new, item.p_old), places=12)
        self.assertEqual(row(report, "R2").verdict, "FAIL")
        # A used flag that is not true or false is unreadable, as before.
        odd = replay(*gather(numeric_question(990323, 991323, "50", p2=dict(note(far), used=None))))
        self.assertEqual(row(odd, "R2").left_out, (("unreadable note", 1),))

    def test_the_tail_floor_row_compares_two_percent_with_the_sites_least(self) -> None:
        self.assertEqual((f1.TAIL_FLOOR, f1.SITE_LEAST_TAIL), (0.02, 0.001))
        stand_in = StandIn()
        # Beyond the open bound the 2% floor holds 2% where the least would leave the members' 0.5% (c).
        keep = replay(*gather(numeric_question(990401, 991401, "above_upper_bound")), submission=stand_in)
        r3 = row(keep, "R3")
        self.assertEqual(r3.verdict, "KEEP")
        self.assertAlmostEqual(scored(keep, "R3")[990401].gain, 50 * math.log(0.02 / 0.005), places=6)
        self.assertIn((0.05, 0.001), stand_in.calls)
        self.assertIn((0.05, 0.02), stand_in.calls)
        # Inside the range the 2% floors take mass from the outcome.
        alex = replay(*gather(numeric_question(990402, 991402, "50")))
        self.assertEqual(row(alex, "R3").verdict, "FOR ALEX")
        self.assertLess(row(alex, "R3").comparisons[0].summary.total, 0)
        # Only questions with an open bound count.
        closed = replay(*gather(numeric_question(990403, 991403, "50", open_lower=False, open_upper=False)))
        self.assertEqual(row(closed, "R1").questions, 1)
        self.assertEqual(row(closed, "R3").verdict, "NO DATA")

    def test_the_discrete_row_reads_discrete_questions_only(self) -> None:
        near = even_cdf(12, 0.0, 0.01, lump=(4,), share=0.5)
        far = even_cdf(12, 0.0, 0.01, lump=(10,), share=0.5)
        numeric_note = note(even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3))
        passing = replay(*gather(
            discrete_question(990501, 991501, "3", p2=note(near)),
            numeric_question(990502, 991502, "50", p2=numeric_note),
        ))
        self.assertEqual(set(scored(passing, "R4")), {990501})
        self.assertEqual(set(scored(passing, "R2")), {990502})
        self.assertEqual(row(passing, "R4").verdict, "PASS")
        self.assertEqual(row(passing, "R4").rule, f1.RULES["R4"])
        failing = replay(*gather(discrete_question(990503, 991503, "3", p2=note(far))))
        self.assertEqual(row(failing, "R4").verdict, "FAIL")
        # The rebuilt discrete line is for information only.
        self.assertTrue(row(passing, "R1 discrete").verdict.startswith("FOR INFORMATION"))
        self.assertEqual(row(passing, "R1 discrete").questions, 1)

    def test_a_row_with_no_questions_says_no_data(self) -> None:
        report = replay([], [])
        for name in ("R2", "R4", "R3"):
            self.assertEqual(row(report, name).verdict, "NO DATA")
        self.assertEqual(row(report, "R1").verdict, "NO DATA: 5% stays")
        self.assertIn("  2% against 5%: no questions", f1.render(report))

    def test_the_rebuilt_rows_say_not_available_until_numeric_takes_the_floors(self) -> None:
        def without_floors(cdf: list[float], grid: numeric.Grid) -> list[float]:
            return list(cdf)

        near = even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3)
        report = replay(*gather(numeric_question(990601, 991601, "50", p2=note(near))), submission=without_floors)
        for name in ("R1", "R1 discrete", "R1b", "R1b discrete", "R3", "R3b"):
            self.assertEqual(row(report, name).verdict, f1.NOT_AVAILABLE)
        self.assertEqual(row(report, "R2").verdict, "PASS")

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_the_rows_use_numeric_from_the_same_checkout(self) -> None:
        self.assertIs(f1.numeric, numeric)
        self.assertTrue(f1.floors_available())

    @mock.patch.object(numeric, "to_submission_p2", lambda cdf, grid: list(cdf))
    def test_floors_are_not_available_on_the_numeric_of_part_zero(self) -> None:
        self.assertFalse(f1.floors_available())

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_the_rules_quoted_are_the_ones_each_row_prints(self) -> None:
        report = replay(*made_up_fixture())
        names = [r.name for r in report.rows]
        self.assertEqual(names, ["R1", "R1 discrete", "R1b", "R1b discrete", "R2", "R3", "R3b", "R4"])
        for r in report.rows:
            expected = {"R1": "R1", "R2": "R2", "R3": "R3", "R4": "R4"}.get(r.name, "info")
            self.assertEqual(r.rule, f1.RULES[expected])

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_a_record_without_members_is_left_out_of_the_floor_row(self) -> None:
        lines, line = numeric_question(990701, 991701, "50")
        lines[1]["record"]["model_forecasts"] = []
        report = replay(lines, [line])
        self.assertEqual(row(report, "R1").questions, 0)
        self.assertIn(("not rebuilt", 1), row(report, "R1").left_out)

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_the_report_holds_no_question_text(self) -> None:
        text = f1.render(replay(*made_up_fixture()))
        self.assertNotIn("SYNTHETIC", text)
        self.assertNotIn("example.invalid", text)


class RealFloorTests(OfflineTestCase):
    """The rebuilt rows on the real numeric.to_submission_p2, once part 1 has given it the floors."""

    def test_the_floor_row_uses_numeric_to_submission_p2_at_each_floor(self) -> None:
        lines, line = numeric_question(990801, 991801, "50")
        report = f1.replay(parsed(lines), f1.read_resolutions(parsed([line])), seed=f1.SEED, draws=40)
        grid = numeric.Grid(numeric.Bounds(0.0, 100.0, True, True))
        mix = numeric.mixture([numeric.cdf_from_percentiles(A, grid), numeric.cdf_from_percentiles(B, grid)])
        masses = {
            floor: f1.mass_at(numeric.to_submission_p2(mix, grid, even_floor=floor, tail_floor=0.02), 100)
            for floor in (0.01, 0.02, 0.05)
        }
        self.assertAlmostEqual(scored(report, "R1", 0)[990801].p_new, masses[0.01])
        self.assertAlmostEqual(scored(report, "R1", 1)[990801].p_new, masses[0.02])
        self.assertAlmostEqual(scored(report, "R1", 0)[990801].p_old, masses[0.05])
        self.assertRegex(row(report, "R1").verdict, r"^(1|2|5)%\. ")

    def test_the_tail_floor_row_uses_numeric_with_the_sites_least(self) -> None:
        lines, line = numeric_question(990802, 991802, "above_upper_bound")
        report = f1.replay(parsed(lines), f1.read_resolutions(parsed([line])), seed=f1.SEED, draws=40)
        grid = numeric.Grid(numeric.Bounds(0.0, 100.0, True, True))
        mix = numeric.mixture([numeric.cdf_from_percentiles(A, grid), numeric.cdf_from_percentiles(B, grid)])
        two = numeric.to_submission_p2(mix, grid, even_floor=0.05, tail_floor=0.02)
        least = numeric.to_submission_p2(mix, grid, even_floor=0.05, tail_floor=0.001)
        item = scored(report, "R3")[990802]
        self.assertAlmostEqual(item.gain, f1.paired_gain(1 - two[-1], 1 - least[-1]))
        self.assertIn(row(report, "R3").verdict, ("KEEP", "FOR ALEX"))

    def test_the_fixture_scores_on_the_real_numeric(self) -> None:
        report = f1.replay(parsed(made_up_fixture()[0]), f1.read_resolutions(parsed(made_up_fixture()[1])),
                           seed=f1.SEED, draws=40)
        self.assertNotIn(f1.NOT_AVAILABLE, [r.verdict for r in report.rows])


# ---------------------------------------------------------------- what F1 reads


class ReadingTests(OfflineTestCase):
    def test_a_question_not_resolved_is_read_for_its_id_only(self) -> None:
        ledger, resolutions = gather(
            numeric_question(990901, 991901, "50"),
            numeric_question(990902, 991902, "50"),
            numeric_question(990903, 991903, "annulled"),
            numeric_question(990904, 991904, "ambiguous"),
            numeric_question(990905, 991905, "50"),
            numeric_question(990906, 991906, "50", p2=note(even_cdf(201, 0.02, 0.02))),
        )
        ledger.append(record(990907, 991907, cdf=even_cdf(201, 0.05, 0.05)))  # an older full line
        resolutions = [line for line in resolutions if line["question_id"] in (990903, 990904, 990906)]
        resolutions.append(resolution(990901, 991901, status="open"))
        resolutions.append(resolution(990902, 991902, status="closed"))
        resolutions.append(resolution(990907, 991907, status="open"))
        # 990905 is not in the resolutions file at all.
        lines = watched(ledger)
        report = f1.replay(lines, f1.read_resolutions(parsed(resolutions)), seed=f1.SEED, draws=40)
        for owner in (990901, 990902, 990903, 990904, 990905, 990907):
            with self.subTest(question=owner):
                self.assertLessEqual(keys_read(owner), {"revealed", "sealed", "record", "question_id"})
        self.assertIn("final_forecast", keys_read(990906))
        self.assertEqual(report.left_out["not resolved"], 4)
        self.assertEqual(report.left_out["annulled or ambiguous"], 2)
        self.assertEqual(report.with_forecast, 1)

    def test_a_resolved_line_without_a_resolve_time_is_refused_with_exit_two(self) -> None:
        ledger = write_lines(Path("ledger.jsonl"), gather(numeric_question(991001, 992001, "50"))[0])
        broken = {
            "it has no resolve time": resolution(991001, 992001, resolved=None),
            "it has no resolution": resolution(991001, 992001, outcome=None),
            "its resolve time is after the time its line was fetched": resolution(
                991001, 992001, resolved="2026-12-02T00:00:00Z"),
            "its line has no fetch time": {**resolution(991001, 992001), "fetched_at_utc": None},
        }
        for n, (reason, line) in enumerate(broken.items()):
            with self.subTest(reason=reason):
                resolutions = write_lines(Path(f"resolutions_{n}.jsonl"), [line])
                opened: list[Path] = []

                def recording_open(file: Any, *args: Any, **kwargs: Any) -> Any:
                    opened.append(Path(file))
                    return open(file, *args, **kwargs)

                err = io.StringIO()
                with mock.patch.object(f1, "open", recording_open, create=True), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                    code = f1.main(["score", "--ledger", str(ledger), "--resolutions", str(resolutions)])
                self.assertEqual(code, 2)
                self.assertEqual(opened, [resolutions])
                self.assertIn(f"F1 refused: question 991001 is marked resolved but {reason}. "
                              "F1 reads resolved questions only.", err.getvalue())

    def test_annulled_and_ambiguous_questions_are_left_out(self) -> None:
        near = note(even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3))
        report = replay(*gather(
            numeric_question(991101, 992101, "annulled", p2=near),
            numeric_question(991102, 992102, "ambiguous", p2=near),
            numeric_question(991103, 992103, "50", p2=near),
        ))
        self.assertEqual(report.left_out["annulled or ambiguous"], 2)
        self.assertEqual(report.resolved, 1)
        self.assertEqual(set(scored(report, "R2")), {991103})

    def test_sealed_lines_are_never_opened(self) -> None:
        still_sealed = sealed_lines(record(991201, 992201, cdf=even_cdf(201, 0.05, 0.05)), revealed=False)
        box = {"seal_sha256": still_sealed[0]["seal_sha256"], "box": "made-up box, never opened"}
        ledger = still_sealed + [box]
        lines = watched(ledger)
        with mock.patch.object(os, "getenv", side_effect=AssertionError("score read the environment")):
            report = f1.replay(lines, f1.read_resolutions(parsed([resolution(991201, 992201)])), seed=f1.SEED,
                               draws=40)
        self.assertEqual(report.left_out["not revealed"], 1)
        self.assertEqual(report.with_forecast, 0)
        self.assertNotIn("box", keys_read("no question"))
        self.assertNotIn("sealed_ledger", vars(f1))

    def test_the_forecast_used_is_the_last_before_the_close(self) -> None:
        ledger: list[dict[str, Any]] = []
        notes = {}
        for recorded, bucket in (("2026-11-01T00:00:00Z", 10), ("2026-11-12T00:00:00Z", 100), (AFTER, 150)):
            notes[recorded] = even_cdf(201, 0.02, 0.02, lump=(bucket,), share=0.2)
            rec = record(991301, 992301, cdf=even_cdf(201, 0.05, 0.05), members=live_members(), recorded=recorded,
                         p2=note(notes[recorded]))
            ledger += sealed_lines(rec)
        chosen = notes["2026-11-12T00:00:00Z"]
        report = replay(ledger, [resolution(991301, 992301, outcome="50")])
        self.assertAlmostEqual(scored(report, "R2")[991301].p_new, chosen[100] - chosen[99])
        # With no close known, the latest is used.
        latest = notes[AFTER]
        open_ended = replay(ledger, [resolution(991301, 992301, outcome="50", close=None)])
        self.assertAlmostEqual(scored(open_ended, "R2")[991301].p_new, latest[100] - latest[99])
        # And a question whose only forecast came after the close is left out.
        late = replay(*gather(numeric_question(991302, 992302, "50", recorded=AFTER)))
        self.assertEqual(late.left_out["no forecast at the close"], 1)

    def test_test_area_questions_are_left_out(self) -> None:
        near = note(even_cdf(201, 0.02, 0.02, lump=(100,), share=0.3))
        report = replay(*gather(numeric_question(991401, 992401, "50", p2=near, run_mode="test_questions")))
        self.assertEqual(report.left_out["test area"], 1)
        self.assertEqual(row(report, "R2").questions, 0)

    def test_the_constants_agree_with_the_learning_loop(self) -> None:
        loop = f1._learning_loop()
        self.assertEqual(f1.TEST_AREA_RUN_MODE, loop.TEST_AREA_RUN_MODE)
        self.assertEqual(f1.CANCELLED, loop.CANCELLED)
        self.assertEqual(loop.PAUSE_SECONDS, 4.0)
        when = datetime(2026, 11, 15, tzinfo=timezone.utc)
        forecasts = [loop.LedgerForecast(datetime(2026, 11, d, tzinfo=timezone.utc), {"n": d}) for d in (1, 12, 16)]
        mine = [f1.Forecast(f.recorded_at, f.payload, n) for n, f in enumerate(forecasts)]
        self.assertEqual(f1.forecast_at_close(mine, when).record, loop.ledger_forecast_at_close(forecasts, when).payload)


# ---------------------------------------------------------------- the command line


class CommandTests(OfflineTestCase):
    def score(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f1.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def fixture_args(self, *extra: str) -> list[str]:
        return ["score", "--ledger", str(LEDGER_FIXTURE), "--resolutions", str(RESOLUTIONS_FIXTURE), *extra]

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_the_report_quotes_each_rule_and_prints_its_verdict(self) -> None:
        code, out, err = self.score(*self.fixture_args())
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(out.startswith(
            "F1 replay (gate 2). Every number below is calculated (c) from the inputs. Seed 20261210, "
            "4,000 draws, 95% intervals, groups drawn whole.\n"))
        self.assertIn("Questions in the ledger: 13. Resolved: 11, of which 7 with a forecast at the close.", out)
        self.assertIn("Left out: 1 not resolved, 1 annulled or ambiguous, 1 test area, 1 no forecast at the close, "
                      "1 not revealed, 1 unreadable. Unreadable ledger lines: 0.", out)
        self.assertIn("With a forecast, by type: numeric 5, discrete 1, other 1.", out)
        self.assertIn("R2, P2 against the live CDF (N2), numeric questions: 3 questions in 2 units", out)
        self.assertIn("R4, P2 against the live CDF (N4), discrete questions: 1 questions in 1 units", out)
        for name in ("R1", "R2", "R3", "R4"):
            self.assertIn(f'Rule (paraphrased): "{f1.RULES[name]}"', out)
        self.assertEqual(out.count("  Verdict: "), 8)
        self.assertEqual(out.count("  Reading (e): "), 8)
        # The seed gives the same report, intervals and all, a second time.
        self.assertEqual(self.score(*self.fixture_args())[1], out)

    def test_the_fixtures_are_made_up_and_in_step_with_this_file(self) -> None:
        ledger, resolutions = made_up_fixture()
        for path, lines in ((LEDGER_FIXTURE, ledger), (RESOLUTIONS_FIXTURE, resolutions)):
            with self.subTest(path=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual([json.loads(t) for t in text.splitlines() if t.strip()], parsed_values(lines))
                self.assertNotIn("metaculus.com", text)
                for value in parsed_values(lines):
                    self.assertEqual(value["synthetic"], SYNTHETIC)

    def test_score_makes_no_network_request(self) -> None:
        program = textwrap.dedent(
            """
            import socket, sys
            def refuse(*args, **kwargs):
                raise OSError("F1 test: the network is refused")
            socket.socket.connect = refuse
            socket.create_connection = refuse
            sys.path.insert(0, sys.argv[1])
            import f1_replay
            code = f1_replay.main(["score", "--ledger", sys.argv[2], "--resolutions", sys.argv[3], "--draws", "40"])
            heavy = ("main", "learning_loop", "litellm", "requests", "forecasting_tools", "sealed_ledger",
                     "urllib3", "httpx", "openai")
            print("LOADED", sorted(name for name in heavy if name in sys.modules))
            sys.exit(code)
            """
        )
        env = {**os.environ, "GLASS_EARTH_SKIP_DOTENV": "1", "METACULUS_TOKEN": ""}
        result = subprocess.run(
            [sys.executable, "-c", program, str(REPO / "scripts"), str(LEDGER_FIXTURE), str(RESOLUTIONS_FIXTURE)],
            capture_output=True, text=True, timeout=120, env=env, cwd=os.getcwd(),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LOADED []", result.stdout)
        self.assertIn("F1 replay (gate 2).", result.stdout)
        self.assertIn("R1, the even floor", result.stdout)
        self.assertNotIn("NOT AVAILABLE", result.stdout)

    def test_score_opens_only_the_files_it_is_given(self) -> None:
        details = Path(os.getcwd()) / "details.jsonl"
        opened: list[Path] = []

        def recording_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            opened.append(Path(file))
            return open(file, *args, **kwargs)

        with mock.patch.object(f1, "open", recording_open, create=True):
            code, _, _ = self.score(*self.fixture_args("--details", str(details)))
        self.assertEqual(code, 0)
        self.assertEqual(opened, [RESOLUTIONS_FIXTURE, LEDGER_FIXTURE, details])

    def test_wrong_arguments_exit_two(self) -> None:
        inside = REPO / "f1_details_never_written.jsonl"
        taken = Path("taken.jsonl")
        taken.write_text("", encoding="utf-8")
        cases = (
            [],
            ["score", "--ledger", str(LEDGER_FIXTURE)],
            self.fixture_args("--draws", "10"),
            self.fixture_args("--seed", "x"),
            self.fixture_args("--details", str(inside)),
            self.fixture_args("--details", str(taken)),
            ["score", "--ledger", "missing.jsonl", "--resolutions", str(RESOLUTIONS_FIXTURE)],
            ["replay"],
        )
        for args in cases:
            with self.subTest(args=args):
                self.assertEqual(self.score(*args)[0], 2)
        self.assertFalse(inside.exists())

    @mock.patch.object(numeric, "to_submission_p2", StandIn())
    def test_details_hold_one_line_a_question_and_comparison(self) -> None:
        details = Path(os.getcwd()) / "details.jsonl"
        code, _, _ = self.score(*self.fixture_args("--details", str(details), "--draws", "40"))
        self.assertEqual(code, 0)
        lines = [json.loads(t) for t in details.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(lines)
        for line in lines:
            self.assertEqual(set(line), {"row", "comparison", "question_id", "gain", "p_new", "p_old"})
        r2 = [line for line in lines if line["row"] == "R2"]
        self.assertEqual(sorted(line["question_id"] for line in r2), [990001, 990002, 990009])
        # 990002's note was not wholly used, but it holds the CDF P2 on would have sent, and that CDF is scored.
        partly = next(line for line in r2 if line["question_id"] == 990002)
        self.assertNotEqual(partly["p_new"], partly["p_old"])
        self.assertAlmostEqual(partly["gain"], f1.paired_gain(partly["p_new"], partly["p_old"]), places=9)


def parsed_values(lines: list[dict[str, Any]]) -> list[Any]:
    return [value for _, value in parsed(lines)]


# ---------------------------------------------------------------- fetch


class FetchTests(OfflineTestCase):
    def ledger(self) -> list[dict[str, Any]]:
        lines = sealed_lines(record(991501, 992501, cdf=even_cdf(201, 0.05, 0.05)))
        lines += sealed_lines(record(991502, 992501, cdf=even_cdf(201, 0.05, 0.05)), revealed=False)
        lines.append(record(991503, 992503, cdf=even_cdf(201, 0.05, 0.05)))
        lines += sealed_lines(record(991504, 992504, cdf=even_cdf(201, 0.05, 0.05)), revealed=False)
        return lines

    @staticmethod
    def question(question_id: int) -> dict[str, Any]:
        return {
            "id": question_id,
            "title": "SYNTHETIC title, never copied",
            "type": "numeric",
            "status": "resolved",
            "resolution": "42",
            "actual_resolve_time": RESOLVED,
            "actual_close_time": CLOSE,
            "scheduled_close_time": CLOSE,
            "open_lower_bound": None,
            "open_upper_bound": True,
            "scaling": {"range_min": 0.0, "range_max": 100.0, "zero_point": None, "inbound_outcome_count": None,
                        "open_lower_bound": False},
        }

    def test_fetch_reads_only_public_fields_and_stops_on_429(self) -> None:
        lines = watched(self.ledger())
        self.assertEqual(f1.posts_to_ask(lines), {992501: {991501, 991502}, 992503: {991503}, 992504: {991504}})
        self.assertLessEqual({key for _, key in Watched.reads}, {"question_id", "post_id", "url"})

        loop = f1._learning_loop()
        ledger = write_lines(Path("ledger.jsonl"), self.ledger())
        out = Path(os.getcwd()) / "resolutions.jsonl"
        group = {"id": 992501, "title": "SYNTHETIC title, never copied", "group_of_questions": {
            "questions": [self.question(991501), self.question(991502), self.question(991599)]}}
        calls: list[tuple[str, Any]] = []

        def fake_get(address: str, params: Any = None, headers: Any = None, timeout: Any = None) -> Any:
            calls.append((address, headers))
            return response(200, group) if len(calls) == 1 else response(429)

        pauses: list[float] = []
        reader = loop.MetaculusReader(FAKE_TOKEN, pause=pauses.append)
        printed = io.StringIO()
        fixed = datetime(2026, 12, 1, tzinfo=timezone.utc)
        with mock.patch.object(requests, "get", fake_get), contextlib.redirect_stdout(printed):
            code = f1.fetch(ledger, out, reader=reader, now=lambda: fixed)
        self.assertEqual(code, 1)
        self.assertEqual([address for address, _ in calls],
                         [f"{loop.API_BASE}/posts/992501/", f"{loop.API_BASE}/posts/992503/"])
        self.assertEqual(calls[0][1]["Authorization"], f"Token {FAKE_TOKEN}")
        self.assertEqual(pauses, [4.0])
        written = [json.loads(t) for t in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([line["question_id"] for line in written], [991501, 991502])
        for line in written:
            self.assertEqual(set(line), PUBLIC_RESOLUTION_FIELDS)
            self.assertEqual((line["group_post"], line["fetched_at_utc"]), (992501, "2026-12-01T00:00:00Z"))
            self.assertEqual((line["open_lower_bound"], line["open_upper_bound"]), (False, True))
        self.assertNotIn("SYNTHETIC title", out.read_text(encoding="utf-8"))
        text = printed.getvalue()
        self.assertIn("F1 fetch: 1 of 3 posts read in 2 requests; 2 question lines written to", text)
        self.assertIn("Stopped early: Metaculus answered 429 (too many requests). Nothing was retried; "
                      "2 posts were not asked.", text)
        self.assertNotIn(FAKE_TOKEN, text)
        # What it wrote reads as a resolutions file.
        self.assertEqual(set(f1.read_resolutions(parsed(written)).resolved), {991501, 991502})

    def test_fetch_refuses_to_write_inside_the_repository(self) -> None:
        ledger = write_lines(Path("ledger.jsonl"), self.ledger())
        inside = REPO / "f1_resolutions_never_written.jsonl"
        taken = Path(os.getcwd()) / "taken.jsonl"
        taken.write_text("", encoding="utf-8")
        never = mock.Mock(side_effect=AssertionError("fetch made a request"))
        for out in (inside, taken):
            with self.subTest(out=out.name):
                err = io.StringIO()
                with mock.patch.object(requests, "get", never), contextlib.redirect_stderr(err):
                    code = f1.main(["fetch", "--ledger", str(ledger), "--out", str(out)])
                self.assertEqual(code, 2)
                self.assertIn("F1 refused: --out", err.getvalue())
        self.assertFalse(inside.exists())
        self.assertEqual(taken.read_text(encoding="utf-8"), "")
        never.assert_not_called()


class ReviewTests(OfflineTestCase):
    """The P2 review's findings on F1: R5-2 (an outcome at a log upper bound) and R5-3 (the rule lines)."""

    def test_an_outcome_at_a_log_upper_bound_is_in_the_last_cell(self) -> None:
        # A made-up log range 50 to 400 with zero point -1: the formula puts 400 a hair above 1 (c).
        scale = f1.Scale(50.0, 400.0, -1.0, 200, None, True, False)
        grid = numeric.Grid(numeric.Bounds(50.0, 400.0, True, False, zero_point=-1.0))
        self.assertEqual(numeric.outcome_cell(grid.location(400.0), grid.points), 200)
        self.assertEqual(f1.outcome_location("400", scale), 1.0)
        self.assertEqual(f1.bucket_index(f1.outcome_location("400", scale), scale.bins), 200)
        self.assertEqual(f1.outcome_location("50", scale), 0.0)
        self.assertEqual(f1.outcome_location("400.5", scale), math.inf)

    def test_f1_matches_numerics_grid_at_the_upper_bound_of_made_up_log_ranges(self) -> None:
        import random

        rnd = random.Random(1)
        wrong = []
        for _ in range(20000):
            lo = round(rnd.uniform(0.1, 1000), rnd.randint(0, 4))
            hi = round(lo * rnd.uniform(1.5, 10000), rnd.randint(0, 4))
            if not 0.0 < lo < hi:
                continue
            grid = numeric.Grid(numeric.Bounds(lo, hi, True, True, zero_point=0.0))
            want = numeric.outcome_cell(grid.location(hi), 201)
            got = f1.bucket_index(f1.outcome_location(repr(hi), f1.Scale(lo, hi, 0.0, 200, None, True, True)), 200)
            if got != want:
                wrong.append((lo, hi, got, want))
        self.assertEqual(wrong, [])

    def test_r2_on_a_closed_upper_bound_scores_the_last_cell(self) -> None:
        posted = even_cdf(201, 0.05, 0.0)
        would_be = even_cdf(201, 0.05, 0.0, lump=(200,), share=0.3)
        line = resolution(990501, 991501, outcome="400", range_min=50.0, range_max=400.0, zero_point=-1.0,
                          open_upper=False)
        rec = record(990501, 991501, cdf=posted, members=live_members(), p2=note(would_be))
        report = replay(sealed_lines(rec), [line])
        item = scored(report, "R2")[990501]
        self.assertAlmostEqual(item.p_old, posted[200] - posted[199], places=12)
        self.assertAlmostEqual(item.p_new, would_be[200] - would_be[199], places=12)
        self.assertGreater(item.gain, 50.0)

    def test_the_rule_lines_are_paraphrases_and_the_choices_are_readings(self) -> None:
        # The choices still open (the tie margin, the ties, the mean of 0, R3's threshold) are the script's readings.
        for name in ("R1", "R2", "R3", "R4"):
            with self.subTest(row=name):
                rule = f1.RULES[name]
                for choice in ("0.05", "0 or more", "mean", "1% with 2%"):
                    self.assertNotIn(choice, rule)
        self.assertIn("sums within 0.05 points tie", f1.READINGS["R1"])
        self.assertIn("a tie of 1% with 2% takes 2%", f1.READINGS["R1"])
        self.assertIn("a mean gain of 0 or more", f1.READINGS["R2"])
        self.assertIn("a mean gain of 0 or more", f1.READINGS["R4"])
        self.assertIn("KEEP when the gains sum to 0 or more", f1.READINGS["R3"])
        report = replay(*gather(numeric_question(990601, 991601, "50", p2=note(even_cdf(201, 0.02, 0.02)))))
        text = f1.render(report)
        self.assertIn(f'  Rule (paraphrased): "{f1.RULES["R2"]}"', text)
        self.assertNotIn('  Rule: "', text)
