"""
P2's shadow on its own allowance (P2 shadow design (B), part 3). With GLASS_EARTH_P2_NUMERIC=shadow, P2 is asked in
one pass after the run's last live forecast, post, comment and spend line (main.GlassEarthBot.p2_shadow_pass). Its
calls are paid from GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD (spend.ShadowAllowance), never from the daily cap; no call
starts in the last 8 minutes before the next scheduled forecast run, and the pass is stopped 3 minutes before it
(rule). Its notes are sealed in a file of their own, forecasts/p2_shadow.jsonl. Every live question starts, takes its
route, posts and books exactly as with the switch off.

The 60 SYNTHETIC questions of tests/p2_mix.py, the SYNTHETIC questions of tests/test_p2_wiring.py and the SYNTHETIC
posts of tests/fixtures; fake models, a fake Metaculus, a fake OpenRouter key and fake or virtual clocks. Nothing here
waits on the real clock, depends on the time of day, spends or leaves this computer. Every number and answer is
SYNTHETIC unless it is labelled (rule).
"""

import asyncio
import contextlib
import faulthandler
import io
import json
import os
import re
import types
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase, load_fixture, prompt_text  # isort: skip

import forecasting_tools.ai_models.general_llm as general_llm

import ledger
import main
import p2_mix
import run_budget
import sealed_ledger as sl
import spend
from p2_mix import (
    GOLDEN_FILE,
    LAUNCH,
    RESERVE,
    SIDE_ALLOWANCE,
    TYPICAL_COSTS,
    MixAnswers,
    canonical,
    file_sha256,
    golden_differences,
    golden_view,
    load_golden,
    run_mix,
)
from test_p2_dry_run import GOLDEN_SHA256
from test_p2_wiring import P2Case, Script, numeric_question
from virtual_time import VirtualTimeLoop, run_virtual

ROOT = Path(__file__).resolve().parent.parent
# A hard limit on each test, in real seconds: a hang ends the run with a traceback (rule, as test_p2_dry_run.py).
HARD_LIMIT_SECONDS = 600
# The most one run of a few questions may take, in virtual seconds.
RUN_LIMIT_SECONDS = 3600
OPUS = "openrouter/anthropic/claude-opus-5.5"
SHADOW_EVENT = spend.SHADOW_CALL_EVENT
SHADOW_LEDGER = ledger.SHADOW_LEDGER_PATH.as_posix()
SHADOW_BOXES = ledger.SHADOW_BOXES_PATH.as_posix()
# The planned allowance, in US dollars a UTC day (rule, P2 shadow design (B), point 5).
ALLOWANCE = "3.00"
# Daily caps, in US dollars, at which the shadow is set against the switch off (rule, the design's part 3): caps at
# which the mix's own cap binds or nearly binds with the typical SYNTHETIC costs, and the launch cap.
CAPS = ("4.30", "5.00", "6.00", "6.50", "7.00", "7.54", "10.00", "19.40")
SLOW_CAPS = ("5.00", "7.00", "19.40")
# The dry run's caps (rule, point 5).
DRY_RUN_CAPS = ("4.30", "7.00", "19.40")
# The mix's numeric and discrete questions: the ones P2 may forecast (tests/fixtures/p2_mix).
P2_IDS = frozenset(range(95033, 95057))
# Slow fakes: the virtual seconds a call takes, by the role its prompt opens with (any other call: 1), and each P2
# call's (e, from the P2 shadow design's check 2).
SLOW_SECONDS = {
    "You are an assistant to a superforecaster": 90,
    "Please summarize the following research": 10,
    "You are a professional forecaster": 45,
    "You are a data analyst helping to convert text into structured data": 5,
}
P2_SECONDS = 60
# One P2 call's time limit, in seconds: the 5 of the window's 8 minutes (rule).
CALL_LIMIT_SECONDS = 300
# A run that begins on its tick (rule: the workflow starts at minute 7, 27 and 47 UTC), on the mix's launch day.
BEGAN = datetime(2026, 12, 28, 9, 7, tzinfo=timezone.utc)
FAKE_KEY = "sk-or-synthetic-shadow-pass-key"

# The pass's line for the run log (main.GlassEarthBot._p2_pass_line).
PASS_LINE = re.compile(
    r"P2 shadow: (?P<asked>\d+) member\(s\) asked, (?P<used>\d+) would have been used, (?P<fell_back>\d+) fell back, "
    r"(?P<skipped>\d+) skipped(?: \((?P<why>[^)]*)\))?; (?P<recorded>\d+) of (?P<questions>\d+) question\(s\) "
    r"recorded in (?P<path>\S+?)(?P<stopped>, stopped at its hard stop)?\. US\$(?P<booked>\d+\.\d{4}) booked in this "
    r"run; US\$(?P<today>\d+\.\d{4}) of its US\$(?P<allowance>\d+\.\d{4}) allowance spent today "
    r"\(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD\), apart from the daily cap\."
)


def pass_counts(line: str | None) -> dict:
    """The pass line's counts and amounts; a line that is not one fails the test."""
    match = PASS_LINE.fullmatch(line or "")
    if match is None:
        raise AssertionError(f"Not the pass's line: {line!r}")
    counts: dict = {key: int(match[key]) for key in ("asked", "used", "fell_back", "skipped", "recorded", "questions")}
    counts["why"] = (
        {reason: int(n) for reason, n in (part.split(": ") for part in match["why"].split(", "))} if match["why"] else {}
    )
    counts["path"] = match["path"]
    counts["stopped"] = match["stopped"] is not None
    for key in ("booked", "today", "allowance"):
        counts[key] = Decimal(match[key])
    return counts


def booked(lines: list[dict]) -> Decimal:
    """What spend lines booked, in US dollars."""
    return sum((Decimal(line["cap_basis_usd"]) for line in lines), Decimal("0"))


def shown(amount: Decimal) -> Decimal:
    """An amount as a log line shows it, to a hundredth of a cent (spend.money_display)."""
    return Decimal(spend.money_display(amount))


def usual_route_p2(result) -> set[int]:
    """The P2 questions a run forecast on their usual route: P2 never runs on the cheaper path."""
    return {
        q
        for q in P2_IDS
        if q in result.forecasts and not (result.records.get(q, {}).get("route") or "").startswith("cheaper path")
    }


def asked_ids(result) -> set[int]:
    """The questions with a member the shadow asked (each has its record apart)."""
    return {
        q
        for q, record in result.shadow_records.items()
        if any(member["result"] != "skipped" for member in record["p2"]["members"])
    }


def p2_calls(models) -> list[dict]:
    """The calls that reached the fake models with one of P2's prompts (first ask or re-ask)."""
    return [call for call in models.calls if MixAnswers.kind_of(call["prompt"]) != "live"]


@contextlib.contextmanager
def slow_fakes():
    """Each call takes SLOW_SECONDS virtual seconds and each P2 call P2_SECONDS; the mix's run limit is lifted to match."""
    real = general_llm.acompletion

    async def slow(messages, **kwargs):
        text = prompt_text(messages)
        if MixAnswers.kind_of(text) != "live":
            seconds = P2_SECONDS
        else:
            seconds = next((s for marker, s in SLOW_SECONDS.items() if marker in text), 1)
        await asyncio.sleep(seconds)
        return await real(messages, **kwargs)

    general_llm.acompletion = slow
    try:
        with mock.patch.object(p2_mix, "RUN_LIMIT_SECONDS", 10**6):
            yield
    finally:
        general_llm.acompletion = real


@contextlib.contextmanager
def alerts_into(seen: list):
    """Every alert the bot raises, by kind and question id, kept in seen; the alert itself goes on as before."""
    real = main.GlassEarthBot._alert

    def recording(bot, kind, question, detail=None):
        seen.append((kind, getattr(question, "id_of_question", None)))
        return real(bot, kind, question, detail)

    with mock.patch.object(main.GlassEarthBot, "_alert", recording):
        yield


class P2CallsFail(MixAnswers):
    """The mix's answers, but every P2 call fails as a model that is down would (SYNTHETIC)."""

    def __call__(self, model, prompt, n):
        if self.kind_of(prompt) != "live":
            raise RuntimeError("SYNTHETIC P2 call failure")
        return super().__call__(model, prompt, n)


# Each plain run of the mix is made once and kept for every test that reads it; none changes it.
_RUNS: dict = {}


class MixCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    def mix(self, switch, cap, at_once, allowance=None):
        """The 60 questions at the typical SYNTHETIC costs, at this switch, cap, concurrency and allowance."""
        key = (switch, cap, at_once, allowance)
        if key not in _RUNS:
            _RUNS[key] = run_mix(
                self, switch=switch, cap=cap, at_once=at_once, costs=TYPICAL_COSTS, allowance=allowance
            )
        return _RUNS[key]

    def assert_live_as_off(self, shadow, off):
        """
        Everything live as with the switch off: each question's payload, comment (its costs and Time Spent
        included), record (salt and the real clock's time aside), calls, worst case and reservation, and the run's
        spend lines in order. No live record holds a P2 note, and no shadow line is among the live ones.
        """
        self.assertEqual((off.posted_twice, shadow.posted_twice), ([], []))
        self.assertEqual(shadow.exceptions, off.exceptions)
        self.assertEqual(golden_differences(golden_view(shadow), golden_view(off)), [])
        self.assertEqual(sorted(q for q, record in shadow.records.items() if "p2" in record), [])
        self.assertEqual([line for line in shadow.spend if line.get("event") == SHADOW_EVENT], [])

    def assert_within(self, result, allowance):
        """The shadow's lines book no more than its allowance, each on the allowance and never on the daily cap."""
        self.assertLessEqual(booked(result.shadow_spend), Decimal(allowance))
        for line in result.shadow_spend:
            self.assertEqual(line["event"], SHADOW_EVENT)
            self.assertEqual(Decimal(line["p2_shadow_allowance_usd"]), Decimal(allowance))
            self.assertNotIn("daily_cap_usd", line)
            self.assertNotIn("part_cap_usd", line)


class LiveAsOffTests(MixCase):
    def test_shadow_changes_nothing_live_at_one_and_eight_at_once(self):
        for at_once in (1, 8):
            for cap in CAPS:
                with self.subTest(at_once=at_once, cap=cap):
                    off = self.mix(None, cap, at_once)
                    shadow = self.mix("shadow", cap, at_once, ALLOWANCE)
                    self.assert_live_as_off(shadow, off)
                    self.assert_within(shadow, ALLOWANCE)
                    # Every P2 question forecast on its usual route was handed over to the pass.
                    self.assertEqual(pass_counts(shadow.pass_line)["questions"], len(usual_route_p2(off)))
            for cap in SLOW_CAPS:
                with self.subTest(at_once=at_once, cap=cap, fakes="slow"):
                    with slow_fakes():
                        off = run_mix(self, switch=None, cap=cap, at_once=at_once, costs=TYPICAL_COSTS)
                        shadow = run_mix(
                            self, switch="shadow", cap=cap, at_once=at_once, costs=TYPICAL_COSTS, allowance=ALLOWANCE
                        )
                    self.assert_live_as_off(shadow, off)
                    self.assert_within(shadow, ALLOWANCE)
                    self.assertEqual(asked_ids(shadow), usual_route_p2(off))

    def test_the_dry_run_asks_every_member_the_allowance_can_hold(self):
        # US$3.00 (rule) holds every member at the typical SYNTHETIC costs, so the shadow asks P2 about every P2
        # question the live path forecast on its usual route, one member each, and posts as the switch off.
        for at_once in (1, 8):
            for cap in DRY_RUN_CAPS:
                with self.subTest(at_once=at_once, cap=cap):
                    off = self.mix(None, cap, at_once)
                    shadow = self.mix("shadow", cap, at_once, ALLOWANCE)
                    usual = usual_route_p2(off)
                    self.assertTrue(usual)
                    self.assertEqual(asked_ids(shadow), usual)
                    self.assertEqual(set(shadow.shadow_records), usual)
                    counts = pass_counts(shadow.pass_line)
                    self.assertEqual(
                        (counts["asked"], counts["skipped"], counts["recorded"], counts["questions"]),
                        (len(usual), 0, len(usual), len(usual)),
                    )
                    self.assertEqual(counts["path"], SHADOW_LEDGER)
                    self.assertEqual((counts["booked"], counts["today"]), (shown(booked(shadow.shadow_spend)),) * 2)
                    self.assertEqual(sorted(shadow.forecasts), sorted(off.forecasts))

    def test_a_member_the_allowance_cannot_hold_is_skipped_and_nothing_is_called(self):
        # A member is asked only while the allowance holds its first ask and a re-ask, each at its worst case.
        for allowance in ("0.00", "0.60", "50.00"):  # rule
            for at_once in (1, 8):
                with self.subTest(allowance=allowance, at_once=at_once):
                    off = self.mix(None, "19.40", at_once)
                    shadow = self.mix("shadow", "19.40", at_once, allowance)
                    self.assert_live_as_off(shadow, off)
                    self.assert_within(shadow, allowance)
                    usual = usual_route_p2(off)
                    asked = asked_ids(shadow)
                    skipped = usual - asked
                    counts = pass_counts(shadow.pass_line)
                    self.assertEqual((counts["asked"], counts["skipped"]), (len(asked), len(skipped)))
                    self.assertEqual(counts["why"], {"allowance": len(skipped)} if skipped else {})
                    # Nothing was called for a member the allowance could not hold.
                    self.assertEqual(set(shadow.shadow_calls), asked)
                    if allowance == "0.00":
                        self.assertEqual((asked, shadow.shadow_spend, shadow.shadow_records), (set(), [], {}))
                    if allowance == "50.00":
                        self.assertEqual(asked, usual)

    def test_the_day_never_passes_the_allowance_at_eight_at_once(self):
        # Two full runs on one UTC day in one folder, eight questions at once, the Opus call at US$0.20 (SYNTHETIC),
        # just under its reservation: the second run counts the first one's shadow lines from the spend log.
        dear = dict(TYPICAL_COSTS, **{OPUS: "0.20"})
        for allowance in ("0.50", "1.00", "2.00"):  # rule (0.50); SYNTHETIC (1.00, 2.00)
            with self.subTest(allowance=allowance):
                folder = p2_mix._fresh_folder()
                runs = []
                with mock.patch.object(p2_mix, "_fresh_folder", lambda: folder):
                    for _ in range(2):
                        runs.append(run_mix(self, switch="shadow", at_once=8, costs=dear, allowance=allowance))
                day = runs[-1].shadow_spend
                self.assertLessEqual(booked(day), Decimal(allowance))
                first, second = (pass_counts(run.pass_line) for run in runs)
                self.assertEqual(first["today"], shown(booked(runs[0].shadow_spend)))
                self.assertEqual(second["today"], shown(booked(day)))
                self.assertEqual(second["booked"], shown(booked(day) - booked(runs[0].shadow_spend)))

    def test_a_failed_shadow_call_stands_it_down_and_never_rests_or_alerts_live(self):
        for at_once in (1, 8):
            with self.subTest(at_once=at_once):
                runs, alerts = {}, {}
                for switch in (None, "shadow"):
                    folder = p2_mix._fresh_folder()
                    alerts[switch] = []
                    with (
                        alerts_into(alerts[switch]),
                        mock.patch.object(p2_mix, "MixAnswers", P2CallsFail),
                        mock.patch.object(p2_mix, "_fresh_folder", lambda folder=folder: folder),
                    ):
                        runs[switch] = run_mix(
                            self,
                            switch=switch,
                            at_once=at_once,
                            costs=TYPICAL_COSTS,
                            allowance=ALLOWANCE if switch else None,
                        )
                off, shadow = runs[None], runs["shadow"]
                self.assert_live_as_off(shadow, off)
                self.assertEqual(alerts["shadow"], alerts[None])
                usual = usual_route_p2(off)
                counts = pass_counts(shadow.pass_line)
                # The first failed calls stand P2 down for the pass: one at a time, the first; eight at once, the
                # eight already asked. Every later member is skipped and nothing more is called.
                self.assertEqual(counts["asked"], min(at_once, len(usual)))
                self.assertEqual((counts["used"], counts["fell_back"]), (0, counts["asked"]))
                self.assertEqual(counts["why"], {"stood_down": len(usual) - counts["asked"]})
                failed = shadow.shadow_spend
                self.assertEqual(len(failed), counts["asked"])
                for line in failed:
                    self.assertEqual(line["outcome"], "failed (RuntimeError)")
                    self.assertEqual(line["cap_basis_usd"], line["worst_case_usd"])
                for record in shadow.shadow_records.values():
                    self.assertEqual([m["reason"] for m in record["p2"]["members"]], ["call"])
                # A later run's live meter, reading this log, finds no failed call and no failing model.
                log = folder / "forecasts" / "spend.jsonl"
                meter = spend.SpendMeter(
                    cap=Decimal("19.40"),
                    reserve=Decimal(RESERVE),
                    log_path=log,
                    read_paths=[log],
                    run_mode="tournament",
                    dry_run=False,
                    side_allowance=SIDE_ALLOWANCE,
                    clock=lambda: LAUNCH + timedelta(hours=1),
                )
                self.assertEqual(meter.failed_today, Decimal("0"))
                self.assertFalse(meter.is_failing(OPUS))
                self.assertIsNone(meter.rest_state(OPUS))
                self.assertEqual(meter.shadow_booked_today, booked(failed))

    def test_a_failure_anywhere_in_the_shadow_leaves_the_run_as_off(self):
        def raising(*args, **kwargs):
            raise RuntimeError("SYNTHETIC failure")

        async def raising_question(bot, item):
            raise RuntimeError("SYNTHETIC failure")

        real_append = main.append_json_line

        def append_failing_for_the_shadow(path, value):
            if Path(path).as_posix() in (SHADOW_LEDGER, SHADOW_BOXES):
                raise OSError("SYNTHETIC disk failure")
            return real_append(path, value)

        failures = {
            "hand-off": lambda: mock.patch.object(main, "copy_context", raising),
            "capture": lambda: mock.patch.object(main, "copy", types.SimpleNamespace(deepcopy=raising)),
            "book": lambda: mock.patch.object(main, "ShadowAllowance", raising),
            "question": lambda: mock.patch.object(main.GlassEarthBot, "_p2_shadow_question", raising_question),
            "seal": lambda: mock.patch.object(main, "append_json_line", append_failing_for_the_shadow),
        }
        off = self.mix(None, "19.40", 1)
        for where, failure in failures.items():
            with self.subTest(where=where):
                with failure(), self.assertLogs("main", level="WARNING"):
                    shadow = run_mix(self, switch="shadow", costs=TYPICAL_COSTS, allowance=ALLOWANCE)
                self.assert_live_as_off(shadow, off)
                self.assertEqual(shadow.shadow_records, {})
                if where == "book":
                    self.assertEqual(shadow.pass_line, "P2 shadow: no pass in this run: its allowance's book was not made.")
                    self.assertEqual(shadow.shadow_calls, {})
                    continue
                counts = pass_counts(shadow.pass_line)
                self.assertEqual(counts["recorded"], 0)
                if where == "seal":
                    # Every member was asked and booked; only its record was lost, and the box was the first write.
                    self.assertEqual(counts["asked"], len(usual_route_p2(off)))
                    self.assertGreater(booked(shadow.shadow_spend), Decimal("0"))
                else:
                    self.assertEqual((counts["asked"], shadow.shadow_spend), (0, []))

    def test_switch_off_and_true_ignore_the_allowance_and_the_pass(self):
        self.assertEqual(file_sha256(GOLDEN_FILE), GOLDEN_SHA256)
        golden = load_golden()
        plain_on = run_mix(self, switch="true")
        for allowance in ("3.00", "junk"):
            with self.subTest(switch="off", allowance=allowance):
                off = run_mix(self, switch=None, allowance=allowance)
                self.assertEqual((off.exceptions, off.posted_twice), ([], []))
                self.assertEqual(golden_differences(golden_view(off), golden), [])
                self.assertEqual((off.shadow_spend, off.shadow_records, off.shadow_calls, off.pass_line), ([], {}, {}, None))
            with self.subTest(switch="true", allowance=allowance):
                on = run_mix(self, switch="true", allowance=allowance)
                self.assertEqual((on.exceptions, on.posted_twice), ([], []))
                self.assertEqual(golden_differences(golden_view(on), golden_view(plain_on)), [])
                view = golden_view(on)
                as_golden = [
                    q
                    for q, item in golden["questions"].items()
                    if canonical(item["forecast"]) == canonical(view["questions"][q]["forecast"])
                ]
                kinds = [kind for each in on.kinds.values() for kind in each]
                used = sum(1 for record in on.records.values() if (record.get("p2") or {}).get("used"))
                # The on dry run's counts at 3b69720 (m): 38 questions post the golden's forecast (36 of other types and
                # the 2 fallbacks), 24 first asks, 6 re-asks and 22 P2 forecasts used. A 7th re-ask since 22 Dec 2026,
                # for the outcome 95049's answer leaves out.
                self.assertEqual((len(as_golden), kinds.count("p2_first"), kinds.count("p2_again"), used), (38, 24, 7, 22))
                self.assertEqual((on.shadow_spend, on.shadow_records, on.pass_line), ([], {}, None))
        for switch in ("", "true"):
            with self.subTest(switch=switch or "off", bot="no book"):
                self.set_env(GLASS_EARTH_P2_NUMERIC=switch, GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD="junk")
                bot = self.make_bot(publish=False)
                self.assertEqual((bot.p2_book, bot.p2_shadow_allowance), (None, None))


# ------------------------------------------------------------ R1-1 (a) and (c), from fix round 2, in the repo

# The tournament workflow runs every 20 minutes, so a UTC day has many forecast runs, and each reads the spend log
# that the runs before it wrote. Caps, in US dollars, at which the second of two runs binds with the typical
# SYNTHETIC costs (rule, scanned in fix round 2), and the Opus call dearer than a question's reservation.
TWO_RUN_CAPS = ("6.00", "7.00", "8.00", "9.00")
DEAR_COSTS = dict(TYPICAL_COSTS, **{OPUS: "0.30"})


def routes_and_gaps(off, shadow):
    """The questions off posts and shadow does not, and those shadow forecasts on another route."""
    routes = [{q: (record or {}).get("route") for q, record in result.records.items()} for result in (off, shadow)]
    missing = sorted(set(off.forecasts) - set(shadow.forecasts))
    moved = sorted(q for q in routes[0] if q in routes[1] and routes[0][q] != routes[1][q])
    return missing, moved


class TwoRunsOnOneDay(MixCase):
    """The 60 questions in two runs of 30 on one UTC day, in one folder, off and in shadow, at the same caps."""

    def two_runs(self, switch, cap, at_once):
        questions = p2_mix.load_questions()
        folder = p2_mix._fresh_folder()
        results = []
        for part in (questions[30:], questions[:30]):
            with (
                mock.patch.object(p2_mix, "_fresh_folder", lambda: folder),
                mock.patch.object(p2_mix, "load_questions", lambda part=part: list(part)),
            ):
                results.append(
                    run_mix(
                        self,
                        switch=switch,
                        cap=cap,
                        at_once=at_once,
                        costs=TYPICAL_COSTS,
                        allowance=ALLOWANCE if switch == "shadow" else None,
                    )
                )
        return results

    def test_shadow_in_an_earlier_run_leaves_a_later_runs_live_questions_alone(self):
        for at_once in (1, 8):
            for cap in TWO_RUN_CAPS:
                with self.subTest(at_once=at_once, cap=cap):
                    off = self.two_runs(None, cap, at_once)
                    shadow = self.two_runs("shadow", cap, at_once)
                    for run, (a, b) in enumerate(zip(off, shadow), start=1):
                        for result in (a, b):
                            self.assertEqual((result.exceptions, result.posted_twice), ([], []))
                        missing, moved = routes_and_gaps(a, b)
                        self.assertEqual(
                            (missing, moved),
                            ([], []),
                            f"run {run} of 2, cap US${cap} (SYNTHETIC costs), {at_once} at once: no forecast in "
                            f"shadow: {missing}; another route in shadow: {moved}",
                        )
                        self.assert_live_as_off(b, a)
                        self.assert_within(b, ALLOWANCE)
                    # The first run asked P2, so the second read its shadow lines.
                    self.assertGreater(pass_counts(shadow[0].pass_line)["asked"], 0)
                    self.assertGreater(booked(shadow[1].shadow_spend), Decimal("0"))


class OneRunDearerThanItsReservation(MixCase):
    """One run whose questions cost more than their reservation (US$0.27 a forecast, rule): the Opus call at US$0.30."""

    def test_shadow_leaves_the_runs_live_questions_alone_when_they_cost_more_than_reserved(self):
        for at_once in (1, 8):
            with self.subTest(at_once=at_once):
                a = run_mix(self, switch=None, cap="20.00", at_once=at_once, costs=DEAR_COSTS)
                b = run_mix(
                    self, switch="shadow", cap="20.00", at_once=at_once, costs=DEAR_COSTS, allowance=ALLOWANCE
                )
                missing, moved = routes_and_gaps(a, b)
                self.assertEqual((missing, moved), ([], []))
                self.assert_live_as_off(b, a)
                self.assertGreater(pass_counts(b.pass_line)["asked"], 0)


# ------------------------------------------------------------ one bot, a few questions, its own clock


class PassCase(P2Case):
    def bot_at(self, clock, *, allowance="50.00", publish=True, at_once=1):
        """A bot at shadow whose meter, book and own clock are this clock."""
        self.set_env(
            GLASS_EARTH_P2_NUMERIC="shadow",
            GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD=allowance,
            GLASS_EARTH_PARALLEL_QUESTIONS=str(at_once),
        )
        meter = self.make_meter(dry_run=not publish, clock=clock)
        bot = self.make_bot(publish=publish, skip=False, meter=meter)
        bot.clock = clock
        return bot

    def batch(self, bot, questions, script=None):
        """The live batch alone, on a virtual clock."""
        self.models.forecast_answer = script or Script()
        reports = run_virtual(
            asyncio.wait_for(bot.forecast_questions(questions, return_exceptions=True), RUN_LIMIT_SECONDS),
            VirtualTimeLoop(),
        )
        for report in reports:
            self.assertNotIsInstance(report, BaseException, repr(report))
        return reports

    def run_pass_from(self, began, questions, *, p2_seconds=0, at_once=1, allowance="50.00", script=None):
        """
        A run that began at this moment on a virtual clock: the batch, then the pass in its window
        (main.p2_shadow_window), each P2 call taking p2_seconds. Returns the bot, the pass's line, when each P2 call
        started, when the batch and the pass ended, and the window.
        """
        loop = VirtualTimeLoop()

        def now():
            return began + timedelta(seconds=loop.time())

        bot = self.bot_at(now, allowance=allowance, at_once=at_once)
        self.models.forecast_answer = script or Script()
        starts: list[datetime] = []
        real = general_llm.acompletion

        async def slow_p2(messages, **kwargs):
            if MixAnswers.kind_of(prompt_text(messages)) != "live":
                starts.append(now())
                await asyncio.sleep(p2_seconds)
            return await real(messages, **kwargs)

        start_by, stop_at = main.p2_shadow_window(began)
        ended: dict[str, datetime] = {}

        async def batch_then_pass():
            await bot.forecast_questions(questions, return_exceptions=True)
            ended["batch"] = now()
            line = await bot.p2_shadow_pass(start_by=start_by, stop_at=stop_at)
            ended["pass"] = now()
            return line

        general_llm.acompletion = slow_p2
        try:
            line = run_virtual(asyncio.wait_for(batch_then_pass(), RUN_LIMIT_SECONDS), loop)
        finally:
            general_llm.acompletion = real
        return bot, line, starts, ended, (start_by, stop_at)

    @contextlib.contextmanager
    def fresh_folder(self):
        """A new folder for one run's files, inside the test's own folder."""
        folder = p2_mix._fresh_folder()
        cwd = os.getcwd()
        os.chdir(folder)
        try:
            yield folder
        finally:
            os.chdir(cwd)


def four_questions():
    return [numeric_question(91001 + i) for i in range(4)]


def at(hour, minute, second=0):
    return datetime(2026, 12, 28, hour, minute, second, tzinfo=timezone.utc)


def to_the_second(moment):
    """A virtual moment to the nearest second: the live batch's own awaits take a few virtual microseconds."""
    return (moment + timedelta(milliseconds=500)).replace(microsecond=0)


class PassTests(PassCase):
    def test_the_pass_keeps_its_window(self):
        # A run that begins on its tick (09:07): no call starts after 09:19, 8 minutes before the next run at 09:27,
        # and the pass is stopped at 09:24, 3 minutes before it (rule). Each P2 call here takes its whole time limit.
        with self.fresh_folder():
            bot, line, starts, ended, window = self.run_pass_from(BEGAN, four_questions(), p2_seconds=CALL_LIMIT_SECONDS)
        self.assertEqual(window, (at(9, 19), at(9, 24)))
        self.assertEqual(to_the_second(ended["batch"]), BEGAN)
        self.assertEqual([to_the_second(start) for start in starts], [at(9, 7), at(9, 12), at(9, 17)])
        counts = pass_counts(line)
        self.assertEqual(
            (counts["asked"], counts["used"], counts["skipped"], counts["why"], counts["recorded"], counts["questions"]),
            (3, 3, 1, {"late": 1}, 3, 4),
        )
        self.assertFalse(counts["stopped"])
        self.assertEqual(to_the_second(ended["pass"]), at(9, 22))
        # Calls that never end are cut off at 09:24 and booked at their worst case; the pass says it was stopped.
        for at_once in (1, 8):
            with self.subTest(at_once=at_once), self.fresh_folder():
                bot, line, starts, ended, _ = self.run_pass_from(BEGAN, four_questions(), p2_seconds=3600, at_once=at_once)
                self.assertEqual([to_the_second(start) for start in starts], [at(9, 7)] * min(at_once, 4))
                self.assertEqual(to_the_second(ended["pass"]), at(9, 24))
                counts = pass_counts(line)
                self.assertTrue(counts["stopped"])
                self.assertEqual((counts["asked"], counts["recorded"]), (0, 0))
                lines = [line for line in self.read_jsonl("forecasts/spend.jsonl") if line["event"] == SHADOW_EVENT]
                self.assertEqual([line["outcome"] for line in lines], ["failed (CancelledError)"] * len(starts))
                self.assertEqual([line["cap_basis_usd"] for line in lines], [line["worst_case_usd"] for line in lines])
                self.assertEqual(counts["booked"], shown(booked(lines)))
                self.assertEqual(bot.p2_book.in_flight, Decimal("0"))
        # A run that begins late, at 09:20 or 09:26, has no pass: its window closed at 09:19 (rule).
        for began in (at(9, 20), at(9, 26)):
            with self.subTest(began=began), self.fresh_folder():
                bot, line, starts, ended, _ = self.run_pass_from(began, four_questions())
                self.assertEqual(starts, [])
                self.assertEqual(
                    line,
                    "P2 shadow: no pass in this run (4 question(s) handed over): its window closed at 09:19 UTC, 8 "
                    "minutes before the next scheduled forecast run.",
                )
                self.assertEqual(self.read_jsonl(SHADOW_LEDGER), [])

    def test_nothing_is_asked_while_the_live_meter_rests_its_model(self):
        loop = VirtualTimeLoop()

        def now():
            return BEGAN + timedelta(seconds=loop.time())

        bot = self.bot_at(now)
        self.models.forecast_answer = script = Script()
        model = bot._p2_llms["forecaster_default"].model
        start_by, stop_at = main.p2_shadow_window(BEGAN)

        async def batch_rest_pass():
            await bot.forecast_questions([numeric_question()], return_exceptions=True)
            # A live call to P2's model fails and books a quarter of the cap: the live meter rests the model (spend.py).
            reservation = bot.meter.reserve_call(bot.meter.cap * spend.FAILED_CALL_SHARE, model, "forecast")
            bot.meter.settle_failed(reservation, "RuntimeError")
            self.assertTrue(bot.meter.is_rested(model))
            return await bot.p2_shadow_pass(start_by=start_by, stop_at=stop_at)

        line = run_virtual(asyncio.wait_for(batch_rest_pass(), RUN_LIMIT_SECONDS), loop)
        self.assertEqual([kind for kind, _ in script.calls], ["live"])
        counts = pass_counts(line)
        self.assertEqual(
            (counts["asked"], counts["skipped"], counts["why"], counts["recorded"]), (0, 1, {"stood_down": 1}, 0)
        )
        self.assertEqual([l for l in self.read_jsonl("forecasts/spend.jsonl") if l["event"] == SHADOW_EVENT], [])
        self.assertEqual(self.read_jsonl(SHADOW_LEDGER), [])

    def test_a_failed_shadow_call_never_reaches_the_live_meter(self):
        bot, _, [forecast], _, _ = self.run_shadow(Script(first=RuntimeError("SYNTHETIC failure")))
        model = bot._p2_llms["forecaster_default"].model
        self.assertEqual(bot._p2_stood_down, "RuntimeError")
        self.assertEqual((bot.meter.failed_today, bot.meter.is_failing(model)), (Decimal("0"), False))
        self.assertEqual(bot.alerts.alerts, [])
        [line] = [l for l in self.read_jsonl("forecasts/spend.jsonl") if l["event"] == SHADOW_EVENT]
        self.assertEqual((line["outcome"], line["cap_basis_usd"]), ("failed (RuntimeError)", line["worst_case_usd"]))
        later = self.make_meter(clock=lambda: BEGAN)
        self.assertEqual((later.failed_today, later.is_failing(model)), (Decimal("0"), False))

    def test_the_note_is_sealed_in_its_own_file_box_first(self):
        writes = []
        real = main.append_json_line

        def recording(path, value):
            writes.append(Path(path).as_posix())
            return real(path, value)

        with mock.patch.object(main, "append_json_line", recording):
            bot, _, [forecast], _, line = self.run_shadow(Script())
        self.assertEqual([w for w in writes if w in (SHADOW_LEDGER, SHADOW_BOXES)], [SHADOW_BOXES, SHADOW_LEDGER])
        [sealed] = self.read_jsonl(SHADOW_LEDGER)
        self.assertEqual(tuple(sealed), sl.SEALED_LINE_FIELDS)
        # Each box opens with the key and matches its sealed line (support.sealed_records checks both).
        [record] = self.shadow_records()
        self.assertEqual((record["question_id"], record["p2"]["mode"]), (91001, "shadow"))
        # The ledger has the live record alone, with no note, and its boxes nothing of the shadow's.
        [live] = self.sealed_records()
        self.assertNotIn("p2", live)
        self.assertEqual(len(self.read_jsonl("forecasts/sealed_boxes.jsonl")), 1)
        self.assertEqual(pass_counts(line)["path"], SHADOW_LEDGER)
        # A dry run writes the record unsealed in its own file, and nothing sealed.
        with self.fresh_folder():
            _, _, _, _, line = self.run_shadow(Script(), publish=False)
            [unsealed] = self.read_jsonl(ledger.DRY_RUN_SHADOW_PATH)
            self.assertEqual((unsealed["question_id"], unsealed["dry_run"], unsealed["p2"]["mode"]), (91001, True, "shadow"))
            self.assertFalse(Path(SHADOW_LEDGER).exists() or Path(SHADOW_BOXES).exists())
            self.assertEqual(pass_counts(line)["path"], ledger.DRY_RUN_SHADOW_PATH.as_posix())


# ------------------------------------------------------------ the whole run (main.run) on a fake clock


def spend_line(at_utc: datetime, *, run_mode="tournament", dry_run=False, event="model_call") -> dict:
    """A SYNTHETIC spend line of another run, as the live meter writes one."""
    return {
        "spend_version": 1,
        "recorded_at_utc": at_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "utc_day": at_utc.date().isoformat(),
        "run_mode": run_mode,
        "dry_run": dry_run,
        "event": event,
        "model": "openai/gpt-6.1-terra",
        "outcome": "ok",
        "cost_usd": "0.01",
        "worst_case_usd": "0.02",
        "cap_basis_usd": "0.01",
    }


def key_report(remaining: str) -> dict:
    """A SYNTHETIC OpenRouter key report, as fetch_key_info parses one."""
    return {"data": {"label": "SYNTHETIC", "limit": Decimal("40"), "limit_remaining": Decimal(remaining), "usage": Decimal("0")}}


class RunTests(OfflineTestCase):
    """main.run in test-questions mode on the four SYNTHETIC posts, its clocks and its meter's on a fixed time."""

    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        self.set_env(OPENROUTER_API_KEY=FAKE_KEY, GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT)
        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page

    def run_main(self, now, *, switch="shadow", allowance="50.00", lines=()):
        """One run beginning at this moment; returns what it showed."""
        self.set_env(GLASS_EARTH_P2_NUMERIC=switch or "")
        if allowance is None:
            os.environ.pop("GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD", None)
        else:
            self.set_env(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD=allowance)
        if lines:
            Path("forecasts").mkdir(exist_ok=True)
            Path("forecasts/spend.jsonl").write_text(
                "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
            )
        real_meter = spend.SpendMeter

        def meter(*args, **kwargs):
            kwargs.setdefault("clock", lambda: now)
            return real_meter(*args, **kwargs)

        with (
            mock.patch.object(main, "_utc_now", return_value=now),
            mock.patch.object(main, "SpendMeter", meter),
            contextlib.redirect_stdout(io.StringIO()) as console,
        ):
            reports = main.run(["--mode", "test_questions"])
        self.assertEqual([r for r in reports if isinstance(r, BaseException)], [])
        self.assertEqual(len(self.metaculus.forecasts()), 4)
        return console.getvalue()

    @staticmethod
    def p2_lines(console):
        return [line for line in console.splitlines() if line.startswith("P2 ")]

    def test_the_startup_and_end_lines_state_the_allowance_and_the_days_most(self):
        console = self.run_main(BEGAN, allowance="3.00")
        lines = console.splitlines()
        startup = (
            "P2 numeric: shadow (GLASS_EARTH_P2_NUMERIC): P2 is asked after the run's last live forecast and recorded "
            "apart, never posted. It is paid from its own allowance of US$3.0000 a UTC day "
            "(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), never from the daily cap, so a UTC day may spend up to what the "
            "daily cap allows plus US$3.0000."
        )
        day = (
            "P2 shadow (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD): US$0.0000 of its US$3.0000 allowance spent today, apart "
            "from the daily cap above."
        )
        # At the end of the live work the pass is still to come (review R3-6): its own line gives the day's total.
        before_pass = (
            "P2 shadow (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD): US$0.0000 of its US$3.0000 allowance spent today before "
            "this run's pass, apart from the daily cap above."
        )
        self.assertIn(startup, lines)
        # Beside the daily cap's line at the start and at the end of the run, then the pass's line.
        spend_lines = [i for i, line in enumerate(lines) if line.startswith("Spend (UTC day ")]
        self.assertEqual(len(spend_lines), 2)
        self.assertEqual([lines[i + 1] for i in spend_lines], [day, before_pass])
        [pass_line] = [line for line in lines if PASS_LINE.fullmatch(line)]
        self.assertGreater(lines.index(pass_line), spend_lines[1])
        counts = pass_counts(pass_line)
        self.assertEqual((counts["asked"], counts["recorded"], counts["questions"]), (4, 4, 4))
        self.assertEqual(counts["allowance"], Decimal("3.00"))
        self.assertEqual(counts["today"], counts["booked"])
        self.assertGreater(counts["booked"], Decimal("0"))
        self.assertEqual(counts["path"], SHADOW_LEDGER)
        # Unset, the allowance is 0: P2 asks nothing, and the day spends no more than the cap allows.
        self.metaculus.posts.clear()
        self.models.calls.clear()
        with self.fresh_folder():
            console = self.run_main(BEGAN, allowance=None)
        self.assertIn(
            "P2 numeric: shadow (GLASS_EARTH_P2_NUMERIC): P2 is asked after the run's last live forecast and recorded "
            "apart, never posted. Its allowance (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD) is unset or 0, so P2 asks "
            "nothing and a UTC day spends no more than the daily cap allows.",
            console.splitlines(),
        )
        counts = pass_counts(next(line for line in console.splitlines() if PASS_LINE.fullmatch(line)))
        self.assertEqual((counts["asked"], counts["skipped"], counts["why"]), (0, 4, {"allowance": 4}))
        self.assertEqual(p2_calls(self.models), [])

    def test_off_and_true_show_the_shadows_part_only_when_today_has_one(self):
        # Switch off, no shadow line today: no shadow line in the log.
        console = self.run_main(BEGAN, switch="", allowance="3.00")
        self.assertEqual([line for line in self.p2_lines(console) if line.startswith("P2 shadow")], [])
        # Today has a shadow line (the switch was at shadow earlier today): said beside the cap, which leaves it out.
        self.metaculus.posts.clear()
        shadow_line = dict(spend_line(at(8, 0)), event=SHADOW_EVENT, cap_basis_usd="0.50", p2_shadow_allowance_usd="3.00")
        with self.fresh_folder():
            console = self.run_main(BEGAN, switch="true", allowance="junk", lines=[shadow_line])
        day = (
            "P2 shadow (p2_shadow_call lines): US$0.5000 spent today on its own allowance "
            "(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), apart from the daily cap above."
        )
        lines = console.splitlines()
        spend_lines = [i for i, line in enumerate(lines) if line.startswith("Spend (UTC day ")]
        self.assertEqual([lines[i + 1] for i in spend_lines], [day, day])
        self.assertIn("Spend (UTC day 2026-12-28): US$0.0000 of the", lines[spend_lines[0]])
        self.assertEqual([line for line in lines if line.startswith("P2 shadow:")], [])

    def test_the_run_takes_the_window_from_when_it_began(self):
        for began, passes in ((at(9, 7), True), (at(9, 20), False), (at(9, 26), False)):  # rule
            with self.subTest(began=began), self.fresh_folder():
                self.metaculus.posts.clear()
                self.models.calls.clear()
                console = self.run_main(began)
                if passes:
                    self.assertEqual(pass_counts(next(l for l in self.p2_lines(console) if PASS_LINE.fullmatch(l)))["asked"], 4)
                else:
                    self.assertIn(
                        "P2 shadow: no pass in this run (4 question(s) handed over): its window closed at 09:19 UTC, 8 "
                        "minutes before the next scheduled forecast run.",
                        console.splitlines(),
                    )
                    self.assertEqual(p2_calls(self.models), [])

    def test_no_pass_after_a_run_that_ended_under_ten_minutes_before(self):
        guard = (
            "P2 shadow: no pass in this run (4 question(s) handed over): another live forecast run spent under 10 "
            "minutes before this run began, so the next run may already be waiting."
        )
        cases = (
            ("a live line 5 minutes before", [spend_line(at(9, 2))], False),
            ("a live line exactly 10 minutes before", [spend_line(at(8, 57))], False),
            ("a live line 10 minutes and 1 second before", [spend_line(at(8, 56, 59))], True),
            ("a dry run's line", [spend_line(at(9, 2), dry_run=True)], True),
            ("a shadow line", [dict(spend_line(at(9, 2)), event=SHADOW_EVENT, p2_shadow_allowance_usd="50.00")], True),
            ("another run mode's line", [spend_line(at(9, 2), run_mode="metaculus_cup")], True),
        )
        for name, lines, passes in cases:
            with self.subTest(name), self.fresh_folder():
                self.metaculus.posts.clear()
                self.models.calls.clear()
                console = self.run_main(BEGAN, lines=lines)
                if passes:
                    self.assertNotIn(guard, console.splitlines())
                    self.assertTrue(p2_calls(self.models))
                else:
                    self.assertIn(guard, console.splitlines())
                    self.assertEqual(p2_calls(self.models), [])

    def test_no_pass_when_the_keys_credit_is_low(self):
        low = "P2 shadow: no pass in this run (4 question(s) handed over): the key's credit is low."
        for remaining, passes in (("1.00", False), ("20.00", True), (None, True)):  # None: OpenRouter did not answer
            with self.subTest(remaining=remaining), self.fresh_folder():
                self.metaculus.posts.clear()
                self.models.calls.clear()
                self.openrouter_key.report = None if remaining is None else key_report(remaining)
                console = self.run_main(BEGAN)
                self.assertEqual(low in console.splitlines(), not passes)
                self.assertEqual(bool(p2_calls(self.models)), passes)

    def test_a_failure_in_the_pass_leaves_the_run_as_it_was(self):
        for error in (RuntimeError("SYNTHETIC failure"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__), self.fresh_folder():
                self.metaculus.posts.clear()

                async def failing(bot, **kwargs):
                    raise error

                with mock.patch.object(main.GlassEarthBot, "p2_shadow_pass", failing), self.assertLogs("main", "WARNING"):
                    console = self.run_main(BEGAN)
                self.assertIn(
                    f"P2 shadow: the pass stopped ({type(error).__name__}); every live forecast of this run stands.",
                    console.splitlines(),
                )

    @contextlib.contextmanager
    def fresh_folder(self):
        folder = p2_mix._fresh_folder()
        cwd = os.getcwd()
        os.chdir(folder)
        try:
            yield folder
        finally:
            os.chdir(cwd)


# ------------------------------------------------------------ the schedule


class ScheduleTests(unittest.TestCase):
    def test_the_start_minutes_match_the_workflows_cron(self):
        text = (ROOT / ".github" / "workflows" / "run_bot_on_tournament.yaml").read_text(encoding="utf-8")
        [cron] = re.findall(r'cron:\s*"([^"]+)"', text)
        self.assertEqual(tuple(int(m) for m in cron.split()[0].split(",")), run_budget.FORECAST_START_MINUTES)
        windows = {
            at(9, 7): (at(9, 19), at(9, 24)),
            at(9, 20): (at(9, 19), at(9, 24)),
            at(9, 26, 59): (at(9, 19), at(9, 24)),
            at(9, 27): (at(9, 39), at(9, 44)),
            at(9, 47, 30): (at(9, 59), at(10, 4)),
            at(23, 50): (datetime(2026, 12, 28, 23, 59, tzinfo=timezone.utc), datetime(2026, 12, 29, 0, 4, tzinfo=timezone.utc)),
        }
        for began, window in windows.items():
            with self.subTest(began=began):
                self.assertEqual(main.p2_shadow_window(began), window)
        with self.assertRaises(ValueError):
            run_budget.next_forecast_start(datetime(2026, 12, 28, 9, 7))


if __name__ == "__main__":
    unittest.main()
