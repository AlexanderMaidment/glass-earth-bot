"""
The daily cap's two parts (spend.py, SIDE_ALLOWANCE_ENV).

A forecast run and a side run (learning loop, test bot, Cup) can be going at
the same time on GitHub: their workflows are in two concurrency groups. Each
reads the committed spend log once, at its start, so neither sees what the
other spends while both run, and with one total they can pass the cap between
them. So each kind of run has its own part of the cap: side runs the side
allowance, forecast runs the cap less it. Each part holds by itself, so the
two cannot pass the cap together, whatever the timing. All questions, answers
and costs are SYNTHETIC; nothing reaches the network, and every meter here
that is tested alone runs on a clock the test sets.
"""

import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase  # first: it puts the bot's folder on the path

import spend
from test_bot_batch import TYPICAL_COSTS, binary_post

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
OPUS = "openrouter/anthropic/claude-opus-5.5"
CAP = Decimal("4.00")
SIDE = Decimal("0.30")
CALL = Decimal("0.05")
FORECAST_GROUP = "glass-earth-forecast"
SIDE_GROUP = "glass-earth-model-spend"
PASSES_THE_SETTING = "GLASS_EARTH_SIDE_ALLOWANCE_USD: ${{ vars.GLASS_EARTH_SIDE_ALLOWANCE_USD }}"


class SplitCase(unittest.TestCase):
    """A committed spend log in an empty folder, and a clock the test sets."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.committed = self.folder / "spend.jsonl"
        self.now = datetime(2026, 11, 3, 4, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self._tmp.cleanup()

    def meter(self, run_mode, *, cap="4.00", reserve="0", side_allowance=SIDE, path=None):
        path = path or self.committed
        return spend.SpendMeter(
            cap=Decimal(cap),
            reserve=Decimal(reserve),
            log_path=path,
            read_paths=[path],
            run_mode=run_mode,
            dry_run=False,
            clock=lambda: self.now,
            side_allowance=side_allowance,
        )

    def line(self, run_mode, amount, **more):
        """One SYNTHETIC call of today in the log, booked at this amount."""
        record = {
            "utc_day": spend.utc_day(self.now),
            "event": "model_call",
            "outcome": "ok",
            "cap_basis_usd": amount,
            **more,
        }
        if run_mode is not None:
            record["run_mode"] = run_mode
        return record

    def write(self, *lines):
        self.committed.write_text(
            "".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines),
            encoding="utf-8",
        )

    def booked_today(self, kind=None):
        """What the committed log shows booked today: in all, or by forecast runs (False) or side runs (True)."""
        total = Decimal("0")
        for text in self.committed.read_text(encoding="utf-8").splitlines():
            record = json.loads(text)
            if record["utc_day"] != spend.utc_day(self.now):
                continue
            if kind is None or spend.is_side_run(record["run_mode"]) == kind:
                total += Decimal(record["cap_basis_usd"])
        return total


class Run:
    """
    One SYNTHETIC run on GitHub: it reads the committed spend log once, at
    its start, spends against its own copy, and commits its own lines at its
    end. So a run that starts before another has committed cannot see what
    that one has spent.
    """

    def __init__(self, case, name, run_mode, side_allowance):
        self.case = case
        self.path = case.folder / name / "spend.jsonl"
        self.path.parent.mkdir()
        if case.committed.exists():
            shutil.copyfile(case.committed, self.path)
        self.seen = len(self._lines())
        self.meter = case.meter(run_mode, side_allowance=side_allowance, path=self.path)

    def _lines(self):
        return self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []

    def spend(self, at_most=None):
        """Calls of US$0.05, each booked in full, until one is refused (or at_most is booked)."""
        booked = Decimal("0")
        while at_most is None or booked < at_most:
            try:
                reservation = self.meter.reserve_call(CALL, OPUS, "forecaster")
            except spend.SpendCapReached:
                break
            self.meter.settle(reservation, spend.CallUsage(100, 100, 0, CALL))
            booked += CALL
        return booked

    def commit(self):
        with open(self.case.committed, "a", encoding="utf-8", newline="\n") as log:
            for text in self._lines()[self.seen :]:
                log.write(text + "\n")


class TwoRunsAtOnceTests(SplitCase):
    def a_day_of_overlapping_runs(self, side_allowance):
        """
        Forecast runs and side runs through one UTC day, overlapping each
        other, every run spending all it is allowed. Runs of one kind never
        overlap, as their concurrency group makes sure.
        """
        # Both start on an empty log and spend a little.
        forecast_1 = Run(self, "forecast_1", "tournament", side_allowance)
        side_1 = Run(self, "side_1", "learning_loop", side_allowance)
        forecast_1.spend(at_most=Decimal("1.00"))
        side_1.spend(at_most=Decimal("0.10"))
        forecast_1.commit()
        # The next forecast run sees the first one, not the side run still going.
        forecast_2 = Run(self, "forecast_2", "tournament", side_allowance)
        side_1.spend()
        side_1.commit()
        # The next side run sees both ended runs, not the forecast run still going.
        side_2 = Run(self, "side_2", "test_questions", side_allowance)
        forecast_2.spend()
        side_2.spend()
        forecast_2.commit()
        side_2.commit()
        # One more of each, which see everything.
        forecast_3 = Run(self, "forecast_3", "tournament", side_allowance)
        side_3 = Run(self, "side_3", "metaculus_cup", side_allowance)
        forecast_3.spend()
        side_3.spend()
        forecast_3.commit()
        side_3.commit()

    def test_with_the_split_runs_going_at_once_cannot_pass_the_cap(self):
        self.a_day_of_overlapping_runs(SIDE)
        self.assertEqual(self.booked_today(kind=False), CAP - SIDE)
        self.assertEqual(self.booked_today(kind=True), SIDE)
        self.assertEqual(self.booked_today(), CAP)

    def test_with_one_total_the_same_runs_pass_the_cap(self):
        # What the split is for: without it each run fills the cap it sees.
        self.a_day_of_overlapping_runs(None)
        self.assertGreater(self.booked_today(), CAP)
        self.assertEqual(self.booked_today(), 2 * CAP)


class PartTests(SplitCase):
    def test_a_call_must_fit_in_the_part_and_in_the_whole_cap(self):
        self.write(self.line("tournament", "3.60"), self.line("learning_loop", "0.05"))
        forecast = self.meter("tournament")
        self.assertEqual((forecast.part_cap, forecast.part_spent_today), (Decimal("3.70"), Decimal("3.60")))
        self.assertEqual(forecast.spent_today, Decimal("3.65"))
        self.assertTrue(forecast.can_afford(Decimal("0.10")))
        self.assertFalse(forecast.can_afford(Decimal("0.11")))
        self.assertEqual(forecast.remaining(), Decimal("0.10"))
        side = self.meter("learning_loop")
        self.assertEqual((side.part_cap, side.part_spent_today), (Decimal("0.30"), Decimal("0.05")))
        self.assertTrue(side.can_afford(Decimal("0.25")))
        self.assertFalse(side.can_afford(Decimal("0.26")))
        with self.assertRaises(spend.SpendCapReached) as refused:
            side.reserve_call(Decimal("0.26"), OPUS, "worst_miss_review")
        self.assertIn("of the US$0.3000 of it that side runs may spend", str(refused.exception))
        # Every run mode that is not a forecast run's is a side run's.
        for mode in ("metaculus_cup", "test_questions", "market_pulse", "learning_loop", "unknown"):
            self.assertEqual(self.meter(mode).part_cap, Decimal("0.30"), mode)

    def test_the_whole_cap_still_holds_when_the_other_kind_spent_more_than_its_part(self):
        # The allowance was larger earlier in the day, or the split was off.
        self.write(self.line("tournament", "3.20"), self.line("test_questions", "1.00"))
        forecast = self.meter("tournament")
        self.assertEqual(forecast.part_spent_today, Decimal("3.20"))
        self.assertFalse(forecast.can_afford(Decimal("0.01")))
        self.assertFalse(self.meter("learning_loop").can_afford(Decimal("0.01")))

    def test_a_line_whose_run_mode_or_text_cannot_be_read_counts_in_both_parts(self):
        self.write(self.line(None, "0.10"), "{ not a spend line", self.line("tournament", "0.20"))
        lost = spend.UNREADABLE_LINE_COUNTS_AS_USD
        self.assertEqual(self.meter("tournament").part_spent_today, Decimal("0.30") + lost)
        self.assertEqual(self.meter("learning_loop").part_spent_today, Decimal("0.10") + lost)
        self.assertEqual(self.meter("learning_loop").spent_today, Decimal("0.30") + lost)

    def test_a_side_run_is_not_starved_by_the_reserve(self):
        # Forecast runs have spent their whole part; the side runs' part is untouched.
        self.write(self.line("tournament", "3.70"))
        side = self.meter("learning_loop", reserve="1.60")
        self.assertEqual(side.reserve, Decimal("0"))
        self.assertTrue(side.can_afford(Decimal("0.05"), keep_free=side.reserve))
        # With one total the same check, as the learning loop makes it, finds no room.
        one_total = self.meter("learning_loop", reserve="1.60", side_allowance=None)
        self.assertFalse(one_total.can_afford(Decimal("0.05"), keep_free=one_total.reserve))
        # A forecast run keeps its reserve, within its own part.
        self.assertEqual(self.meter("tournament", reserve="1.60").reserve, Decimal("1.60"))
        self.assertEqual(self.meter("tournament", cap="1.00", reserve="0.90").reserve, Decimal("0.70"))

    def test_a_question_that_has_started_may_finish_past_its_part_by_its_allowance_only(self):
        self.write(self.line("tournament", "3.60"))
        forecast = self.meter("tournament")
        with forecast.question_running(reservation=Decimal("0.10"), worst_case=Decimal("0.30")) as allowance:
            self.assertEqual(allowance, Decimal("0.20"))
            first = forecast.reserve_call(Decimal("0.25"), OPUS, "forecaster")
            self.assertEqual(first.over_cap_allowance, Decimal("0.20"))
            with self.assertRaises(spend.SpendCapReached):
                forecast.reserve_call(Decimal("0.10"), OPUS, "forecaster")
            forecast.settle(first, spend.CallUsage(100, 100, 0, Decimal("0.25")))
        self.assertEqual(forecast.part_spent_today, Decimal("3.85"))
        self.assertFalse(forecast.can_afford(Decimal("0.01")))

    def test_the_parts_start_again_on_the_next_utc_day(self):
        side = self.meter("learning_loop")
        whole_part = side.reserve_call(Decimal("0.30"), OPUS, "worst_miss_review")
        side.settle(whole_part, spend.CallUsage(1, 1, 0, Decimal("0.30")))
        self.assertFalse(side.can_afford(Decimal("0.01")))
        self.now += timedelta(days=1)
        self.assertTrue(side.can_afford(Decimal("0.30")))
        self.assertEqual(side.part_spent_today, Decimal("0"))

    def test_the_sizes_of_the_parts(self):
        # An allowance above the cap gives side runs the whole cap and forecast runs nothing.
        self.assertEqual(self.meter("learning_loop", cap="0.20").part_cap, Decimal("0.20"))
        self.assertFalse(self.meter("tournament", cap="0.20").can_afford(Decimal("0.01")))
        # Zero gives side runs nothing and forecast runs the whole cap.
        self.assertFalse(self.meter("learning_loop", side_allowance=Decimal("0")).can_afford(Decimal("0.01")))
        self.assertEqual(self.meter("tournament", side_allowance=Decimal("0")).part_cap, CAP)
        # None is one total for every run, as before the split.
        one_total = self.meter("learning_loop", side_allowance=None)
        self.assertEqual((one_total.part_cap, one_total.counted_today), (CAP, one_total.spent_today))
        for bad in (0.3, "0.30", 1):
            with self.assertRaises(TypeError, msg=repr(bad)):
                self.meter("tournament", side_allowance=bad)
        for bad in (Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.meter("tournament", side_allowance=bad)

    def test_the_log_and_the_run_say_which_part(self):
        side = self.meter("learning_loop")
        side.settle(side.reserve_call(CALL, OPUS, "worst_miss_review"), spend.CallUsage(1, 1, 0, CALL))
        record = json.loads(self.committed.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((record["daily_cap_usd"], record["part_cap_usd"]), ("4.00", "0.30"))
        self.assertIn("side runs may spend US$0.3000 a day and have spent US$0.0500", side.summary_line())
        self.assertIn("forecast runs may spend US$3.7000", side.describe_split())
        self.assertIn("This is one of the side runs.", side.describe_split())
        self.assertIn("This is one of the forecast runs.", self.meter("tournament").describe_split())
        one_total = self.meter("learning_loop", side_allowance=None)
        one_total.settle(one_total.reserve_call(CALL, OPUS, "worst_miss_review"), spend.CallUsage(1, 1, 0, CALL))
        self.assertNotIn("part_cap_usd", json.loads(self.committed.read_text(encoding="utf-8").splitlines()[-1]))
        self.assertNotIn("may spend", one_total.summary_line())
        self.assertIn("one total", one_total.describe_split())


class SettingTests(OfflineTestCase):
    def test_the_setting_is_an_amount_off_or_the_default(self):
        self.assertEqual(spend.side_allowance_from_env(), Decimal("0.30"))
        for raw, expected in (("", "0.30"), ("  ", "0.30"), (" 1.50 ", "1.50"), ("0", "0")):
            self.set_env(GLASS_EARTH_SIDE_ALLOWANCE_USD=raw)
            expected = Decimal(expected)
            self.assertEqual(spend.side_allowance_from_env(), expected, repr(raw))
        for raw in ("off", " OFF "):
            self.set_env(GLASS_EARTH_SIDE_ALLOWANCE_USD=raw)
            self.assertIsNone(spend.side_allowance_from_env(), repr(raw))
        for bad in ("-0.10", "thirty cents", "NaN", "on"):
            self.set_env(GLASS_EARTH_SIDE_ALLOWANCE_USD=bad)
            with self.assertRaises(ValueError, msg=bad) as error:
                spend.side_allowance_from_env()
            self.assertIn("GLASS_EARTH_SIDE_ALLOWANCE_USD", str(error.exception))


class WorkflowTests(unittest.TestCase):
    """The run modes in spend.py and the workflows' concurrency groups say the same thing."""

    def spending_workflows(self):
        """Per workflow that can spend on models: (its concurrency group, the run modes it runs, its text)."""
        import main

        default_mode = main.build_arg_parser().get_default("mode")
        found = {}
        for path in sorted(WORKFLOWS.glob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            modes = set()
            for command in re.findall(r"uv run [^\n]*", text):
                if "scripts/learning_loop.py" in command:
                    modes.add("learning_loop")
                elif "main.py" in command and "--list-only" not in command:
                    named = re.search(r"--mode (\S+)", command)
                    modes.add(named.group(1) if named else default_mode)
            if modes:
                groups = re.findall(r"^\s*group:\s*(\S+)\s*$", text, re.M)
                self.assertEqual(len(groups), 1, path.name)
                found[path.name] = (groups[0], modes, text)
        return found

    def test_forecast_run_modes_are_in_the_forecast_group_and_every_other_in_the_side_group(self):
        workflows = self.spending_workflows()
        self.assertEqual(
            set(workflows),
            {"run_bot_on_tournament.yaml", "run_bot_on_metaculus_cup.yaml", "test_bot.yaml", "learning_loop.yaml"},
        )
        for name, (group, modes, _) in workflows.items():
            if modes <= spend.FORECAST_RUN_MODES:
                self.assertEqual(group, FORECAST_GROUP, name)
            else:
                # No workflow may mix the two kinds, or be in a third group.
                self.assertFalse(modes & spend.FORECAST_RUN_MODES, name)
                self.assertEqual(group, SIDE_GROUP, name)
        in_forecast_group = [name for name, (group, _, _) in workflows.items() if group == FORECAST_GROUP]
        self.assertEqual(in_forecast_group, ["run_bot_on_tournament.yaml"])
        # The learning loop's meter is a side run's.
        source = (WORKFLOWS.parent.parent / "scripts" / "learning_loop.py").read_text(encoding="utf-8")
        self.assertIn('run_mode="learning_loop"', source)
        self.assertTrue(spend.is_side_run("learning_loop"))

    def test_every_spending_workflow_passes_the_setting_and_reads_the_latest_spend_log(self):
        for name, (_, _, text) in self.spending_workflows().items():
            self.assertIn(PASSES_THE_SETTING, text, name)
            self.assertIn("cancel-in-progress: false", text, name)
            # A run that waited behind another of its kind must read the log that one committed.
            checkout = text[text.index("uses: actions/checkout@") :]
            checkout = checkout[: checkout.index("- uses:")]
            self.assertIn("ref: ${{ github.ref_name }}", checkout, name)


class InARunTests(OfflineTestCase):
    """main.py as the workflows run it: five SYNTHETIC questions at typical costs."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-split-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_DAILY_CAP_USD="5.00",
        )
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [binary_post(n) for n in range(1, 6)],
        }
        self.models.cost_by_model = dict(TYPICAL_COSTS)

    def run_main(self, *arguments):
        import main

        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run(list(arguments))
                stop = None
            except SystemExit as error:
                stop = error
        return console.getvalue(), stop

    def skipped_by_the_cap(self):
        return [r for r in self.read_jsonl("forecasts/spend.jsonl") if r["event"] == "question_skipped"]

    def test_a_test_bot_run_forecasts_what_fits_in_the_side_allowance(self):
        # One question's reservation (US$0.27) fits in US$0.30; after its
        # SYNTHETIC cost the next one's does not.
        console, _ = self.run_main("--mode", "test_questions")
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertEqual(len(self.skipped_by_the_cap()), 4)
        self.assertIn("This is one of the side runs.", console)
        lines = self.read_jsonl("forecasts/spend.jsonl")
        self.assertEqual({r["run_mode"] for r in lines}, {"test_questions"})
        self.assertLessEqual(sum(Decimal(r["cap_basis_usd"]) for r in lines), Decimal("0.30"))

    def test_a_larger_allowance_for_the_day_lets_the_test_bot_run_through(self):
        self.set_env(GLASS_EARTH_SIDE_ALLOWANCE_USD="2.00")
        self.run_main("--mode", "test_questions")
        self.assertEqual(len(self.metaculus.forecasts()), 5)
        self.assertEqual(self.skipped_by_the_cap(), [])

    def test_a_forecast_run_spends_from_the_rest_of_the_cap(self):
        # Side runs have used their part today; the forecast run is not held up by it.
        Path("forecasts").mkdir()
        today = spend.utc_day(datetime.now(timezone.utc))
        earlier = {"utc_day": today, "event": "model_call", "run_mode": "learning_loop", "cap_basis_usd": "0.30"}
        Path("forecasts/spend.jsonl").write_text(json.dumps(earlier) + "\n", encoding="utf-8")
        console, _ = self.run_main()
        self.assertEqual(len(self.metaculus.forecasts()), 5)
        self.assertEqual(self.skipped_by_the_cap(), [])
        self.assertIn("This is one of the forecast runs.", console)
        self.assertIn("forecast runs may spend US$4.7000 of it a UTC day", console)

    def test_a_forecast_run_stops_at_its_part_not_at_the_whole_cap(self):
        # A cap of US$0.84 leaves forecast runs US$0.54. A question costs
        # about US$0.12 here (SYNTHETIC) and needs US$0.27 left to start, so
        # three start (0.27, 0.39 and 0.50 of the 0.54) and the fourth does not.
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="0.84", GLASS_EARTH_HIGH_VALUE_RESERVE_USD="0")
        self.run_main()
        booked = sum(Decimal(r["cap_basis_usd"]) for r in self.read_jsonl("forecasts/spend.jsonl"))
        self.assertLessEqual(booked, Decimal("0.54"))
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertGreaterEqual(len(self.skipped_by_the_cap()), 2)

    def test_with_the_split_off_the_same_forecast_run_has_the_whole_cap(self):
        self.set_env(
            GLASS_EARTH_DAILY_CAP_USD="0.84",
            GLASS_EARTH_HIGH_VALUE_RESERVE_USD="0",
            GLASS_EARTH_SIDE_ALLOWANCE_USD="off",
        )
        console, _ = self.run_main()
        self.assertIn("one total for every run", console)
        self.assertEqual(len(self.metaculus.forecasts()), 5)
        self.assertEqual(self.skipped_by_the_cap(), [])

    def test_a_setting_the_bot_cannot_use_stops_the_run_before_it_spends(self):
        self.set_env(GLASS_EARTH_SIDE_ALLOWANCE_USD="a third")
        _, stop = self.run_main()
        self.assertTrue(
            str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_SIDE_ALLOWANCE_USD")
        )
        self.assertEqual(self.models.calls, [])


if __name__ == "__main__":
    unittest.main()
