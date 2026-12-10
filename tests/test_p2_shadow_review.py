"""
The P2 shadow (B) review's findings, round 1, one class each, as the reviewers wrote them and fixed: R1-2, R2-1,
R2-2, R2-3, R3-1, R3-2, R3-3, R3-4, R3-5 and R3-6. R1-1 (the pass's window against the Cloudflare Worker's runs) and
R1-3 (calls dearer than their reserved worst case) wait for Alex's call and are not here.

Fake models, a fake Metaculus, a fake OpenRouter key and fake or virtual clocks: nothing here waits on the real clock,
depends on the time of day, spends or leaves this computer. Every amount, question and answer is SYNTHETIC unless it
is labelled (rule).
"""

import contextlib
import faulthandler
import io
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import FAKE_LEDGER_KEY_TEXT, REPO, OfflineTestCase, load_fixture  # isort: skip

import ledger
import main
import p2_mix
import p2_numeric
import spend
from test_p2_review import _f1_replay
from test_p2_shadow_pass import BEGAN, PassCase, pass_counts, PASS_LINE
from test_p2_shadow_setting import stop_text
from test_p2_wiring import P2Case, Script, numeric_question
from test_shadow_allowance import DAY, PROMPT, ShadowBookCase, live_line, shadow_line

HARD_LIMIT_SECONDS = 600
NAME = spend.SHADOW_ALLOWANCE_ENV
WORKFLOW = REPO / ".github" / "workflows" / "run_bot_on_tournament.yaml"
FAKE_KEY = "sk-or-synthetic-shadow-review-key"
# A line of the spend log cut off as it was written (SYNTHETIC).
TORN = '{"event": "p2_shadow_call", "utc_day": "2026-12-28", "cap_basis_usd": '


def setUpModule():
    faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def unknown_text(path: Path) -> str:
    """What the shadow's book says of a day whose spending is unknown (spend.ShadowAllowance.refresh_day)."""
    return f"{path} cannot be read, so what P2's shadow spent today is unknown."


class RunCase(OfflineTestCase):
    """main.run in test-questions mode on the four SYNTHETIC posts, as tests/test_p2_shadow_pass.py RunTests."""

    def setUp(self):
        super().setUp()
        self.set_env(OPENROUTER_API_KEY=FAKE_KEY, GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT)
        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page

    def run_main(self, began, *, switch, allowance="3.00", meter_clock=None, after_banner=None, log_text=None):
        """
        One run beginning at this moment, in a fresh folder. log_text: forecasts/spend.jsonl as it is before the run.
        after_banner: done once the run has printed its summary banner, before its last lines. Returns (what
        main.run raised or None, whether the alert book was finished, what the run showed).
        """
        self.set_env(GLASS_EARTH_P2_NUMERIC=switch, **{NAME: allowance})
        self.metaculus.posts.clear()
        self.models.calls.clear()
        folder = p2_mix._fresh_folder()
        cwd = os.getcwd()
        os.chdir(folder)
        if log_text is not None:
            Path("forecasts").mkdir(exist_ok=True)
            Path("forecasts/spend.jsonl").write_text(log_text, encoding="utf-8")
        real_meter = spend.SpendMeter

        def meter(*args, **kwargs):
            kwargs.setdefault("clock", meter_clock or (lambda: began))
            return real_meter(*args, **kwargs)

        real_banner = main.print_run_summary_banner

        def banner(*args, **kwargs):
            real_banner(*args, **kwargs)
            if after_banner is not None:
                after_banner()

        finished = []
        real_finish = main.AlertBook.finish

        def finish(book, *args, **kwargs):
            finished.append(True)
            return real_finish(book, *args, **kwargs)

        raised = None
        try:
            with (
                mock.patch.object(main, "_utc_now", return_value=began),
                mock.patch.object(main, "SpendMeter", meter),
                mock.patch.object(main, "print_run_summary_banner", banner),
                mock.patch.object(main.AlertBook, "finish", finish),
                contextlib.redirect_stdout(io.StringIO()) as console,
            ):
                try:
                    main.run(["--mode", "test_questions"])
                except BaseException as error:  # noqa: BLE001 - the test says what got out
                    raised = error
        finally:
            os.chdir(cwd)
        return raised, bool(finished), console.getvalue()

    @staticmethod
    def beside_the_cap(console: str) -> list[str]:
        """The line after each of the daily cap's lines (at the start and at the end of the live work)."""
        lines = console.splitlines()
        return [lines[i + 1] for i, line in enumerate(lines) if line.startswith("Spend (UTC day ")]


# ------------------------------------------------------------ R1-2


class R1_2_TheEndOfRunDayLineNeverStopsTheRun(RunCase):
    """
    The end of run's shadow line re-read the log once the UTC day had turned, and raised out of main.run when it
    could not, after the posts but before the alert book and the credit check ended (house rule 4).
    """

    def test_a_log_that_cannot_be_read_when_the_day_turns_leaves_the_run_as_off(self):
        began = datetime(2026, 12, 28, 23, 50, tzinfo=timezone.utc)
        for switch in ("", "shadow"):
            with self.subTest(switch=switch or "off"):
                turned = []

                def meter_clock():
                    return datetime(2026, 12, 29, 0, 2, tzinfo=timezone.utc) if turned else began

                def turn_and_spoil():
                    # The UTC day turns and forecasts/spend.jsonl cannot be read: it becomes a folder (an OSError).
                    turned.append(True)
                    Path("forecasts").mkdir(exist_ok=True)
                    Path("forecasts/spend.jsonl").mkdir()

                with self.assertLogs(level="WARNING") if switch else contextlib.nullcontext():
                    raised, finished, console = self.run_main(
                        began, switch=switch, meter_clock=meter_clock, after_banner=turn_and_spoil
                    )
                    self.assertIsNone(raised, repr(raised))
                    self.assertTrue(finished)
                    self.assertEqual(len(self.metaculus.forecasts()), 4)
                    if switch:
                        path = spend.SPEND_LOG_PATH
                        self.assertEqual(
                            self.beside_the_cap(console)[-1],
                            f"P2 shadow ({NAME}): {unknown_text(path)} It calls nothing more in this run.",
                        )

    def test_a_day_line_that_fails_is_said_and_the_run_ends_as_it_would_have(self):
        def failing(book, **kwargs):
            raise RuntimeError("SYNTHETIC failure")

        with mock.patch.object(spend.ShadowAllowance, "day_line", failing), self.assertLogs("main", "WARNING"):
            raised, finished, console = self.run_main(BEGAN, switch="shadow")
            self.assertIsNone(raised, repr(raised))
            self.assertTrue(finished)
            self.assertEqual(len(self.metaculus.forecasts()), 4)
            self.assertEqual(
                self.beside_the_cap(console)[-1],
                "P2 shadow: its day line could not be made (RuntimeError); every live forecast of this run stands.",
            )
        # The pass still runs after it.
        [line] = [line for line in console.splitlines() if PASS_LINE.fullmatch(line)]
        self.assertEqual(pass_counts(line)["asked"], 4)


# ------------------------------------------------------------ R2-1


class R2_1_APaidShadowCallKeepsItsLine(ShadowBookCase):
    """
    A call reserved before midnight UTC whose answer came after it, when a log the book reads could not be read:
    the book raised in place of the answer, wrote no line and left the call in flight, so the money was spent and
    no later run could count it.
    """

    def book_across_midnight(self):
        self.now = datetime(2026, 12, 28, 23, 59, 30, tzinfo=timezone.utc)
        other = Path("forecasts/dry_run/spend.jsonl")  # the second log a run reads off GitHub (spend_log_paths)
        book = spend.ShadowAllowance(
            allowance=Decimal("3.00"),
            log_path=self.path,
            read_paths=[self.path, other],
            run_mode="tournament",
            dry_run=False,
            clock=lambda: self.now,
        )
        self.current_book = book
        other.mkdir(parents=True)  # from now on it cannot be read as a file (an OSError)
        self.clock_moves = timedelta(seconds=60)  # the answer comes at 00:00:30 UTC, on a new day
        return book, other

    def test_a_call_that_answers_after_the_day_turned_keeps_its_answer_and_its_line(self):
        book, other = self.book_across_midnight()
        llm = self.llm(book)
        with self.assertLogs("spend", "WARNING"):
            [answer] = self.ask(llm)
            self.assertIsInstance(answer, str)
        self.assertEqual(len(self.models.calls), 1)
        [line] = self.lines()
        self.assertEqual((line["event"], line["utc_day"], line["outcome"]), (spend.SHADOW_CALL_EVENT, "2026-12-29", "ok"))
        self.assertEqual(Decimal(line["cap_basis_usd"]), Decimal("0.05"))
        self.assertEqual(book.in_flight, Decimal("0"))
        self.assertEqual(book.day_unknown, unknown_text(other))
        # The new day's spending is unknown: every later call is refused before it is made, and its lines say so.
        self.clock_moves = timedelta(0)
        [refused] = self.ask(llm)
        self.assertIsInstance(refused, spend.ShadowAllowanceReached)
        self.assertIn(unknown_text(other), str(refused))
        self.assertEqual((len(self.models.calls), len(self.lines()), book.refused), (1, 1, 1))
        self.assertFalse(book.can_hold(Decimal("0.0001")))
        self.assertEqual(book.day_line(), f"P2 shadow ({NAME}): {unknown_text(other)} It calls nothing more in this run.")

    def test_a_call_that_fails_after_the_day_turned_keeps_its_own_error_and_its_line(self):
        book, _ = self.book_across_midnight()
        llm = self.llm(book)
        worst = llm.worst_case_for_prompt(PROMPT)
        self.fail_with = RuntimeError("SYNTHETIC outage")
        with self.assertLogs("spend", "WARNING"):
            [failed] = self.ask(llm)
            self.assertIs(type(failed), RuntimeError, repr(failed))
        self.assertEqual(str(failed), "SYNTHETIC outage")
        [line] = self.lines()
        self.assertEqual((line["outcome"], Decimal(line["cap_basis_usd"])), ("failed (RuntimeError)", worst))
        self.assertEqual(book.in_flight, Decimal("0"))


# ------------------------------------------------------------ R2-2


class R2_2_TheAllowanceIsReadInPlainDigitsOnly(unittest.TestCase):
    """The allowance took '3_00' as US$300, '1e3' as US$1000 and other scripts' digits, with no upper bound."""

    def test_a_digit_separator_an_exponent_or_other_digits_stop_the_run(self):
        for raw in ("3_00", "1_000", "\u0663", "\uff13.00", "1e3", "1E3", "1e23", "1E+24", "0x10", "3 .00", "0E-7"):
            with self.subTest(raw=raw):
                with self.assertRaises(p2_numeric.P2SettingError) as caught:
                    p2_numeric.p2_shadow_allowance_from_env(raw)
                self.assertEqual(str(caught.exception), stop_text(raw))
        for raw, amount in (("300", "300"), ("+3", "3"), ("3.", "3"), (".5", "0.5"), ("3.00000", "3"), (" 3.00\t", "3")):
            with self.subTest(raw=raw):
                self.assertEqual(p2_numeric.p2_shadow_allowance_from_env(raw), Decimal(amount))
        # The daily cap's own reader is unchanged.
        self.assertEqual(spend.amount_setting("3_00", "GLASS_EARTH_DAILY_CAP_USD"), Decimal("300"))


# ------------------------------------------------------------ R2-3


class R2_3_TheMeterSaysTheShadowsDayAsItsBookCountsIt(ShadowBookCase):
    """
    With a line of the log that could not be read, the run's start line said less than the book held: the book
    counts the line as its dearest call on record, and the live meter's tally left it out.
    """

    def test_the_meter_counts_a_lost_line_as_the_book_does(self):
        self.write(shadow_line(DAY, "0.30", worst_case="0.61"), TORN)
        meter, book = self.meter(), self.book("3.00")
        self.assertEqual(book.spent_today, Decimal("0.91"))
        self.assertEqual(meter.shadow_booked_today, Decimal("0.91"))
        self.assertEqual(meter.shadow_lines_today, 1)
        # main.run's start line, from the meter, is the book's own line.
        self.assertEqual(spend.shadow_day_text(meter.shadow_booked_today, Decimal("3.00")), book.day_line())
        # With no shadow line on record, a lost line counts at the least (US$0.27, rule), and says nothing of P2.
        self.write(live_line(DAY, "0.10"), TORN)
        meter, book = self.meter(), self.book("3.00")
        self.assertEqual((meter.shadow_booked_today, book.spent_today), (Decimal("0.27"), Decimal("0.27")))
        self.assertEqual(meter.shadow_lines_today, 0)


class R2_3_TheRunsLinesSayTheShadowsDayAsItsBookCountsIt(RunCase):
    """R2-3 in main.run: the lines beside the daily cap's, at the start and at the end of the live work."""

    def test_the_runs_start_and_end_lines_say_what_the_book_holds(self):
        on_record = json.dumps(shadow_line(DAY, "0.30", worst_case="0.61")) + "\n" + TORN + "\n"
        with self.assertLogs(level="WARNING"):
            raised, finished, console = self.run_main(BEGAN, switch="shadow", log_text=on_record)
        # The lost line is an error-level alert (a failing end only on GitHub Actions, alerts.AlertBook.finish).
        self.assertIsNone(raised, repr(raised))
        self.assertTrue(finished)
        self.assertEqual(
            self.beside_the_cap(console),
            [
                f"P2 shadow ({NAME}): US$0.9100 of its US$3.0000 allowance spent today, apart from the daily cap above.",
                f"P2 shadow ({NAME}): US$0.9100 of its US$3.0000 allowance spent today before this run's pass, apart "
                "from the daily cap above.",
            ],
        )
        # Off, with no shadow line today, a lost line adds no shadow line (as at 3b69720).
        torn_only = json.dumps(live_line(DAY, "0.10")) + "\n" + TORN + "\n"
        with self.assertLogs(level="WARNING"):
            raised, finished, console = self.run_main(BEGAN, switch="", log_text=torn_only)
        self.assertIsNone(raised, repr(raised))
        self.assertEqual([line for line in console.splitlines() if line.startswith("P2 shadow")], [])


# ------------------------------------------------------------ R3-1


class R3_1_TheGateHoldsAFirstAskAndAReask(P2Case):
    """No test failed when the gate's rule broke: a member is asked only while the allowance holds two worst cases."""

    def test_a_member_the_allowance_holds_once_but_not_twice_is_skipped(self):
        bot = self.bot("shadow", allowance="15.00")
        bot._p2_reask_cost = lambda model, tokens: Decimal("10.00")  # one worst case fits, two do not
        _, _, _, _, line = self.run_shadow(script := Script(), bot=bot)
        self.assertEqual([k for k, _ in script.calls], ["live"])
        self.assertEqual(bot._p2_shadow_skips, {"allowance": 1})
        self.assertIn("1 skipped (allowance: 1); 0 of 1 question(s) recorded", line)
        # Room for both, to the cent: the member is asked.
        bot = self.bot("shadow", allowance="20.00")
        bot._p2_reask_cost = lambda model, tokens: Decimal("10.00")
        _, _, _, _, line = self.run_shadow(script := Script(), bot=bot)
        self.assertEqual([k for k, _ in script.calls], ["live", "first"])
        self.assertEqual(bot._p2_shadow_skips, {})


# ------------------------------------------------------------ R3-2


class R3_2_AnAllowanceFinerThanAHundredthOfACentStops(unittest.TestCase):
    """An allowance below a hundredth of a cent was taken, against its reader's docstring, and said as US$0.0000."""

    def test_it_stops_the_run_as_its_reader_says(self):
        for raw in ("0.00001", "1e-5", "0.00004", "0.00005", "2.99995"):
            with self.subTest(raw=raw):
                with self.assertRaises(p2_numeric.P2SettingError) as caught:
                    p2_numeric.p2_shadow_allowance_from_env(raw)
                self.assertEqual(str(caught.exception), stop_text(raw))
        least = p2_numeric.p2_shadow_allowance_from_env("0.0001")
        self.assertEqual(least, Decimal("0.0001"))
        self.assertIn(f"own allowance of US$0.0001 a UTC day ({NAME})", p2_numeric.p2_text("shadow", None, least))


# ------------------------------------------------------------ R3-3


class R3_3_F1TakesR2AndR4FromTheShadowFile(unittest.TestCase):
    """F1's usage and GLASS_EARTH.md named only the ledger, which holds no P2 note at shadow."""

    @staticmethod
    def words(text: str) -> str:
        return " ".join(text.split())

    def test_f1s_usage_and_glass_earth_md_say_which_rows_come_from_which_file(self):
        doc = self.words(_f1_replay().__doc__)
        for words in (
            "python scripts/f1_replay.py score --ledger forecasts/ledger.jsonl --resolutions PATH",
            "take R1 and R3 from the ledger, as above, and R2 and R4 from the shadow file, scored with the same "
            "resolutions: python scripts/f1_replay.py score --ledger forecasts/p2_shadow.jsonl --resolutions PATH",
        ):
            self.assertIn(words, doc)
        text = self.words((REPO / "GLASS_EARTH.md").read_text(encoding="utf-8"))
        self.assertIn(
            "take R2 and R4 from `python scripts/f1_replay.py score --ledger forecasts/p2_shadow.jsonl --resolutions "
            "PATH`, and R1 and R3 from the run on `forecasts/ledger.jsonl`",
            text,
        )


# ------------------------------------------------------------ R3-4


class R3_4_AShadowNoteKeepsItsLiveForecastsTime(PassCase):
    """
    The shadow record took the pass's time, so F1, which takes the forecast standing at a question's close, lost a
    question that closed between its live forecast and the pass.
    """

    publish = True

    def bot_at(self, clock, **kwargs):
        self.clock_of_the_run = clock
        kwargs.setdefault("publish", self.publish)
        return super().bot_at(clock, **kwargs)

    def run_with_the_ledger_on_the_runs_clock(self):
        """One question through the batch and the pass; each P2 call takes 90 virtual seconds (SYNTHETIC)."""
        test = self

        class RunsClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return test.clock_of_the_run()

        with mock.patch.object(ledger, "datetime", RunsClock):
            _, line, _, ended, _ = self.run_pass_from(BEGAN, [numeric_question()], p2_seconds=90)
        self.assertEqual(pass_counts(line)["recorded"], 1)
        # The record was made at least 90 virtual seconds after the live forecast's.
        self.assertGreaterEqual(ended["pass"] - ended["batch"], timedelta(seconds=90))
        return ended

    def test_a_sealed_note_keeps_its_live_records_time(self):
        ended = self.run_with_the_ledger_on_the_runs_clock()
        live = self.sealed_records()[-1]
        [record] = self.shadow_records()
        self.assertEqual(record["recorded_at_utc"], live["recorded_at_utc"])
        f1 = _f1_replay()
        recorded = f1.parse_time(record["recorded_at_utc"])
        self.assertLessEqual(recorded, ended["batch"])
        # A close between the live forecast and the pass: F1 still finds the note standing at it.
        close = recorded + timedelta(seconds=30)
        self.assertLess(close, ended["pass"])
        self.assertIsNotNone(f1.forecast_at_close([f1.Forecast(recorded, record, 0)], close))

    def test_a_dry_runs_note_keeps_its_live_records_time(self):
        self.publish = False
        self.run_with_the_ledger_on_the_runs_clock()
        [live] = self.read_jsonl(ledger.DRY_RUN_LEDGER_PATH)
        [record] = self.read_jsonl(ledger.DRY_RUN_SHADOW_PATH)
        self.assertEqual(record["recorded_at_utc"], live["recorded_at_utc"])


# ------------------------------------------------------------ R3-5


class R3_5_TheWorkflowSaysWhenTheShadowAsks(unittest.TestCase):
    """The workflow's comment on the switch still said the shadow asks beside today's path."""

    def test_the_switchs_comment_says_the_shadow_asks_after_the_live_forecasts(self):
        lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
        at = lines.index("          GLASS_EARTH_P2_NUMERIC: ${{ vars.GLASS_EARTH_P2_NUMERIC }}")
        comment = lines[at - 1].strip()
        self.assertTrue(comment.startswith("# P2 numeric: "), comment)
        self.assertNotIn("beside today's path", comment)
        self.assertIn("shadow asks after the run's last live forecast, from its own allowance below, and never posts", comment)


# ------------------------------------------------------------ R3-6


class R3_6_TheEndLineSaysThePassIsStillToCome(ShadowBookCase):
    """The run's last shadow day line came before the pass, while saying the day's spending."""

    def test_the_books_end_line_says_it_is_before_the_pass(self):
        self.write(shadow_line(DAY, "0.40"))
        book = self.book("3.00")
        self.assertEqual(
            book.day_line(before_pass=True),
            f"P2 shadow ({NAME}): US$0.4000 of its US$3.0000 allowance spent today before this run's pass, apart from "
            "the daily cap above.",
        )
        self.assertEqual(
            book.day_line(),
            f"P2 shadow ({NAME}): US$0.4000 of its US$3.0000 allowance spent today, apart from the daily cap above.",
        )


if __name__ == "__main__":
    unittest.main()
