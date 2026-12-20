"""
GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD (p2_numeric.p2_shadow_allowance_from_env):
what P2's shadow may spend in a UTC day, in US dollars, from an allowance of
its own, apart from the daily cap (spend.ShadowAllowance). It is read only
while GLASS_EARTH_P2_NUMERIC is shadow. Unset or blank is US$0.00, so the
switch alone adds nothing to a day; anything that is not an amount of 0 or
more stops the run before anything is fetched or spent. Every value here is
SYNTHETIC; nothing reaches the network.
"""

import contextlib
import faulthandler
import io
import os
import re
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

import support
from support import OfflineTestCase, load_fixture

import ledger
import main
import p2_numeric
import run_budget
import spend

HARD_LIMIT_SECONDS = 120
NAME = "GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD"
REPO = Path(__file__).resolve().parent.parent
WORKFLOW = REPO / ".github" / "workflows" / "run_bot_on_tournament.yaml"
FAKE_KEY = "sk-or-synthetic-allowance-key"


def setUpModule():
    faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def stop_text(raw: str) -> str:
    return (
        f"{NAME} must be an amount in US dollars, 0 or more, in the digits 0 to 9 with at most 4 decimal places, "
        f"such as 3.00, but it is {raw!r}. Leave it unset for 0: P2's shadow then asks nothing."
    )


class AllowanceSettingTests(OfflineTestCase):
    def test_unset_or_blank_is_zero(self):
        self.assertNotIn(NAME, os.environ)
        self.assertEqual(p2_numeric.p2_shadow_allowance_from_env(), Decimal("0"))
        for raw in ("", "   "):
            with self.subTest(raw=raw):
                self.set_env(**{NAME: raw})
                self.assertEqual(p2_numeric.p2_shadow_allowance_from_env(), Decimal("0"))
                self.assertEqual(p2_numeric.p2_shadow_allowance_from_env(raw), Decimal("0"))

    def test_an_amount_is_read_and_anything_else_stops(self):
        self.assertEqual(p2_numeric.P2_SHADOW_ALLOWANCE_ENV, NAME)
        self.assertEqual(spend.SHADOW_ALLOWANCE_ENV, NAME)
        for raw, amount in (("3.00", "3.00"), (" 0 ", "0"), ("0.00", "0"), ("-0", "0"), ("0.61", "0.61"), ("50", "50")):
            with self.subTest(raw=raw):
                read = p2_numeric.p2_shadow_allowance_from_env(raw)
                self.assertIsInstance(read, Decimal)
                self.assertEqual(read, Decimal(amount))
                self.assertFalse(read.is_signed())
        for raw in ("abc", "NaN", "inf", "-1", "-0.01", "US$3", "3,00", "1e999999999"):
            with self.subTest(raw=raw), self.assertRaises(p2_numeric.P2SettingError) as caught:
                p2_numeric.p2_shadow_allowance_from_env(raw)
            self.assertEqual(str(caught.exception), stop_text(raw))
        self.set_env(**{NAME: "1.25"})
        self.assertEqual(p2_numeric.p2_shadow_allowance_from_env(), Decimal("1.25"))

    def test_a_bad_allowance_stops_the_run_before_any_request_or_spend(self):
        import main

        self.set_env(
            GLASS_EARTH_P2_NUMERIC="shadow",
            OPENROUTER_API_KEY=FAKE_KEY,
            GLASS_EARTH_LEDGER_KEY=support.FAKE_LEDGER_KEY_TEXT,
            **{NAME: "abc"},
        )
        for argv in (["--dry-run"], ["--mode", "test_questions", "--max-questions", "1"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    main.run(argv)
                self.assertEqual(str(caught.exception.code), f"Stopped before forecasting: {stop_text('abc')}")
                self.assertEqual(self.models.calls, [])
                self.assertEqual((self.metaculus.gets, self.metaculus.posts), ([], []))
                self.assertEqual(self.openrouter_key.keys, [])
                self.assertFalse(Path("forecasts").exists())

    def test_the_allowance_is_never_read_while_the_switch_is_off_or_true(self):
        import main

        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page
        self.set_env(OPENROUTER_API_KEY=FAKE_KEY, **{NAME: "abc"})
        for raw, mode in (("", "off"), ("false", "off"), ("true", "on")):
            with self.subTest(switch=raw):
                self.set_env(GLASS_EARTH_P2_NUMERIC=raw)
                with mock.patch.object(
                    p2_numeric, "p2_shadow_allowance_from_env", side_effect=AssertionError("read at off or true")
                ) as reader:
                    bot = self.make_bot(publish=False)
                    with contextlib.redirect_stdout(io.StringIO()):
                        reports = main.run(["--mode", "test_questions", "--dry-run", "--max-questions", "1"])
                reader.assert_not_called()
                self.assertEqual(bot.p2_numeric, mode)
                self.assertIsNone(bot.p2_shadow_allowance)
                self.assertEqual(len(reports), 1)
                self.assertNotIsInstance(reports[0], BaseException)

    def test_the_bot_reads_it_at_shadow_when_none_is_given(self):
        import main

        self.set_env(GLASS_EARTH_P2_NUMERIC="shadow", **{NAME: "2.50"})
        self.assertEqual(self.make_bot(publish=False).p2_shadow_allowance, Decimal("2.50"))
        meter = self.make_meter(dry_run=True)
        given = main.GlassEarthBot(
            run_mode="offline-test", spend_meter=meter, p2_numeric="shadow", p2_shadow_allowance=Decimal("0.75")
        )
        self.assertEqual(given.p2_shadow_allowance, Decimal("0.75"))
        for bad, error in ((Decimal("-1"), ValueError), (Decimal("NaN"), ValueError), ("3.00", TypeError), (3, TypeError)):
            with self.subTest(bad=bad), self.assertRaises(error):
                main.GlassEarthBot(run_mode="offline-test", spend_meter=meter, p2_numeric="shadow", p2_shadow_allowance=bad)
        self.set_env(**{NAME: "abc"})
        with self.assertRaises(p2_numeric.P2SettingError):
            self.make_bot(publish=False)

    def test_the_workflow_passes_the_allowance_from_a_repository_variable_of_the_same_name(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        line = f"          {NAME}: ${{{{ vars.{NAME} }}}}"
        self.assertEqual(text.splitlines().count(line), 1)
        # In the forecast step's env, right after P2's other settings.
        lines = text.splitlines()
        at = lines.index(line)
        self.assertTrue(lines[at - 1].strip().startswith("# "), lines[at - 1])
        self.assertIn("GLASS_EARTH_P2_EVEN_FLOOR: ${{ vars.GLASS_EARTH_P2_EVEN_FLOOR }}", lines[at - 2])
        # No other workflow passes it (only the tournament workflow passes the switch).
        for other in sorted(WORKFLOW.parent.glob("*.yaml")):
            if other != WORKFLOW:
                self.assertNotIn(NAME, other.read_text(encoding="utf-8"), other.name)

    def test_the_tests_start_with_the_allowance_unset(self):
        self.assertNotIn(NAME, os.environ)
        source = (REPO / "tests" / "support.py").read_text(encoding="utf-8")
        cleared = re.search(r"for _name in \((.*?)\):\s*\n\s*os\.environ\.pop\(_name, None\)", source, re.S)
        self.assertIsNotNone(cleared)
        self.assertIn(f'"{NAME}"', cleared.group(1))

    def test_the_tests_start_with_every_p2_setting_unset(self):
        """
        Each of P2's three settings is cleared by tests/support.py, so a value set in the shell never reaches a
        test (P2's trial merge, survivor T104 of 21 December 2026). Every GLASS_EARTH_P2_ name the code reads is
        one of the three.
        """
        names = {p2_numeric.P2_ENV, p2_numeric.P2_FLOOR_ENV, spend.SHADOW_ALLOWANCE_ENV}
        self.assertEqual(names, {"GLASS_EARTH_P2_NUMERIC", "GLASS_EARTH_P2_EVEN_FLOOR", NAME})
        source = (REPO / "tests" / "support.py").read_text(encoding="utf-8")
        cleared = re.search(r"for _name in \((.*?)\):\s*\n\s*os\.environ\.pop\(_name, None\)", source, re.S)
        self.assertIsNotNone(cleared)
        for name in sorted(names):
            with self.subTest(name=name):
                self.assertIn(f'"{name}"', cleared.group(1))
                self.assertNotIn(name, os.environ)
        read = set()
        for module in ("main.py", "p2_numeric.py", "spend.py", "numeric.py", "guardrails.py", "ledger.py"):
            read |= set(re.findall(r"GLASS_EARTH_P2_[A-Z_]+", (REPO / module).read_text(encoding="utf-8")))
        self.assertEqual(read - names, set())


class DocsTests(unittest.TestCase):
    """GLASS_EARTH.md and CHANGES.md: what the shadow may spend, where its lines and notes go, and the day's most."""

    @staticmethod
    def words(name):
        return " ".join((REPO / name).read_text(encoding="utf-8").split())

    def test_glass_earth_md_names_the_allowance_and_the_event(self):
        text = self.words("GLASS_EARTH.md")
        first, second, third = run_budget.FORECAST_START_MINUTES
        for words in (
            f"`{NAME}`, in US dollars a UTC day, read only while the switch is at `shadow`.",
            "Unset or blank, it is 0, so P2 asks nothing.",
            f"the event `{spend.SHADOW_CALL_EVENT}` and the field `p2_shadow_allowance_usd` in place of `daily_cap_usd`",
            "skipped with the reason `allowance` and nothing is called",
            f"No shadow call starts later than {main.P2_SHADOW_LAST_START_MINUTES} minutes before the next scheduled "
            f"forecast run (minute {first}, {second} or {third} UTC), and the pass is stopped "
            f"{main.P2_SHADOW_STOP_MINUTES} minutes before it.",
            f"under {main.P2_SHADOW_GAP_MINUTES} minutes before this run began",
            f"`{ledger.SHADOW_LEDGER_PATH.as_posix()}`",
            f"`{ledger.SHADOW_BOXES_PATH.as_posix()}`",
            f"`{ledger.DRY_RUN_SHADOW_PATH.as_posix()}`",
            "a UTC day can spend up to what the daily cap allows (the cap, plus at most one question's allowance past "
            f"it for each kind of run, above) plus `{NAME}`.",
        ):
            self.assertIn(words, text)
        self.assertIn("allowance", p2_numeric.REASONS)
        # The change log says the same, in a dated line of its own. It was the
        # newest line when it was written; newer lines stand above it now.
        changes = self.words("CHANGES.md")
        dated = re.compile(r"- \d{4}-\d{2}-\d{2} \(fingerprint [0-9a-f]{12}\): ")
        starts = [match.start() for match in dated.finditer(changes)] + [len(changes)]
        lines = [changes[start:end] for start, end in zip(starts, starts[1:])]
        own = [line for line in lines if "Money guard for P2's shadow." in line]
        self.assertEqual(len(own), 1, "CHANGES.md has one dated line for the P2 shadow's money guard")
        for words in (
            "Money guard for P2's shadow.",
            f"paid from an allowance of its own, {NAME}, in US dollars a UTC day (unset: 0, so it asks nothing).",
            f"their spend lines have the event {spend.SHADOW_CALL_EVENT}.",
            f"Its notes are sealed in {ledger.SHADOW_LEDGER_PATH.as_posix()}.",
            "With the switch at shadow, a UTC day may spend up to what the daily cap allows plus that allowance.",
            "Off and true are unchanged.",
        ):
            self.assertIn(words, own[0])


if __name__ == "__main__":
    unittest.main()
