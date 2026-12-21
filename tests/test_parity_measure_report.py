"""
The report on parity measurement 2 (scripts/parity_measure_report.py; Alex's
ruling 7 of 21 Dec 2026), on fakes only: no network, no real clock, no money,
no key. Pinned here: the cost per draw; the count of replies that ended at
the token limit; for 3 and for 5 draws a question the draws' cost, a
60-question day and the bar of his spending rule; the draws a question gets
under the gate, which is the bot's own gate and agrees with the bot on the
same money; that the report reads one file, calls no model and shows no
forecast value.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import litellm

import parity
from parity_fakes import ParityTestCase, binary, yes
from test_parity_measure import DRAW_MODEL, MeasureTestCase, measure
from virtual_time import VirtualTimeLoop, run_virtual

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "parity_measure_report.py"
SPEC = importlib.util.spec_from_file_location("parity_measure_report", SCRIPT)
report = importlib.util.module_from_spec(SPEC)
sys.modules["parity_measure_report"] = report
SPEC.loader.exec_module(report)

# The worst cases of the parity tests' binary question (c): one draw at the
# draws' token limit, and today's single forecast at today's.
DRAW_WORST = Decimal("0.3851404")
SINGLE_WORST = Decimal("0.2603404")
CAP = Decimal("0.80")


def virtual(coroutine: Any) -> Any:
    return run_virtual(coroutine, VirtualTimeLoop())


def under_gate(cost: str, *, before: str = "0", single: str | None = None, room: bool = True, read: Any = True) -> Any:
    """One question whose every draw books `cost`; `read` says which are read (all, or by the order they start)."""
    draws = (
        itertools.repeat((Decimal(cost), read))
        if isinstance(read, bool)
        else itertools.chain(((Decimal(cost), one) for one in read), itertools.repeat((Decimal(cost), True)))
    )
    return report.question_under_gate(
        cap=CAP,
        draw_worst=DRAW_WORST,
        single_worst=SINGLE_WORST,
        before=Decimal(before),
        draws=draws,
        single_usd=SINGLE_WORST if single is None else Decimal(single),
        room_for_single=room,
        runner=virtual,
    )


class ReportTestCase(MeasureTestCase):
    def said(self, *args: str, out: str = "run/out.json", code: int = 0) -> list[str]:
        lines: list[str] = []
        self.assertEqual(report.main([out, *args], runner=virtual, say=lines.append), code, lines)
        return lines

    def after(self, lines: list[str], head: str, count: int = 2) -> list[str]:
        """The lines that follow the one line that starts with `head`."""
        [at] = [number for number, line in enumerate(lines) if line.startswith(head)]
        return lines[at + 1: at + 1 + count]


class TheFiguresTest(ReportTestCase):
    def test_the_cost_per_draw_the_two_options_and_the_bar(self):
        # Every draw books US$0.1500: its call US$0.1480 and two parsing calls of US$0.0010.
        self.fake.plan = {number: {"cost": "0.1480"} for number in range(1, 21)}
        self.fake.parse_cost = "0.0010"
        self.assertEqual(self.run_measure(), 0, self.stdout)
        lines = self.said()
        self.assertIn(
            "Cost per draw, its parsing included: mean US$0.1500, median US$0.1500, max US$0.1500; "
            "US$3.0000 for the 20 draws that got a reply. (m)",
            lines,
        )
        self.assertIn("Ended at the token limit: 0 of 20 (m). By question, 990001: 0 of 5, 6002: 0 of 10, 6001: 0 of 5.", lines)
        # (rule) "the cost of a 60-question day at 3 draws and at 5 ... Show that bar for each option."
        self.assertIn(
            "  3 draws: c = US$0.4500 a question (c); a 60-question day US$27.00 (c); the bar: more than 2.55 "
            "points a question (c).",
            lines,
        )
        self.assertIn(
            "  5 draws: c = US$0.7500 a question (c); a 60-question day US$45.00 (c); the bar: more than 4.25 "
            "points a question (c).",
            lines,
        )
        self.assertTrue(lines[0].startswith("Parity measurement under the label parity_measure_2, on fakes (no figure below is a real cost)"))
        self.assertIn("Draws: 20 made of 20 planned, 20 read, 0 not read; stopped by: nothing.", lines[1])
        self.assertIn("anthropic/claude-opus-5.5 at reasoning effort high, at most 16000 tokens a draw. (m)", lines[1])

    def test_the_rule_s_numbers(self):
        # (rule) "an upgrade must add more than 17 x c / 3.0 points a question, where c is its extra
        # cost a question in USD", and a 60-question day at 3 draws and at 5.
        self.assertEqual((report.BAR_POINTS, report.BAR_USD, report.QUESTIONS_A_DAY), (Decimal("17"), Decimal("3.0"), 60))
        self.assertEqual(report.OPTIONS, (3, 5))
        self.assertEqual(report.bar(Decimal("3.0")), Decimal("17"))
        self.assertEqual(report.bar(Decimal("0.45")), Decimal("2.55"))
        self.assertEqual(report.bar(Decimal("0")), Decimal("0"))

    def mixed_run(self) -> list[dict[str, Any]]:
        """
        Twenty draws: three of question 990001's end at the limit (US$0.3200, dropped, no parsing), its
        other two book US$0.2020, question 6001's US$0.1020, question 6002's US$0.1520, and the last
        draw's call gets no reply (booked at its worst case).
        """
        own = {990001: "0.2000", 6001: "0.1000", 6002: "0.1500"}
        self.fake.plan = {number: {"cost": own[measure.TURNS[(number - 1) % 4]]} for number in range(1, 21)}
        for number in (1, 5, 9):
            self.fake.plan[number] = {"cost": "0.3200", "finish_reason": "length", "reasoning_tokens": 15000}
        self.fake.plan[20] = {
            "error": litellm.Timeout(message="SYNTHETIC timeout", model=DRAW_MODEL, llm_provider="openrouter"),
            "seconds": 300,
        }
        self.fake.parse_cost = "0.0010"
        self.assertEqual(self.run_measure(), 0, self.stdout)
        return self.result()["draws"]

    def test_mean_median_and_max_and_the_replies_that_ended_at_the_limit(self):
        rows = self.mixed_run()
        lines = self.said()
        costs = [Decimal("0.3200")] * 3 + [Decimal("0.2020")] * 2 + [Decimal("0.1020")] * 5 + [Decimal("0.1520")] * 9
        self.assertEqual(sorted(costs), sorted(Decimal(row["booked_usd"]) for row in rows[:19]))
        mean = sum(costs) / 19
        self.assertEqual((sum(costs), f"{mean:.4f}"), (Decimal("3.2420"), "0.1706"))
        self.assertIn(
            "Cost per draw, its parsing included: mean US$0.1706, median US$0.1520, max US$0.3200; "
            "US$3.2420 for the 19 draws that got a reply. (m)",
            lines,
        )
        # The draw whose call got no reply is booked at a worst case, which is no cost: it is said, and left out.
        self.assertEqual((rows[19]["failure"], rows[19]["stage"]), ("timeout", "draw"))
        self.assertIn(
            f"1 draw call(s) got no reply (an error or a timeout) and were booked at their worst case, "
            f"US${Decimal(rows[19]['booked_usd']):.4f} in all: left out of the cost per draw. (m)",
            lines,
        )
        self.assertIn("Draws: 20 made of 20 planned, 16 read, 4 not read; stopped by: nothing.", lines[1])
        self.assertIn("Ended at the token limit: 3 of 19 (m). By question, 990001: 3 of 5, 6002: 0 of 9, 6001: 0 of 5.", lines)
        self.assertIn(
            "  Of those 3: 3 dropped by the bot (ruling 5), 0 read as an answer. One cost US$0.3200 on average, "
            "a draw that stopped by itself US$0.1426. (m)",
            lines,
        )
        [tokens] = [line for line in lines if line.startswith("Output tokens a draw")]
        self.assertTrue(tokens.endswith("the limit is 16000. (m)"), tokens)
        # The options are at the mean of the draws that got a reply.
        self.assertIn(
            f"  3 draws: c = US${3 * mean:.4f} a question (c); a 60-question day US${180 * mean:.2f} (c); "
            f"the bar: more than {17 * 3 * mean / 3:.2f} points a question (c).",
            lines,
        )
        self.assertIn(
            f"  5 draws: c = US${5 * mean:.4f} a question (c); a 60-question day US${300 * mean:.2f} (c); "
            f"the bar: more than {17 * 5 * mean / 3:.2f} points a question (c).",
            lines,
        )

    def test_the_draws_a_question_gets_at_the_measured_costs(self):
        self.mixed_run()
        result = self.result()
        lines = self.said()
        worst = {item["question_id"]: Decimal(item["worst_case_usd"]) for item in result["inputs"]}
        single = {item["question_id"]: Decimal(item["single_forecast_worst_case_usd"]) for item in result["inputs"]}
        dearest = max(worst, key=worst.get)
        self.assertIn(
            "Draws a question gets under the bot's gate (c): cap US$0.8000 a question (rule), US$0.0000 booked "
            "before its draws, the single forecast taken at its worst case when made.",
            lines,
        )
        self.assertIn(
            f"  With the worst cases of question {dearest} (a draw US${worst[dearest]:.4f}, the single forecast "
            f"US${single[dearest]:.4f}) and every draw read:",
            lines,
        )
        # At the mean, US$0.1706 a draw: three draws use US$0.5119, so no fourth fits either way, and the
        # single forecast at its worst case still does, after them.
        mean = Decimal("3.2420") / 19
        self.assertEqual(
            self.after(lines, "    each draw at the mean, US$0.1706:"),
            [
                "      room kept for the single forecast: 3 read of 3 started, stopped by the question cap; "
                f"single forecast made after the draws; US${3 * mean + single[dearest]:.4f} booked in all",
                "      no room kept: 3 read of 3 started, stopped by the question cap; US$0.5119 booked in all",
            ],
        )
        # At the max, US$0.3200 a draw: two draws, and no room left for the single forecast.
        self.assertEqual(
            self.after(lines, "    each draw at the max, US$0.3200:"),
            [
                "      room kept for the single forecast: 2 read of 2 started, stopped by the question cap; "
                "single forecast not made (no room under the question cap); US$0.6400 booked in all",
                "      no room kept: 2 read of 2 started, stopped by the question cap; US$0.6400 booked in all",
            ],
        )
        # Question 990001's own draws: the first two end at the limit and book US$0.64, no third fits,
        # none is read, and the question falls back to today's single call.
        self.assertEqual(
            self.after(lines, "    question 990001, draws 1, 5, 9, 13, 17 of the run:"),
            [
                "      room kept for the single forecast: 0 read of 2 started, stopped by the question cap; "
                "the question falls back to today's single call; US$0.6400 booked in all",
                "      no room kept: 0 read of 2 started, stopped by the question cap; "
                "the question falls back to today's single call; US$0.6400 booked in all",
            ],
        )
        # Question 6001's own draws at US$0.1020: without room kept all five; with it three, then the
        # single forecast at its worst case, and no fourth after that.
        [with_room, without] = self.after(lines, "    question 6001, draws 3, 7, 11, 15, 19 of the run:")
        self.assertTrue(with_room.startswith("      room kept for the single forecast: 3 read of 3 started, stopped by the question cap; single forecast made before draw 4;"), with_room)
        self.assertEqual(without, "      no room kept: 5 read of 5 started; US$0.5100 booked in all")
        # Question 6002 has ten draws: two questions of five, the second from its sixth draw on.
        self.assertEqual(len([line for line in lines if line.startswith("    question 6002, draws ")]), 2)
        self.assertIn("    question 6002, draws 2, 4, 6, 8, 10 of the run:", lines)
        self.assertIn("    question 6002, draws 12, 14, 16, 18 of the run:", lines)

    def test_it_says_which_cap_its_rows_model(self):
        # Answer 6 of 21 Dec 2026, evening: a high-value question has its own cap. The rows use the low one
        # and say so; the high-value cap is named, not modelled (the PAR4 checker's finding, 21 Dec).
        self.mixed_run()
        said = (
            "The rows below model a low-value question's cap, US$0.8000 (rule). A high-value question's cap, "
            "US$1.6000 (rule), is not modelled here."
        )
        lines = self.said()
        [head] = [number for number, line in enumerate(lines) if line.startswith("Draws a question gets under the bot's gate")]
        self.assertEqual(lines[head - 1], said)
        self.assertEqual(lines.count(said), 1)
        # A result written before answer 6 has no high-value cap, and the report says nothing of one.
        result = self.result()
        del result["gate"]["high_value_question_cap_usd"]
        Path("run/out.json").write_text(json.dumps(result), encoding="utf-8")
        lines = self.said()
        self.assertFalse([line for line in lines if "high-value" in line], lines)
        self.assertTrue([line for line in lines if line.startswith("Draws a question gets under the bot's gate")])

    def test_what_is_booked_before_the_draws_and_the_single_forecast_s_cost_can_be_given(self):
        self.fake.plan = {number: {"cost": "0.0980"} for number in range(1, 21)}
        self.fake.parse_cost = "0.0010"
        self.assertEqual(self.run_measure(), 0, self.stdout)
        lines = self.said("--before-usd", "0.03", "--before-usd", "0.30", "--single-usd", "0.08")
        heads = [line for line in lines if line.startswith("Draws a question gets under the bot's gate")]
        self.assertEqual(
            heads,
            [
                "Draws a question gets under the bot's gate (c): cap US$0.8000 a question (rule), "
                f"{money} booked before its draws, the single forecast taken at US$0.0800 when made."
                for money in ("US$0.0300", "US$0.3000")
            ],
        )
        at_mean = [number for number, line in enumerate(lines) if line == "    each draw at the mean, US$0.1000:"]
        self.assertEqual(len(at_mean), 2)
        # US$0.03 before: three draws, the single forecast at US$0.08, then a fourth draw under the cap.
        self.assertEqual(
            lines[at_mean[0] + 1],
            "      room kept for the single forecast: 4 read of 4 started, stopped by the question cap; "
            "single forecast made before draw 4; US$0.5100 booked in all",
        )
        # US$0.30 before: two draws fit, and the single forecast after them.
        self.assertEqual(
            lines[at_mean[1] + 1],
            "      room kept for the single forecast: 2 read of 2 started, stopped by the question cap; "
            "single forecast made after the draws; US$0.5800 booked in all",
        )


class TheFileTest(ReportTestCase):
    def test_it_reads_one_file_calls_no_model_and_writes_nothing(self):
        self.assertEqual(self.run_measure("--draws", "4"), 0, self.stdout)
        requests = len(self.fake.requests)
        before = {path: path.read_bytes() for path in Path.cwd().rglob("*") if path.is_file()}
        self.assertEqual(sorted(path.name for path in before), ["out.json", "spend.jsonl"])
        opened: list[str] = []
        real = Path.read_text

        def read_text(path: Path, *args: Any, **kwargs: Any) -> str:
            opened.append(path.name)
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", read_text):
            lines = self.said()
        self.assertEqual(opened, ["out.json"])
        self.assertTrue(lines)
        self.assertEqual(len(self.fake.requests), requests)
        self.assertEqual({path: path.read_bytes() for path in Path.cwd().rglob("*") if path.is_file()}, before)
        self.assertEqual((self.metaculus.gets, self.metaculus.posts), ([], []))
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)

    def test_no_forecast_value_is_shown(self):
        def answer(prompt: str) -> str:
            head = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
            if "Option_A" not in prompt:
                return head + "Probability: 37.37%"
            options = re.findall(r"'([^']+)'", support._between(prompt, "The options are: [", "]"))
            return head + "\n".join(f"{name}: {share}%" for name, share in zip(options, ("41.41", "37.37", "21.22")))

        self.fake.plan = {number: {"answer": answer, "cost": "0.0500"} for number in range(1, 9)}
        self.assertEqual(self.run_measure("--draws", "8"), 0, self.stdout)
        self.assertEqual(self.result()["totals"]["ok"], 8)
        text = "\n".join(self.said())
        for value in ("37.37", "0.3737", "41.41", "0.4141", "21.22", "0.2122", "Probability", "%"):
            self.assertNotIn(value, text)

    def test_a_file_it_cannot_use_gives_no_report(self):
        Path("run").mkdir()
        self.assertIn("cannot be read", self.said(out="run/missing.json", code=2)[0])
        Path("run/broken.json").write_text("SYNTHETIC: not JSON", encoding="utf-8")
        self.assertIn("cannot be read", self.said(out="run/broken.json", code=2)[0])
        Path("run/other.json").write_text(json.dumps({"draws": "none"}), encoding="utf-8")
        self.assertEqual(self.said(out="run/other.json", code=2), [f"No report: {Path('run/other.json')} is not a result of scripts/parity_measure.py."])
        self.assertEqual(self.run_measure("--draws", "2"), 0, self.stdout)
        for flag, value in (("--before-usd", "some"), ("--before-usd", "-0.01"), ("--single-usd", "NaN")):
            self.assertEqual(self.said(flag, value, code=2), [f"No report: {flag} is not an amount of money."])
        # A draw whose money cannot be read.
        result = self.result()
        result["draws"][0]["booked_usd"] = "SYNTHETIC"
        Path("run/bad.json").write_text(json.dumps(result), encoding="utf-8")
        self.assertEqual(self.said(out="run/bad.json", code=2), ["No report: draw 1's booked_usd is not an amount of money."])

    def test_a_run_with_no_reply_and_a_result_of_the_first_measurement(self):
        # No draw call got a reply: there is no cost to report.
        self.fake.plan = {
            number: {"error": litellm.Timeout(message="SYNTHETIC timeout", model=DRAW_MODEL, llm_provider="openrouter")}
            for number in range(1, 3)
        }
        self.assertEqual(self.run_measure("--draws", "2"), 0, self.stdout)
        self.assertEqual(self.said()[-1], "No draw call got a reply, so there is no cost per draw to report.")
        # A result in the first measurement's shape (20 Dec 2026): no gate figures, no at_limit, no dropped,
        # no fixture_id. The costs and the limit count are reported, by the finish reason, and the gate is not.
        self.fake.plan = {1: {"finish_reason": "length", "cost": "0.2030"}, 2: {"cost": "0.1000"}}
        self.fake.draw_calls = 0
        self.assertEqual(self.run_measure("--draws", "2", out="run/new.json", spend_log="run/new.jsonl"), 0, self.stdout)
        old = self.result("run/new.json")
        del old["gate"]
        for item in old["inputs"]:
            del item["single_forecast_worst_case_usd"]
        for row in old["draws"]:
            for key in ("at_limit", "dropped", "fixture_id"):
                del row[key]
        Path("run/old.json").write_text(json.dumps(old), encoding="utf-8")
        lines = self.said(out="run/old.json")
        self.assertIn("Ended at the token limit: 1 of 2 (m). By question, 990001: 1 of 1, 6002: 0 of 1.", lines)
        self.assertEqual(
            lines[-1],
            "The result holds no figures of the bot's gate (it is from before 21 Dec 2026): no count of draws a question gets.",
        )

    def test_the_import_guards_come_before_litellm(self):
        # As for the measurement itself: nothing loads a .env file when the report is imported.
        guard = (
            "import os, socket, sys\n"
            "def refuse(*args, **kwargs):\n"
            "    raise OSError('SYNTHETIC: no network in this test')\n"
            "real_connect = socket.socket.connect\n"
            "def loopback_only(self, address):\n"
            "    host = address[0] if isinstance(address, tuple) and address else address\n"
            "    if host not in ('127.0.0.1', '::1', 'localhost'):\n"
            "        refuse()\n"
            "    return real_connect(self, address)\n"
            "socket.socket.connect = loopback_only\n"
            "socket.create_connection = refuse\n"
            "socket.getaddrinfo = refuse\n"
            "import dotenv, dotenv.main\n"
            "def no_dotenv(*args, **kwargs):\n"
            "    os._exit(4)\n"
            "dotenv.load_dotenv = no_dotenv\n"
            "dotenv.main.load_dotenv = no_dotenv\n"
            "class Guard:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'litellm' and not (\n"
            "            os.environ.get('LITELLM_MODE') == 'PRODUCTION'\n"
            "            and os.environ.get('LITELLM_LOCAL_MODEL_COST_MAP') == 'True'\n"
            "            and os.environ.get('GLASS_EARTH_SKIP_DOTENV') == '1'\n"
            "        ):\n"
            "            os._exit(3)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Guard())\n"
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('parity_measure_report', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "sys.modules['parity_measure_report'] = module\n"
            "spec.loader.exec_module(module)\n"
            "assert 'litellm' in sys.modules and 'parity' in sys.modules and 'main' not in sys.modules\n"
            "assert 'OPENROUTER_API_KEY' not in os.environ\n"
            "print('guards held')\n"
        )
        unset = {"LITELLM_MODE", "LITELLM_LOCAL_MODEL_COST_MAP", "GLASS_EARTH_SKIP_DOTENV", "OPENROUTER_API_KEY", "METACULUS_TOKEN"}
        env = {name: value for name, value in os.environ.items() if name not in unset}
        done = subprocess.run(
            [sys.executable, "-I", "-c", guard, str(SCRIPT)],
            cwd=Path.cwd(),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        self.assertIn("guards held", done.stdout)


class TheGateTest(unittest.TestCase):
    """The draws a question gets, by the bot's own gate, on money worked out by hand."""

    def test_room_is_kept_for_the_single_forecast_before_draws_four_and_five(self):
        # Draws at US$0.10, nothing booked before. After three, US$0.30 is booked: a fourth draw at its
        # worst case fits (0.6851), and not with the single forecast's worst case kept as well (0.9455).
        # Three are read, so the single forecast is made right then, here at its worst case; after it
        # (US$0.5603) no fourth draw fits.
        kept = under_gate("0.10")
        self.assertEqual(
            (kept.started, kept.read, kept.retried, kept.stopped_by, kept.stands, kept.single, kept.booked),
            (3, 3, False, "question cap", True, "made before draw 4", Decimal("0.5603404")),
        )
        self.assertEqual(
            kept.text(),
            "3 read of 3 started, stopped by the question cap; single forecast made before draw 4; US$0.5603 booked in all",
        )
        # Without room kept: all five, one after another from the third.
        free = under_gate("0.10", room=False)
        self.assertEqual(
            (free.started, free.read, free.stopped_by, free.stands, free.single, free.booked),
            (5, 5, None, True, None, Decimal("0.50")),
        )
        self.assertEqual(free.text(), "5 read of 5 started; US$0.5000 booked in all")
        # The single forecast at US$0.08 leaves room for a fourth draw, and not for a fifth.
        cheap = under_gate("0.10", single="0.08")
        self.assertEqual((cheap.started, cheap.read, cheap.stopped_by, cheap.single, cheap.booked), (4, 4, "question cap", "made before draw 4", Decimal("0.48")))
        # Cheap draws, US$0.02 booked before: the single forecast between draws 3 and 4, then both.
        all_five = under_gate("0.05", before="0.02", single="0.08")
        self.assertEqual((all_five.started, all_five.read, all_five.stopped_by, all_five.single, all_five.booked), (5, 5, None, "made before draw 4", Decimal("0.35")))

    def test_the_first_three_draws_keep_no_room_so_dear_draws_can_leave_none(self):
        # Draws at US$0.1486 (the mean of 20 Dec 2026): three fit, no fourth. The single forecast is made
        # after them while US$0.5397 or less is booked (the cap less its worst case), and not above that.
        fits = under_gate("0.1486", before="0.08")
        self.assertEqual((fits.read, fits.stopped_by, fits.single, fits.booked), (3, "question cap", "made after the draws", Decimal("0.7861404")))
        tight = under_gate("0.1486", before="0.10")
        self.assertEqual((tight.read, tight.stopped_by, tight.single, tight.booked), (3, "question cap", "not made (no room under the question cap)", Decimal("0.5458")))
        self.assertEqual(
            tight.text(),
            "3 read of 3 started, stopped by the question cap; single forecast not made (no room under the question cap); "
            "US$0.5458 booked in all",
        )
        self.assertLess(Decimal("0.08") + 3 * Decimal("0.1486"), CAP - SINGLE_WORST)
        self.assertGreater(Decimal("0.10") + 3 * Decimal("0.1486"), CAP - SINGLE_WORST)
        # The same count of draws with no room kept: the room is not what stopped them.
        self.assertEqual((under_gate("0.1486", before="0.10", room=False).read, under_gate("0.1486", before="0.08", room=False).read), (3, 3))

    def test_draws_that_are_not_read(self):
        # Every reply ends at the limit and books US$0.3225: two start, no third fits, none is read, and
        # the question falls back to today's single call.
        none = under_gate("0.3225", read=False)
        self.assertEqual((none.started, none.read, none.stopped_by, none.stands, none.single), (2, 0, "question cap", False, "not made"))
        self.assertEqual(
            none.text(),
            "0 read of 2 started, stopped by the question cap; the question falls back to today's single call; "
            "US$0.6450 booked in all",
        )
        # Cheap draws, two of five read: the retry round makes one more, which is read.
        retried = under_gate("0.01", read=[False, True, True, False, False, True])
        self.assertEqual(
            (retried.started, retried.read, retried.retried, retried.stopped_by, retried.stands, retried.single),
            (6, 3, True, None, True, "made after the draws"),
        )
        self.assertEqual(retried.booked, Decimal("0.06") + SINGLE_WORST)
        self.assertEqual(
            retried.text(),
            "3 read of 6 started, its retry round made; single forecast made after the draws; US$0.3203 booked in all",
        )

    def test_the_gate_is_parity_s_own(self):
        # Nothing of the gate is written again in the report: it runs the bot's plan, gate and draws.
        source = SCRIPT.read_text(encoding="utf-8")
        for name in ("parity.choose_plan(", "parity.Gate(", "parity.run_draws(", "parity.LIMITS_THAT_DROP_OLD"):
            self.assertIn(name, source)
        for copied in ("0.80", "held_for_old", '"question cap"', '"plan"'):
            self.assertNotIn(copied, source)
        # More draws asked for than given is an error, not a silent failed draw.
        with self.assertRaises(ValueError):
            report.question_under_gate(
                cap=CAP, draw_worst=DRAW_WORST, single_worst=SINGLE_WORST, before=Decimal("0"),
                draws=[(Decimal("0.01"), True)] * 2, single_usd=SINGLE_WORST, room_for_single=True, runner=virtual,
            )


class TheGateAgreesWithTheBotTest(ParityTestCase):
    """The same money through the bot (fake models) and through the report: the same draws, the same single forecast."""

    PARSER = Decimal("0.0002")
    FORECAST = Decimal("0.04")

    def both(self, number: int, draw: str, *, research: str = "0.05", cut_off: tuple[int, ...] = ()) -> tuple[dict[str, Any], Any]:
        self.fakes.costs = {
            "research": research, "summary": "0.0003", "draw": draw, "parser": str(self.PARSER), "forecast": str(self.FORECAST),
        }
        self.fakes.counts.clear()
        self.fakes.draw_answers = {call: yes(10 + call) for call in range(1, 9)}
        self.fakes.single_answer = yes(86.42)
        # A reply that ends at its token limit is dropped: it books its call and no parsing.
        self.fakes.draw_endings = {call: {"finish_reason": "length"} for call in cut_off}
        [made] = self.forecast(self.parity_bot(), [binary(number)])
        self.assertNotIsInstance(made, BaseException)
        note = self.notes()[90000 + number]
        plan = note["plan"]
        self.assertEqual((note["level"], plan["question_cap_usd"]), ("five_and_old", "0.80"))
        self.assertEqual((Decimal(plan["draw_worst_case_usd"]), Decimal(plan["old_worst_case_usd"])), (DRAW_WORST, SINGLE_WORST))
        read_cost = Decimal(draw) + 2 * self.PARSER
        outcome = report.question_under_gate(
            cap=Decimal(plan["question_cap_usd"]),
            draw_worst=Decimal(plan["draw_worst_case_usd"]),
            single_worst=Decimal(plan["old_worst_case_usd"]),
            before=Decimal(note["cost_usd"]["before_the_draws"]),
            draws=[(Decimal(draw), False) if call in cut_off else (read_cost, True) for call in range(1, 9)],
            single_usd=self.FORECAST + 2 * self.PARSER,
            room_for_single=True,
            runner=virtual,
        )
        return note, outcome

    def check(self, note: dict[str, Any], outcome: Any) -> None:
        started = sum(1 for draw in note["draws"] if draw["outcome"] != "not started")
        self.assertEqual((outcome.started, outcome.read, outcome.retried), (started, note["draws_read"], note["retried"]))
        self.assertEqual(outcome.stopped_by, note.get("stopped_by"))
        self.assertEqual(outcome.stands, note["posted"]["source"] == parity.SOURCE_DRAWS)
        old = note["old"]
        if old["made"]:
            self.assertEqual(outcome.single, f"made before draw {old['before_draw']}" if "before_draw" in old else "made after the draws")
        else:
            self.assertTrue(outcome.single.startswith("not made"), outcome.single)
        self.assertEqual(outcome.booked, sum(Decimal(amount) for amount in note["cost_usd"].values()))

    def test_the_same_money_gives_the_same_draws_and_single_forecast(self):
        # With US$0.0503 booked before its draws a question's draws run one at a time (two worst cases
        # would pass the cap), as the report's do.
        expected = {
            # Cheap draws: three, the single forecast, then draws 4 and 5.
            "0.05": (5, None, "made before draw 4"),
            # Three, the single forecast, a fourth, and no room for a fifth.
            "0.10": (4, "question cap", "made before draw 4"),
            # Three use the room of a fourth: the single forecast is made after them.
            "0.15": (3, "question cap", "made after the draws"),
            # Three book US$0.5615, which leaves less than the single forecast's worst case.
            "0.17": (3, "question cap", "not made (no room under the question cap)"),
            # Two leave no room for a third, and room for the single forecast.
            "0.20": (2, "question cap", "made after the draws"),
        }
        for number, (draw, (read, stopped_by, single)) in enumerate(expected.items(), start=1):
            with self.subTest(draw=draw):
                note, outcome = self.both(number, draw)
                self.check(note, outcome)
                self.assertEqual((outcome.read, outcome.stopped_by, outcome.single), (read, stopped_by, single))
                self.assertEqual(self.fakes.most_draws_at_once, 1)

    def test_the_same_with_draws_that_end_at_the_limit(self):
        # The second reply ends at its limit: two of the first three are read, so the room kept before
        # draw 4 stops the draws there, and the single forecast is made after them.
        note, outcome = self.both(1, "0.10", cut_off=(2,))
        self.check(note, outcome)
        self.assertEqual((outcome.started, outcome.read, outcome.stopped_by, outcome.single), (3, 2, "question cap", "made after the draws"))
        self.assertEqual(note["kept_for_old_usd"], str(SINGLE_WORST))
        # Every reply ends at its limit: at US$0.30 each two start, none is read, and the question falls
        # back to today's single call.
        note, outcome = self.both(2, "0.30", cut_off=tuple(range(1, 9)))
        self.check(note, outcome)
        self.assertEqual((outcome.started, outcome.read, outcome.stands), (2, 0, False))


if __name__ == "__main__":
    unittest.main()
