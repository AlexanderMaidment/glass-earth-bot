"""
P2's shadow notes after their run (P2 shadow design (B), part 4). Each note is sealed in forecasts/p2_shadow.jsonl, its
box first in forecasts/p2_shadow_boxes.jsonl. A publishing tournament run reveals a note once the ledger
(forecasts/ledger.jsonl) has revealed its question's forecast, with no request of its own, and never twice. The
tournament workflow commits both files, and git keeps both sides when two runs append at once. F1 reads the file as it
reads the ledger.

SYNTHETIC questions, answers and resolutions; fake models, a fake Metaculus and a virtual clock. Nothing here spends,
asks Metaculus or leaves this computer.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import FAKE_LEDGER_KEY, FAKE_LEDGER_KEY_TEXT, REPO  # isort: skip

import ledger
import main
import sealed_ledger as sl
import spend
from test_bot_batch import TYPICAL_COSTS, binary_post
from test_p2_discrete import ELEVEN, discrete
from test_p2_review import _f1_replay, made_up_resolution
from test_p2_wiring import FINE, P2Case, Script, numeric_question
from test_quiet_runs import BASH, COMMIT_SCRIPT, GIT, LIMIT_S, commit_step_command

SHADOW = ledger.SHADOW_LEDGER_PATH.as_posix()
SHADOW_BOXES = ledger.SHADOW_BOXES_PATH.as_posix()
LEDGER = ledger.LEDGER_PATH.as_posix()
BOXES = ledger.SEALED_BOXES_PATH.as_posix()
# When the ledger's reveals and the shadow's are written here (SYNTHETIC, a day after the notes).
REVEALED_AT = datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc)
# A run of the tournament workflow on that day.
RUN_AT = datetime(2026, 12, 29, 10, 7, tzinfo=timezone.utc)
# Today's six percentiles on a discrete question of 11 outcomes, 0 to 10 (test_p2_discrete.py).
LIVE_DISCRETE = "SYNTHETIC live.\n" + "\n".join(
    f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (1, 2, 4, 6, 8, 9))
)


def reveal_line(revealed: int, still_sealed: int) -> str:
    return (
        f"P2 shadow reveals: {revealed} note(s) revealed, {still_sealed} still sealed (forecasts/p2_shadow.jsonl): a "
        "note is revealed once the ledger reveals its question, with no request."
    )


def discrete_resolution(record, outcome):
    """A made-up resolution line for the discrete question of test_p2_discrete.discrete(11): outcomes 0 to 10."""
    line = made_up_resolution(record, outcome)
    line.update(type="discrete", range_min=-0.5, range_max=10.5, inbound_outcome_count=11, open_lower_bound=False,
                open_upper_bound=False)
    return line


class RevealCase(P2Case):
    def setUp(self):
        super().setUp()
        self.set_env(OPENROUTER_API_KEY="sk-or-synthetic-shadow-reveal-key", GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
                     GLASS_EARTH_ALERTS="false")

    def make_notes(self):
        """A numeric and a discrete question forecast at shadow: their live records in the ledger, P2's notes apart."""
        self.run_shadow(Script(first=FINE))
        self.run_shadow(Script(first=ELEVEN, live=LIVE_DISCRETE), discrete(11))
        sealed = self.read_jsonl(SHADOW)
        self.assertEqual([line["question_id"] for line in sealed], [91001, 92001])
        return sealed

    def reveal_in_ledger(self, *question_ids):
        """The ledger's own reveal step, as a live run makes it once Metaculus reports these questions closed."""
        closed = {question_id: "closed" for question_id in question_ids}
        return sl.reveal_closed_questions(
            FAKE_LEDGER_KEY, lambda post_id: closed, ledger_path=LEDGER, boxes_path=BOXES, now=lambda: REVEALED_AT
        )

    def reveal_shadow(self, *, github_actions=False, step_summary=None):
        """The run's shadow reveal step; returns what it showed."""
        with (
            mock.patch.object(main, "_utc_now", return_value=REVEALED_AT),
            contextlib.redirect_stdout(io.StringIO()) as console,
        ):
            main._reveal_shadow_notes(FAKE_LEDGER_KEY, github_actions=github_actions, step_summary=step_summary)
        return console.getvalue().splitlines()

    def shadow_reveals(self):
        return [line for line in self.read_jsonl(SHADOW) if line.get("revealed")]


class RevealTests(RevealCase):
    def test_a_shadow_line_is_revealed_with_its_question_and_no_request(self):
        sealed = self.make_notes()
        requests = (len(self.metaculus.gets), len(self.metaculus.posts), len(self.models.calls))
        # Before the ledger reveals anything, no note is revealed.
        self.assertEqual(self.reveal_shadow(), [reveal_line(0, 2)])
        self.assertEqual(self.read_jsonl(SHADOW), sealed)
        # The ledger reveals 91001's forecast; its note follows, and 92001's stays sealed.
        self.assertEqual(self.reveal_in_ledger(91001).revealed, 1)
        ledger_lines = self.read_jsonl(LEDGER)
        self.assertEqual(self.reveal_shadow(), [reveal_line(1, 1)])
        [reveal] = self.shadow_reveals()
        sl.verify_reveal(sealed[0], reveal)
        self.assertEqual(reveal["revealed_at_utc"], "2026-12-29T10:00:00Z")
        [opened, _] = self.shadow_records()
        self.assertEqual(reveal["record"], opened)
        self.assertEqual((opened["question_id"], opened["p2"]["mode"]), (91001, "shadow"))
        # Only the shadow file changed, and no request of any kind was made.
        self.assertEqual(self.read_jsonl(LEDGER), ledger_lines)
        self.assertEqual(self.read_jsonl(SHADOW)[: len(sealed)], sealed)
        self.assertEqual((len(self.metaculus.gets), len(self.metaculus.posts), len(self.models.calls)), requests)

    def test_a_shadow_reveal_is_never_written_twice(self):
        self.make_notes()
        self.reveal_in_ledger(91001)
        self.assertEqual(self.reveal_shadow(), [reveal_line(1, 1)])
        self.assertEqual(self.reveal_shadow(), [reveal_line(0, 1)])
        self.reveal_in_ledger(91001, 92001)
        self.assertEqual(self.reveal_shadow(), [reveal_line(1, 0)])
        self.assertEqual(self.reveal_shadow(), [reveal_line(0, 0)])
        reveals = self.shadow_reveals()
        self.assertEqual([r["record"]["question_id"] for r in reveals], [91001, 92001])
        self.assertEqual(len({r["seal_sha256"] for r in reveals}), 2)
        # A note whose box was lost is counted, said on GitHub and on the run's summary page, and stays sealed.
        self.run_shadow(Script(first=FINE), numeric_question(91002))
        boxes = Path(SHADOW_BOXES)
        kept = boxes.read_text(encoding="utf-8").splitlines()[:-1]
        boxes.write_text("".join(line + "\n" for line in kept), encoding="utf-8", newline="\n")
        self.reveal_in_ledger(91002)
        summary = Path("step_summary.md")
        with self.assertLogs("main", level="WARNING") as logs:
            shown = self.reveal_shadow(github_actions=True, step_summary=str(summary))
        problem = "P2 shadow: 1 sealed note(s) have no box in forecasts/p2_shadow_boxes.jsonl, so they can never be revealed."
        self.assertEqual(shown, [reveal_line(0, 0), f"::warning title=Sealed ledger::{problem}"])
        self.assertTrue(any(problem in line for line in logs.output))
        self.assertIn(f"**Sealed ledger.** {problem}", summary.read_text(encoding="utf-8"))
        self.assertEqual(len(self.shadow_reveals()), 2)

    def test_f1_scores_r2_and_r4_from_the_shadow_file(self):
        self.make_notes()
        self.reveal_in_ledger(91001, 92001)
        self.reveal_shadow()
        numeric_record, discrete_record = (r["record"] for r in self.shadow_reveals())
        lines = [made_up_resolution(numeric_record, "50"), discrete_resolution(discrete_record, "5")]
        Path("resolutions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        f1 = _f1_replay()
        # F1 runs on the shadow file as it is, with no change: --ledger forecasts/p2_shadow.jsonl.
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(
                f1.main(["score", "--ledger", SHADOW, "--resolutions", "resolutions.jsonl", "--draws", "40"]), 0
            )
        self.assertIn("R2", printed.getvalue())
        self.assertIn("R4", printed.getvalue())
        resolutions = f1.read_resolutions(f1.read_json_lines(Path("resolutions.jsonl"))[0])
        shadow_lines, unreadable = f1.read_json_lines(Path(SHADOW))
        self.assertEqual(unreadable, [])
        report = f1.replay(shadow_lines, resolutions, seed=f1.SEED, draws=40)
        rows = {row.name: row for row in report.rows}
        for name, record in (("R2", numeric_record), ("R4", discrete_record)):
            with self.subTest(row=name):
                [item] = rows[name].comparisons[0].scored
                case = f1.make_case(resolutions.resolved[record["question_id"]], record)
                expected = f1.paired_gain(f1.mass_at(record["p2"]["cdf"], case.bucket), case.p_posted)
                self.assertEqual(item.question_id, record["question_id"])
                self.assertAlmostEqual(item.gain, expected, places=9)
        # The ledger itself holds no note at shadow: F1 on it scores nothing in R2 and R4.
        ledger_lines, _ = f1.read_json_lines(Path(LEDGER))
        rows = {row.name: row for row in f1.replay(ledger_lines, resolutions, seed=f1.SEED, draws=40).rows}
        self.assertEqual((rows["R2"].comparisons[0].scored, rows["R4"].comparisons[0].scored), ((), ()))


# ------------------------------------------------------------ the whole run (main.run) on a fixed clock


class RunRevealTests(RevealCase):
    """main.run as the tournament workflow calls it, on two SYNTHETIC binary posts, with the switch off unless said."""

    def setUp(self):
        super().setUp()
        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(n) for n in (1, 2)]}
        self.models.cost_by_model = dict(TYPICAL_COSTS)

    def run_main(self, argv=(), *, switch=""):
        """One run beginning at RUN_AT; returns what it showed. Metaculus says no post is closed."""
        self.set_env(GLASS_EARTH_P2_NUMERIC=switch)
        self.models.forecast_answer = self.models.default_forecast_answer
        real_meter = spend.SpendMeter

        def meter(*args, **kwargs):
            kwargs.setdefault("clock", lambda: RUN_AT)
            return real_meter(*args, **kwargs)

        with (
            mock.patch.object(main, "_utc_now", return_value=RUN_AT),
            mock.patch.object(main, "SpendMeter", meter),
            contextlib.redirect_stdout(io.StringIO()) as console,
        ):
            reports = main.run(list(argv), post_statuses=lambda post_id: {})
        self.assertEqual([r for r in reports if isinstance(r, BaseException)], [])
        return console.getvalue().splitlines()

    def test_off_and_true_print_nothing_new_without_the_file(self):
        for switch in ("", "true"):
            with self.subTest(switch=switch or "off"):
                shown = self.run_main(switch=switch)
                self.assertEqual([line for line in shown if line.startswith("P2 shadow")], [])
                self.assertFalse(Path(SHADOW).exists() or Path(SHADOW_BOXES).exists())
                self.assertIn("Ledger reveals: 0 forecast(s) revealed", "\n".join(shown))

    def test_only_a_publishing_tournament_run_reveals_and_a_failure_leaves_it_forecasting(self):
        sealed = self.make_notes()
        self.reveal_in_ledger(91001, 92001)
        # A failure in the shadow reveal is said in one line, and the run forecasts as it would have.
        before = len(self.metaculus.forecasts())
        with (
            mock.patch.object(main, "_revealed_in_ledger", side_effect=RuntimeError("SYNTHETIC failure")),
            self.assertLogs("main", level="WARNING"),
        ):
            shown = self.run_main()
        self.assertEqual(
            self.after_the_ledgers_reveals(shown),
            "P2 shadow reveals failed (RuntimeError); nothing more is revealed this run, and forecasting carries on.",
        )
        self.assertEqual(sorted(forecast["question"] for forecast in self.metaculus.forecasts()[before:]), [70001, 70002])
        self.assertEqual(self.read_jsonl(SHADOW), sealed)
        # A dry run and a test-questions run leave the file alone.
        for argv in (["--dry-run"], ["--mode", "test_questions"]):
            with self.subTest(argv=argv):
                shown = self.run_main(argv)
                self.assertEqual([line for line in shown if line.startswith("P2 shadow reveals")], [])
                self.assertEqual(self.read_jsonl(SHADOW), sealed)
        # The workflow's own run, off or at true, reveals both notes, right after the ledger's reveals and so before
        # it forecasts.
        for switch, line in (("", reveal_line(2, 0)), ("true", reveal_line(0, 0))):
            with self.subTest(switch=switch or "off"):
                self.assertEqual(self.after_the_ledgers_reveals(self.run_main(switch=switch)), line)
        self.assertEqual([r["record"]["question_id"] for r in self.shadow_reveals()], [91001, 92001])

    @staticmethod
    def after_the_ledgers_reveals(shown):
        [at] = [i for i, line in enumerate(shown) if line.startswith("Ledger reveals: ")]
        return shown[at + 1]


# ------------------------------------------------------------ the workflow and git


class WorkflowTests(unittest.TestCase):
    def test_the_workflow_commits_both_shadow_files(self):
        message, paths = commit_step_command()
        self.assertEqual(message, "Ledger: forecasts submitted in run 123")
        for path in (SHADOW, SHADOW_BOXES, LEDGER, BOXES, "forecasts/spend.jsonl"):
            self.assertIn(path, paths)
        # A dry run's notes are written unsealed in a folder git leaves out, and never committed.
        self.assertEqual(ledger.DRY_RUN_SHADOW_PATH.as_posix(), "forecasts/dry_run/p2_shadow.jsonl")
        self.assertIn("forecasts/dry_run/", (REPO / ".gitignore").read_text(encoding="utf-8").splitlines())
        self.assertNotIn(ledger.DRY_RUN_SHADOW_PATH.as_posix(), paths)


@unittest.skipUnless(GIT and BASH, "needs git and bash on this computer (Git for Windows has both)")
class GitTests(unittest.TestCase):
    """Two runs append to both shadow files at once; the workflow's commit step lands both (scripts/commit_and_push.sh)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        settings = self.root / "gitconfig"
        settings.write_text("", encoding="utf-8")
        # No setting of this computer's git reaches these calls, and none of theirs leaves the test.
        self.env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": str(settings),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "SYNTHETIC",
            "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
            "GIT_COMMITTER_NAME": "SYNTHETIC",
            "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
            "GITHUB_REF_NAME": "main",
        }

    def git(self, folder, *arguments):
        done = subprocess.run(
            [GIT, *arguments], cwd=folder, env=self.env, capture_output=True, text=True, timeout=LIMIT_S
        )
        self.assertEqual(done.returncode, 0, f"git {' '.join(arguments)}: {done.stdout}{done.stderr}")
        return done.stdout

    @staticmethod
    def append(folder, value):
        for path in (SHADOW, SHADOW_BOXES):
            with open(folder / path, "a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(value) + "\n")

    def commit_step(self, folder):
        done = subprocess.run(
            [BASH, COMMIT_SCRIPT.as_posix(), "SYNTHETIC run", SHADOW, SHADOW_BOXES],
            cwd=folder,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=LIMIT_S,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("Pushed to main.", done.stdout)

    def test_git_keeps_both_sides_of_the_shadow_files(self):
        attributes = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
        for path in (SHADOW, SHADOW_BOXES):
            self.assertIn(f"{path} merge=union", attributes)
        origin, one, two = self.root / "origin.git", self.root / "one", self.root / "two"
        self.git(self.root, "init", "--quiet", "--bare", origin.as_posix())
        one.mkdir()
        self.git(one, "init", "--quiet")
        self.git(one, "symbolic-ref", "HEAD", "refs/heads/main")
        self.git(one, "remote", "add", "origin", origin.as_posix())
        shutil.copy(REPO / ".gitattributes", one / ".gitattributes")
        (one / "forecasts").mkdir()
        self.append(one, {"line": "SYNTHETIC first"})
        self.git(one, "add", ".gitattributes", SHADOW, SHADOW_BOXES)
        self.git(one, "commit", "--quiet", "-m", "SYNTHETIC first commit")
        self.git(one, "push", "--quiet", "origin", "HEAD:main")
        for path in (SHADOW, SHADOW_BOXES):
            self.assertEqual(self.git(one, "check-attr", "merge", "--", path).strip(), f"{path}: merge: union")
        self.git(self.root, "clone", "--quiet", "--branch", "main", origin.as_posix(), two.as_posix())
        # Both runs append a line to each file; one pushes first, then the other rebases onto it and pushes.
        self.append(one, {"line": "SYNTHETIC run one"})
        self.append(two, {"line": "SYNTHETIC run two"})
        self.commit_step(one)
        self.commit_step(two)
        self.git(one, "pull", "--quiet", "origin", "main")
        for path in (SHADOW, SHADOW_BOXES):
            with self.subTest(path=path):
                lines = [json.loads(text)["line"] for text in (one / path).read_text(encoding="utf-8").splitlines()]
                self.assertEqual(lines, ["SYNTHETIC first", "SYNTHETIC run one", "SYNTHETIC run two"])
                self.assertEqual((two / path).read_bytes(), (one / path).read_bytes())


if __name__ == "__main__":
    unittest.main()
