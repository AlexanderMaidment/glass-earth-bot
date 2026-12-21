"""
A run with nothing new to record leaves nothing to commit.

While the season tournament has no open question the bot says so with a
warning (alerts.py, season_empty). Written in every run it was one line in
forecasts/alerts.jsonl and one commit on main every 20 minutes. It is now
raised at most once per UTC day, and the workflow's last step
(scripts/commit_and_push.sh) commits only what changed, so every later run of
that day commits nothing. A run with open questions forecasts and commits as
before, and every other alert is recorded each time, as before.

The runs here are main.py as the tournament workflow calls it, followed by
that workflow's own last step, read from the workflow file. Git works on two
folders the test makes (a checkout and the "origin" it pushes to), never on a
real repository or the network. Questions, models and costs are SYNTHETIC.
The UTC day is one the test sets, so no test depends on the time it runs at.
"""

import contextlib
import io
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import alerts
from alerts import KINDS, ONCE_A_DAY, AlertBook
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase
from test_bot_batch import TYPICAL_COSTS
from test_season import SPRING, SPRING_PRIZES, spring_post

REPO = Path(__file__).resolve().parent.parent
COMMIT_SCRIPT = REPO / "scripts" / "commit_and_push.sh"
WORKFLOW = REPO / ".github" / "workflows" / "run_bot_on_tournament.yaml"
RUN_ID = "123"
# A hard limit on every git and bash call: none may hang a test.
LIMIT_S = 60
EMPTY_SEASON_WARNING = "::warning title=Season tournament has no open question::"
EARLIER_TODAY = "Alerts: none new. Raised earlier today and not recorded again: 1 season_empty."


def _find_bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # Git for Windows brings its own bash, beside git. The bash.exe in
    # System32 starts the Linux subsystem and is not this one.
    git = shutil.which("git")
    if git is None:
        return None
    for folder in list(Path(git).resolve().parents)[:3]:
        candidate = folder / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    return None


GIT = shutil.which("git")
BASH = _find_bash()


def commit_step_command() -> tuple[str, list[str]]:
    """The commit message and the paths of the forecast workflow's last step, from the workflow file."""
    lines = [line.strip() for line in WORKFLOW.read_text(encoding="utf-8").splitlines()]
    (command,) = [line for line in lines if line.startswith("bash scripts/commit_and_push.sh ")]
    parts = shlex.split(command.replace("${{ github.run_id }}", RUN_ID))
    return parts[2], parts[3:]


@unittest.skipUnless(GIT and BASH, "needs git and bash on this computer (Git for Windows has both)")
class QuietRunCase(OfflineTestCase):
    """A checkout the bot runs in, and the workflow's last step to commit what the run wrote."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-quiet-run-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_DAILY_CAP_USD="2.00",
            # No part of this small cap is kept for side runs (tests/test_cap_split.py).
            GLASS_EARTH_SIDE_ALLOWANCE_USD="0",
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_SEASON_TOURNAMENT=SPRING,
            GLASS_EARTH_PRIZE_VALUES=SPRING_PRIZES,
        )
        self.metaculus.posts_page = {"next": None, "previous": None, "results": []}
        self.models.cost_by_model = dict(TYPICAL_COSTS)
        # The UTC day the alerts are recorded on: the test's, not the clock's.
        self.day = "2027-03-01"
        day = mock.patch.object(alerts, "utc_day", lambda moment: self.day)
        day.start()
        self.addCleanup(day.stop)
        self.message, self.paths = commit_step_command()
        self._elsewhere = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._elsewhere.cleanup)
        elsewhere = Path(self._elsewhere.name)
        settings = elsewhere / "gitconfig"
        settings.write_text("", encoding="utf-8")
        # No setting of this computer's git reaches these calls, and none of theirs leaves the test.
        self.git_env = {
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
        origin = elsewhere / "origin.git"
        self.git("init", "--quiet", "--bare", origin.as_posix())
        self.git("init", "--quiet")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        self.git("remote", "add", "origin", origin.as_posix())
        Path("README.md").write_text("SYNTHETIC checkout.\n", encoding="utf-8")
        self.git("add", "README.md")
        self.git("commit", "--quiet", "-m", "SYNTHETIC first commit")
        self.git("push", "--quiet", "origin", "HEAD:main")

    def git(self, *arguments: str) -> str:
        done = subprocess.run(
            [GIT, *arguments], env=self.git_env, capture_output=True, text=True, timeout=LIMIT_S
        )
        self.assertEqual(done.returncode, 0, f"git {' '.join(arguments)}: {done.stdout}{done.stderr}")
        return done.stdout.strip()

    def run_bot(self) -> str:
        """main.py exactly as the workflow's "Run bot" step calls it. Returns what the run's log shows."""
        import main

        with contextlib.redirect_stdout(io.StringIO()) as console:
            main.run([])
        return console.getvalue()

    def commit_step(self) -> tuple[str, list[str]]:
        """The workflow's last step. Returns what it said and the files of the commit it made, if any."""
        before = self.git("rev-parse", "HEAD")
        done = subprocess.run(
            [BASH, COMMIT_SCRIPT.as_posix(), self.message, *self.paths],
            env=self.git_env,
            capture_output=True,
            text=True,
            timeout=LIMIT_S,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        after = self.git("rev-parse", "HEAD")
        # Whatever it did, the checkout and the origin end on the same commit.
        self.assertEqual(self.git("ls-remote", "origin", "refs/heads/main").split()[0], after)
        files = sorted(self.git("show", "--name-only", "--format=", "HEAD").split()) if after != before else []
        return done.stdout, files

    def commits(self) -> int:
        return int(self.git("rev-list", "--count", "HEAD"))

    def checkout_files(self) -> dict[str, bytes]:
        """Every file of the checkout outside .git, with its bytes."""
        here = Path.cwd()
        return {
            path.relative_to(here).as_posix(): path.read_bytes()
            for path in sorted(here.rglob("*"))
            if path.is_file() and ".git" not in path.relative_to(here).parts
        }

    def alert_lines(self, kind: str | None = None) -> list[dict]:
        lines = self.read_jsonl("forecasts/alerts.jsonl")
        return [line for line in lines if kind is None or line["kind"] == kind]


class EmptySeasonTests(QuietRunCase):
    def test_the_workflow_commits_the_file_the_alerts_are_written_to(self):
        self.assertEqual(self.message, f"Ledger: forecasts submitted in run {RUN_ID}")
        for path in ("forecasts/alerts.jsonl", "forecasts/ledger.jsonl", "forecasts/spend.jsonl"):
            self.assertIn(path, self.paths)
        self.assertEqual(alerts.ALERTS_PATH.as_posix(), "forecasts/alerts.jsonl")

    def test_one_warning_a_utc_day_and_no_commit_after_it(self):
        first = self.run_bot()
        self.assertIn(EMPTY_SEASON_WARNING, first)
        self.assertIn("Alerts: 1 (1 season_empty).", first)
        self.assertEqual([line["utc_day"] for line in self.alert_lines()], ["2027-03-01"])
        said, files = self.commit_step()
        self.assertIn("Pushed to main.", said)
        self.assertEqual(files, ["forecasts/alerts.jsonl"])
        self.assertEqual(self.commits(), 2)

        # Three later runs of the same UTC day: nothing said twice, nothing
        # written, nothing committed.
        for _ in range(3):
            before = self.checkout_files()
            later = self.run_bot()
            self.assertNotIn("Season tournament has no open question", later)
            self.assertIn(EARLIER_TODAY, later)
            self.assertEqual(self.checkout_files(), before)
            said, files = self.commit_step()
            self.assertIn("Nothing new to commit.", said)
            self.assertEqual(files, [])
        self.assertEqual(self.commits(), 2)
        self.assertEqual(len(self.alert_lines()), 1)

        # The next UTC day: once more, and then quiet again.
        self.day = "2027-03-02"
        self.assertIn(EMPTY_SEASON_WARNING, self.run_bot())
        said, files = self.commit_step()
        self.assertEqual(files, ["forecasts/alerts.jsonl"])
        self.assertIn(EARLIER_TODAY, self.run_bot())
        said, files = self.commit_step()
        self.assertIn("Nothing new to commit.", said)
        self.assertEqual(self.commits(), 3)
        self.assertEqual([line["utc_day"] for line in self.alert_lines("season_empty")], ["2027-03-01", "2027-03-02"])
        self.assertEqual(len(self.alert_lines()), 2)

        # Nothing was forecast, paid for or posted in any of these runs.
        self.assertEqual(self.models.calls, [])
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertEqual(self.read_jsonl("forecasts/spend.jsonl"), [])

    def test_questions_that_open_later_in_the_day_are_forecast_and_committed(self):
        self.run_bot()
        self.commit_step()
        self.metaculus.posts_page["results"] = [spring_post(1), spring_post(2)]
        console = self.run_bot()
        self.assertNotIn("season_empty", console)
        self.assertEqual(sorted(f["question"] for f in self.metaculus.forecasts()), [70001, 70002])
        said, files = self.commit_step()
        self.assertIn("Pushed to main.", said)
        self.assertIn("forecasts/ledger.jsonl", files)
        self.assertIn("forecasts/spend.jsonl", files)
        self.assertNotIn("forecasts/alerts.jsonl", files)


class OpenQuestionsTests(QuietRunCase):
    def setUp(self):
        super().setUp()
        self.metaculus.posts_page["results"] = [spring_post(n) for n in (1, 2, 3)]

    def test_a_run_with_open_questions_forecasts_and_commits_as_before(self):
        console = self.run_bot()
        self.assertEqual(sorted(f["question"] for f in self.metaculus.forecasts()), [70001, 70002, 70003])
        self.assertEqual(len(self.metaculus.comments()), 3)
        self.assertIn("Alerts: none.", console)
        self.assertEqual(self.alert_lines(), [])
        calls = [r for r in self.read_jsonl("forecasts/spend.jsonl") if r["event"] == "model_call"]
        self.assertEqual({r["question_id"] for r in calls}, {70001, 70002, 70003})
        self.assertEqual({r["run_mode"] for r in calls}, {"tournament"})

        said, files = self.commit_step()
        self.assertIn("Pushed to main.", said)
        self.assertEqual(files, ["forecasts/ledger.jsonl", "forecasts/sealed_boxes.jsonl", "forecasts/spend.jsonl"])
        self.assertEqual(self.git("log", "-1", "--format=%s"), f"Ledger: forecasts submitted in run {RUN_ID}")
        self.assertEqual(self.commits(), 2)
        # The commit holds the files as the run left them.
        self.assertEqual(self.git("status", "--porcelain", "--", *self.paths), "")

    def test_a_run_whose_questions_are_all_forecast_already_commits_nothing(self):
        self.run_bot()
        self.commit_step()
        paid = len(self.models.calls)
        before = self.checkout_files()
        console = self.run_bot()
        self.assertIn("Alerts: none.", console)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertEqual(len(self.models.calls), paid)
        self.assertEqual(self.checkout_files(), before)
        said, files = self.commit_step()
        self.assertIn("Nothing new to commit.", said)
        self.assertEqual(files, [])
        self.assertEqual(self.commits(), 2)


class OnceADayTests(OfflineTestCase):
    """The alert book itself, with a clock the test sets."""

    PATH = Path("forecasts/alerts.jsonl")
    SEASON = "33121: no open question; check GLASS_EARTH_SEASON_TOURNAMENT"
    OTHER_SEASON = "spring-futureeval-2027: no open question; check GLASS_EARTH_SEASON_TOURNAMENT"

    def book(self, moment: datetime, **settings):
        said: list[str] = []
        book = AlertBook(
            path=self.PATH,
            run_mode="tournament",
            github_actions=True,
            enabled=True,
            out=said.append,
            clock=lambda: moment,
            **settings,
        )
        return book, said

    def lines(self):
        return self.read_jsonl(self.PATH)

    def test_the_once_a_day_kinds_are_the_ones_that_stay_true_run_after_run(self):
        # forecast_overdue (watchdog.py) stays true in every run until the
        # question is forecast, and question_given_up (GLASS_EARTH_MAX_FAILED_RUNS)
        # in every run after it, so each is said once a day per question;
        # credit_runway (credit.py, L6) stays true until the key is topped up.
        # setting_ignored (parity on beside an ensemble above one) stays true
        # until a setting is changed: Alex's ruling 9 of 21 Dec 2026.
        self.assertEqual(
            ONCE_A_DAY,
            frozenset({"season_empty", "forecast_overdue", "question_given_up", "credit_runway", "setting_ignored"}),
        )
        self.assertEqual(KINDS["setting_ignored"][0], "warning")
        self.assertEqual(KINDS["credit_runway"][0], "error")
        self.assertEqual(KINDS["question_given_up"][0], "error")
        self.assertEqual(KINDS["season_empty"][0], "warning")
        self.assertEqual(KINDS["forecast_overdue"][0], "error")

    def test_one_line_a_day_for_each_tournament(self):
        morning = datetime(2027, 3, 1, 0, 5, tzinfo=timezone.utc)
        first, said = self.book(morning)
        self.assertTrue(first.add("season_empty", detail=self.SEASON).new_today)
        self.assertTrue(first.add("season_empty", detail=self.OTHER_SEASON).new_today)
        # Met again in the same run: not said, not written.
        self.assertFalse(first.add("season_empty", detail=self.SEASON).new_today)
        self.assertEqual(len(self.lines()), 2)
        self.assertEqual(len(said), 2)
        self.assertEqual(len(first.alerts), 2)
        self.assertEqual(
            first.summary_line(),
            "Alerts: 2 (2 season_empty). Raised earlier today and not recorded again: 1 season_empty.",
        )

        late, said = self.book(datetime(2027, 3, 1, 23, 59, 59, tzinfo=timezone.utc))
        self.assertFalse(late.add("season_empty", detail=self.SEASON).new_today)
        self.assertEqual(said, [])
        self.assertEqual(late.alerts, [])
        self.assertEqual(len(self.lines()), 2)
        self.assertEqual(late.summary_line(), EARLIER_TODAY)
        self.assertIsNone(late.finish())

        next_day, said = self.book(datetime(2027, 3, 2, 0, 0, 1, tzinfo=timezone.utc))
        self.assertTrue(next_day.add("season_empty", detail=self.SEASON).new_today)
        self.assertEqual(len(said), 1)
        self.assertEqual([line["utc_day"] for line in self.lines()], ["2027-03-01", "2027-03-01", "2027-03-02"])
        self.assertEqual(next_day.summary_line(), "Alerts: 1 (1 season_empty).")

    def test_every_other_alert_is_recorded_each_time_as_before(self):
        cases = (
            ("left_for_next_run", {"detail": "3 question(s) left"}),
            ("listing_failed", {"detail": "33121: ConnectionError"}),
            ("skipped_daily_cap", {"question_id": 70001}),
            ("retry_used", {"question_id": 70002}),
        )
        moment = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
        for kind, where in cases:
            with self.subTest(kind=kind):
                written = len(self.lines())
                first, said_first = self.book(moment)
                later, said_later = self.book(moment)
                self.assertTrue(first.add(kind, **where).new_today)
                self.assertFalse(later.add(kind, **where).new_today)
                self.assertEqual(len(self.lines()), written + 2)
                self.assertEqual((len(said_first), len(said_later)), (1, 1))
                self.assertEqual(len(later.alerts), 1)
                self.assertEqual(later.raised_earlier_today, [])
                self.assertEqual(later.summary_line(), f"Alerts: 1 (1 {kind}).")

    def test_a_new_error_still_fails_the_run_beside_a_warning_raised_earlier(self):
        moment = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
        first, _ = self.book(moment)
        first.add("season_empty", detail=self.SEASON)
        later, _ = self.book(moment)
        later.add("season_empty", detail=self.SEASON)
        later.add("skipped_daily_cap", question_id=70001)
        summary = Path("step_summary.md")
        message = later.finish(str(summary))
        self.assertIsNotNone(message)
        self.assertIn("1 new error-level alert(s) in this run (skipped_daily_cap)", message)
        page = summary.read_text(encoding="utf-8")
        self.assertIn("Alerts: 1 (1 skipped_daily_cap). Raised earlier today and not recorded again: 1 season_empty.", page)
        self.assertNotIn("no open question", page)

    def test_the_summary_page_of_a_quiet_run_says_the_warning_was_raised_earlier(self):
        moment = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
        first, _ = self.book(moment)
        first.add("season_empty", detail=self.SEASON)
        later, _ = self.book(moment)
        later.add("season_empty", detail=self.SEASON)
        summary = Path("step_summary.md")
        self.assertIsNone(later.finish(str(summary)))
        self.assertIn(EARLIER_TODAY, summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
