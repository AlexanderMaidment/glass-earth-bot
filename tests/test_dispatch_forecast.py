"""
The third trigger (scripts/dispatch_forecast.py): it starts a forecast run
only when no run was created lately, says what it did in content-free lines,
never shows its token and never retries a refusal. GitHub is a fake here;
nothing reaches the network, and the script is deployed nowhere.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import support  # noqa: F401  (blocks the network)
from support import OfflineTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import dispatch_forecast as trigger  # noqa: E402

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
FAKE_TOKEN = "SYNTHETIC-dispatch-token"
RUNS_URL = (
    "https://api.github.com/repos/AlexanderMaidment/glass-earth-bot/actions/workflows/"
    "run_bot_on_tournament.yaml/runs?per_page=1"
)
DISPATCH_URL = (
    "https://api.github.com/repos/AlexanderMaidment/glass-earth-bot/actions/workflows/"
    "run_bot_on_tournament.yaml/dispatches"
)


class FakeGitHub:
    def __init__(self, newest_minutes_ago=None, list_status=200, dispatch_status=204, list_body=None):
        self.calls = []
        self.newest_minutes_ago = newest_minutes_ago
        self.list_status = list_status
        self.dispatch_status = dispatch_status
        self.list_body = list_body

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers), body))
        if method == "GET":
            if self.list_body is not None:
                return self.list_status, self.list_body
            runs = []
            if self.newest_minutes_ago is not None:
                created = NOW - timedelta(minutes=self.newest_minutes_ago)
                runs = [{"created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ")}]
            return self.list_status, json.dumps({"workflow_runs": runs}).encode("utf-8")
        return self.dispatch_status, b""


class ThirdTriggerTests(OfflineTestCase):
    def go(self, github, argv=(), token=FAKE_TOKEN):
        said = []
        code = trigger.run(
            list(argv),
            environ={trigger.TOKEN_ENV: token} if token is not None else {},
            transport=github,
            now=lambda: NOW,
            out=said.append,
        )
        return code, said

    def test_it_stays_out_of_the_way_while_another_trigger_is_working(self):
        github = FakeGitHub(newest_minutes_ago=12)
        code, said = self.go(github)
        self.assertEqual(code, 0)
        self.assertEqual([(m, u) for m, u, _, _ in github.calls], [("GET", RUNS_URL)])
        self.assertEqual(
            said,
            ["Third trigger: no run started, because the newest run was created 12 minutes ago, "
             "inside the 25-minute window."],
        )

    def test_it_starts_one_run_when_none_was_created_lately_or_ever(self):
        for minutes in (25, 240, None):
            with self.subTest(minutes=minutes):
                github = FakeGitHub(newest_minutes_ago=minutes)
                code, said = self.go(github)
                self.assertEqual(code, 0)
                self.assertEqual([(m, u) for m, u, _, _ in github.calls], [("GET", RUNS_URL), ("POST", DISPATCH_URL)])
                self.assertEqual(json.loads(github.calls[1][3]), {"ref": "main"})
                self.assertTrue(said[-1].startswith("Third trigger: started run_bot_on_tournament.yaml on main"))

    def test_a_dry_run_reads_and_starts_nothing(self):
        github = FakeGitHub(newest_minutes_ago=90)
        code, said = self.go(github, ["--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual([m for m, _, _, _ in github.calls], ["GET"])
        self.assertIn("Nothing was started.", said[-1])

    def test_the_token_is_sent_only_as_a_header_and_never_shown(self):
        github = FakeGitHub(newest_minutes_ago=90)
        code, said = self.go(github)
        for method, url, headers, body in github.calls:
            self.assertEqual(headers["Authorization"], f"Bearer {FAKE_TOKEN}")
            self.assertNotIn(FAKE_TOKEN, url)
            self.assertNotIn(FAKE_TOKEN.encode(), body or b"")
        self.assertNotIn(FAKE_TOKEN, " ".join(said))

    def test_a_refusal_is_said_by_number_and_never_retried(self):
        for status in (401, 403, 404, 429, 500):
            with self.subTest(list_status=status):
                github = FakeGitHub(newest_minutes_ago=90, list_status=status)
                code, said = self.go(github)
                self.assertEqual(code, 1)
                self.assertEqual(len(github.calls), 1, "no retry and no dispatch after a refused read")
                self.assertIn(f"(HTTP {status})", said[-1])
            with self.subTest(dispatch_status=status):
                github = FakeGitHub(newest_minutes_ago=90, dispatch_status=status)
                code, said = self.go(github)
                self.assertEqual(code, 1)
                self.assertEqual([m for m, _, _, _ in github.calls], ["GET", "POST"])
                self.assertIn(f"starting the workflow was refused (HTTP {status})", said[-1])

    def test_an_answer_it_cannot_read_starts_nothing(self):
        for body in (b"not json", b"{}", b'{"workflow_runs": [{"created_at": "yesterday"}]}'):
            github = FakeGitHub(list_body=body)
            code, said = self.go(github)
            self.assertEqual(code, 1, body)
            self.assertEqual(len(github.calls), 1)
            self.assertIn("not in the shape expected", said[-1])

    def test_settings_it_cannot_use_stop_it_before_any_request(self):
        cases = (
            ([], None),
            (["--repository", "not a repository"], FAKE_TOKEN),
            (["--workflow", "../../secrets"], FAKE_TOKEN),
            (["--ref", "main; rm"], FAKE_TOKEN),
            (["--quiet-minutes", "-5"], FAKE_TOKEN),
        )
        for argv, token in cases:
            github = FakeGitHub(newest_minutes_ago=90)
            code, said = self.go(github, argv, token=token)
            self.assertEqual(code, 2, argv)
            self.assertEqual(github.calls, [])
            self.assertTrue(said[-1].startswith("Third trigger stopped: "))

    def test_no_workflow_runs_it_and_it_needs_no_package(self):
        repo = Path(trigger.__file__).resolve().parent.parent
        for path in (repo / ".github" / "workflows").glob("*.yaml"):
            self.assertNotIn("dispatch_forecast", path.read_text(encoding="utf-8"), path.name)
        source = Path(trigger.__file__).read_text(encoding="utf-8")
        imports = {line.split()[1].split(".")[0] for line in source.splitlines() if line.startswith(("import ", "from "))}
        self.assertEqual(
            imports,
            {"__future__", "argparse", "json", "os", "re", "sys", "urllib", "datetime", "typing"},
        )
        self.assertNotIn("print(", source.replace("out: Callable[[str], Any] = print", ""))


class GitHubWithRuns:
    """
    A fake GitHub that keeps the forecast workflow's runs: a dispatch creates
    a run at the fake clock's time, and the list answers with the newest. Like
    the real workflow's concurrency group, runs never overlap: each starts when
    the one before it ends (RUN_MINUTES later at the most).
    """

    RUN_MINUTES = 35

    def __init__(self, clock):
        self.clock = clock
        self.created = []
        self.dispatches = 0

    def cron(self):
        """GitHub's own schedule (or the computer's dispatcher) creating a run."""
        self.created.append(self.clock())

    def __call__(self, method, url, headers, body):
        if method == "GET":
            runs = [{"created_at": max(self.created).strftime("%Y-%m-%dT%H:%M:%SZ")}] if self.created else []
            return 200, json.dumps({"workflow_runs": runs}).encode()
        self.dispatches += 1
        self.created.append(self.clock())
        return 204, b""

    def run_windows(self):
        """(start, end) of each run, one after another as the concurrency group keeps them."""
        windows, free_at = [], None
        for created in sorted(self.created):
            start = created if free_at is None or created >= free_at else free_at
            windows.append((start, start + timedelta(minutes=self.RUN_MINUTES)))
            free_at = windows[-1][1]
        return windows


class SecondTriggerAloneAndTogether(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
        self.github = GitHubWithRuns(lambda: self.now)
        self.lines = []

    def fire(self):
        return trigger.run(
            [],
            environ={trigger.TOKEN_ENV: FAKE_TOKEN},
            transport=self.github,
            now=lambda: self.now,
            out=self.lines.append,
        )

    def test_the_second_trigger_alone_starts_a_run_and_keeps_them_coming(self):
        # GitHub's cron and the computer are both silent for 3 hours (the time
        # a question is open). The trigger fires at 13, 33 and 53 past the hour.
        start = self.now
        for minute in range(0, 180):
            self.now = start + timedelta(minutes=minute)
            if self.now.minute in (13, 33, 53):
                self.assertEqual(self.fire(), 0)
        created = sorted(self.github.created)
        self.assertEqual(created[0], start + timedelta(minutes=13))  # its first firing starts a run
        gaps = [(b - a).total_seconds() / 60 for a, b in zip(created, created[1:])]
        self.assertLessEqual(max(gaps), 40)  # the 25-minute window and the 20-minute schedule
        # A question that opens at any minute of those 3 hours sees a run start
        # within 40 minutes, inside the watchdog's 60.
        for minute in range(13, 140):
            opened = start + timedelta(minutes=minute)
            first = min(c for c in created if c >= opened)
            self.assertLessEqual((first - opened).total_seconds() / 60, 40)

    def test_two_triggers_at_once_give_one_run(self):
        # Two outside triggers fire in the same minute: the second sees the
        # first one's run inside its window and starts nothing.
        self.now = datetime(2026, 12, 14, 12, 13, tzinfo=timezone.utc)
        self.assertEqual(self.fire(), 0)
        self.assertEqual(self.fire(), 0)
        self.assertEqual(self.github.dispatches, 1)
        self.assertIn("no run started", self.lines[-1])

    def test_a_trigger_right_after_github_cron_starts_nothing(self):
        self.now = datetime(2026, 12, 14, 12, 7, tzinfo=timezone.utc)
        self.github.cron()
        self.now += timedelta(minutes=6)
        self.fire()
        self.assertEqual(self.github.dispatches, 0)
        self.assertEqual(len(self.github.created), 1)

    def test_runs_that_both_get_through_never_overlap(self):
        # If two triggers race (both read before either starts a run), GitHub
        # queues the second behind the first in the workflow's concurrency
        # group, and the bot skips what the first already forecast
        # (tests/test_bot_batch.py). The group is checked here.
        import yaml

        workflow = yaml.safe_load(
            (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "run_bot_on_tournament.yaml")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(workflow["concurrency"], {"group": "glass-earth-forecast", "cancel-in-progress": False})
        self.assertIn("workflow_dispatch", workflow[True])  # PyYAML reads the key "on" as True
        self.github.cron()
        self.github.cron()
        (first, second) = self.github.run_windows()
        self.assertGreaterEqual(second[0], first[1])
