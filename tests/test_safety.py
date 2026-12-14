"""
Repository-wide safety checks: the pinned litellm is not the compromised
release, publishing stays switched off by default, every workflow that can
spend records its spending (and any low-credit warning day), every workflow
that runs the bot gets the ledger key from its secrets and commits each
sealed line with its box, and Glass Earth text has no em dashes.
"""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"
EM_DASH = chr(0x2014)


def text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


class DependencyTests(unittest.TestCase):
    def test_locked_litellm_is_not_the_compromised_release(self):
        # The FutureEval resources page (read 2026-11-03) reports that
        # litellm 1.107.0 on PyPI (21 Oct 2026) carried credential-stealing
        # malware. The lock must never resolve to it.
        lock = text(REPO / "uv.lock")
        match = re.search(r'name = "litellm"\nversion = "([^"]+)"', lock)
        self.assertIsNotNone(match)
        self.assertNotEqual(match.group(1), "1.107.0")

    def test_workflows_install_from_the_lock(self):
        for path in WORKFLOWS.glob("*.yaml"):
            for line in text(path).splitlines():
                if "uv sync" in line:
                    self.assertIn("--locked", line, f"{path.name}: {line.strip()}")


class WorkflowGateTests(unittest.TestCase):
    def test_publishing_workflows_stay_off_without_their_switches(self):
        self.assertIn("if: vars.GLASS_EARTH_LIVE == 'true'", text(WORKFLOWS / "run_bot_on_tournament.yaml"))
        self.assertIn("if: vars.GLASS_EARTH_CUP_LIVE == 'true'", text(WORKFLOWS / "run_bot_on_metaculus_cup.yaml"))
        test_bot = text(WORKFLOWS / "test_bot.yaml")
        self.assertIn("default: false", test_bot)
        self.assertIn("--dry-run", test_bot)

    def test_spending_workflows_share_one_queue_test_first_and_commit_spend(self):
        for name in ("run_bot_on_tournament.yaml", "run_bot_on_metaculus_cup.yaml", "test_bot.yaml"):
            body = text(WORKFLOWS / name)
            # The forecast workflow queues alone, so no other workflow can
            # cancel a waiting forecast run; the rest share one queue.
            group = "glass-earth-forecast" if name == "run_bot_on_tournament.yaml" else "glass-earth-model-spend"
            self.assertEqual(re.findall(r"^\s*group:\s*(\S+)\s*$", body, re.M), [group], name)
            self.assertIn("cancel-in-progress: false", body, name)
            self.assertIn("forecasts/spend.jsonl", body, name)
            if name == "run_bot_on_tournament.yaml":
                # A failing offline test must never stop a forecast run (plan
                # guard 8): the suite runs on pushes instead (offline_tests.yaml).
                self.assertNotIn("Run the offline tests", body, name)
            else:
                self.assertLess(body.index("Run the offline tests"), body.index("- name: Run bot"), name)
            self.assertIn("GLASS_EARTH_DAILY_CAP_USD: ${{ vars.GLASS_EARTH_DAILY_CAP_USD }}", body, name)
            # The cap's end date, after which it is the default US$2.00 again.
            self.assertIn(
                "GLASS_EARTH_DAILY_CAP_UNTIL_UTC: ${{ vars.GLASS_EARTH_DAILY_CAP_UNTIL_UTC }}", body, name
            )
            # What a question needs left of the cap to start, per Opus forecast.
            self.assertIn(
                "GLASS_EARTH_QUESTION_RESERVATION_USD: ${{ vars.GLASS_EARTH_QUESTION_RESERVATION_USD }}",
                body,
                name,
            )
            # The last step runs even after a failed bot step, and commits
            # the day a run failed on purpose to warn of low credit.
            last_step = body[body.rindex("- name:"):]
            self.assertIn("if: always()", last_step, name)
            self.assertIn("bash scripts/commit_and_push.sh", last_step, name)
            self.assertIn("forecasts/credit_warnings.jsonl", last_step, name)
            # The forecasting setup comes from repository variables too.
            self.assertIn("GLASS_EARTH_ENSEMBLE_SIZE: ${{ vars.GLASS_EARTH_ENSEMBLE_SIZE }}", body, name)
            self.assertIn("GLASS_EARTH_HIGH_VALUE_MODEL: ${{ vars.GLASS_EARTH_HIGH_VALUE_MODEL }}", body, name)

    def test_workflows_that_run_the_bot_pass_the_ledger_key_and_commit_the_boxes(self):
        uses_main = sorted(p.name for p in WORKFLOWS.glob("*.yaml") if "main.py" in text(p))
        # The day-1 listing test runs main.py only with --list-only, which
        # stops before any model call or post (tests/test_season.py), so it
        # is not a workflow that runs the bot and must hold no ledger key.
        listing = text(WORKFLOWS / "listing_test.yaml")
        self.assertEqual(re.findall(r"main\.py[^\n]*", listing), ["main.py --list-only"])
        runs_bot = [name for name in uses_main if name != "listing_test.yaml"]
        self.assertEqual(runs_bot, ["run_bot_on_metaculus_cup.yaml", "run_bot_on_tournament.yaml", "test_bot.yaml"])
        for path in WORKFLOWS.glob("*.yaml"):
            body = text(path)
            # The key comes only from the repository's secrets, and only the
            # step that runs the bot gets it.
            self.assertNotIn("vars.GLASS_EARTH_LEDGER_KEY", body, path.name)
            self.assertEqual(body.count("secrets.GLASS_EARTH_LEDGER_KEY"), 1 if path.name in runs_bot else 0, path.name)
            if path.name not in runs_bot:
                continue
            run_step = body[body.index("- name: Run bot"):]
            run_step = run_step[: run_step.index("- name:", 1)]
            self.assertIn("GLASS_EARTH_LEDGER_KEY: ${{ secrets.GLASS_EARTH_LEDGER_KEY }}", run_step, path.name)
            # A sealed line is committed with its box, so neither is ever left behind.
            last_step = body[body.rindex("- name:"):]
            self.assertIn("forecasts/ledger.jsonl forecasts/sealed_boxes.jsonl", last_step, path.name)

    def test_the_bot_workflows_show_only_content_free_output(self):
        for name in (
            "run_bot_on_tournament.yaml",
            "run_bot_on_metaculus_cup.yaml",
            "test_bot.yaml",
            "offline_tests.yaml",
        ):
            body = text(WORKFLOWS / name)
            if name == "run_bot_on_tournament.yaml":
                # The forecast workflow runs no tests (offline_tests.yaml does).
                self.assertNotIn("upload-artifact", body, name)
                self.assertIn("uv run python main.py", body, name)
                continue
            # The offline tests' own output goes to a file on the runner; the
            # log shows only the result and any failing test's name.
            step = body[body.index("- name: Run the offline tests"):]
            step = (step + "\n- name: end")[: (step + "\n- name: end").index("- name:", 1)]
            self.assertIn('log="$RUNNER_TEMP/offline-tests.log"', step, name)
            self.assertIn('python -m unittest discover -s tests > "$log" 2>&1', step, name)
            shown = [
                line.strip()
                for line in step.splitlines()
                if line.strip().startswith(("grep", "cat", "tail", "head", "echo", "tee", "printf"))
            ]
            self.assertEqual(
                shown,
                ["grep -E '^(Ran |OK)' \"$log\"", "grep -E '^(Ran |FAILED|FAIL: |ERROR: )' \"$log\" || true"],
                name,
            )
            # Nothing from the runner is uploaded, and the bot is run as main.py.
            self.assertNotIn("upload-artifact", body, name)
            if name != "offline_tests.yaml":
                self.assertIn("uv run python main.py", body, name)
        # main.py run as a script goes through main(), which keeps a live run
        # on GitHub Actions quiet (run_log.py).
        self.assertTrue(text(REPO / "main.py").rstrip().endswith('if __name__ == "__main__":\n    sys.exit(main())'))

    def test_every_workflow_given_the_model_key_shares_the_spend_queue(self):
        # Any workflow that can call a model, now or later, queues: the
        # forecast workflow alone in its own group, so that nothing else can
        # cancel a waiting forecast run, and every other one in the shared
        # group. Each runs its tests first, passes the cap and commits what
        # it spent.
        for path in sorted(WORKFLOWS.glob("*.yaml")):
            body = text(path)
            if "secrets.OPENROUTER_API_KEY" not in body:
                continue
            # The shadow has its own group and caps, checked in test_shadow_workflow.py.
            if path.name == "shadow_loop.yaml":
                continue
            group = "glass-earth-forecast" if path.name == "run_bot_on_tournament.yaml" else "glass-earth-model-spend"
            self.assertIn(f"group: {group}", body, path.name)
            self.assertIn("cancel-in-progress: false", body, path.name)
            self.assertIn("forecasts/spend.jsonl", body, path.name)
            if path.name != "run_bot_on_tournament.yaml":
                self.assertIn("- name: Run the offline tests", body, path.name)
            self.assertIn("GLASS_EARTH_DAILY_CAP_USD: ${{ vars.GLASS_EARTH_DAILY_CAP_USD }}", body, path.name)
            self.assertIn(
                "GLASS_EARTH_HIGH_VALUE_RESERVE_USD: ${{ vars.GLASS_EARTH_HIGH_VALUE_RESERVE_USD }}",
                body,
                path.name,
            )

    def test_the_offline_suite_runs_on_pushes_and_never_before_a_forecast_run(self):
        # Plan guard 8: one failing offline test must not stop a forecast run.
        forecast = text(WORKFLOWS / "run_bot_on_tournament.yaml")
        self.assertNotIn("unittest", forecast)
        self.assertLess(forecast.index("- name: Install dependencies"), forecast.index("- name: Run bot"))
        between = forecast[forecast.index("- name: Install dependencies"): forecast.index("- name: Run bot")]
        self.assertEqual(between.count("- name:"), 1, "no step between installing and running the bot")
        tests = text(WORKFLOWS / "offline_tests.yaml")
        for trigger in ("  push:", "  pull_request:", "  workflow_dispatch:"):
            self.assertIn(trigger, tests)
        # Commits that only add forecast records do not start it.
        self.assertIn('- "forecasts/**"', tests)
        # It can spend nothing and write nothing: no secret, no variable, read-only.
        self.assertNotIn("secrets.", tests)
        self.assertNotIn("vars.", tests)
        self.assertIn("contents: read", tests)
        self.assertNotIn("contents: write", tests)
        self.assertNotIn("main.py", tests)
        self.assertIn("uv sync --locked", tests)
        self.assertIn("timeout-minutes:", tests)

    def test_learning_loop_is_gated_queued_tested_first_and_commits_its_records(self):
        body = text(WORKFLOWS / "learning_loop.yaml")
        self.assertIn("if: vars.GLASS_EARTH_LIVE == 'true'", body)
        self.assertIn('- cron: "0 21 * * *"', body)
        self.assertIn("workflow_dispatch:", body)
        self.assertIn("group: glass-earth-model-spend", body)
        self.assertIn("cancel-in-progress: false", body)
        self.assertLess(
            body.index("- name: Run the offline tests"), body.index("- name: Run the learning loop")
        )
        self.assertIn("python scripts/learning_loop.py", body)
        self.assertIn("METACULUS_TOKEN: ${{ secrets.METACULUS_TOKEN }}", body)
        self.assertIn("OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}", body)
        commit = body[body.index("- name: Commit the lessons") :]
        self.assertIn("if: always()", commit)
        for path in ("LESSONS.md", "forecasts/learning_state.json", "forecasts/spend.jsonl"):
            self.assertIn(path, commit)
        self.assertIn("scripts/commit_and_push.sh", commit)

    def test_spend_log_merges_like_the_ledger(self):
        attributes = text(REPO / ".gitattributes")
        self.assertIn("forecasts/ledger.jsonl merge=union", attributes)
        self.assertIn("forecasts/sealed_boxes.jsonl merge=union", attributes)
        self.assertIn("forecasts/spend.jsonl merge=union", attributes)
        self.assertIn("forecasts/credit_warnings.jsonl merge=union", attributes)
        self.assertIn("forecasts/** -text", attributes)

    def test_env_and_dry_run_output_are_ignored(self):
        ignore = text(REPO / ".gitignore")
        self.assertRegex(ignore, r"(?m)^\.env$")
        self.assertIn("forecasts/dry_run/", ignore)


class TextTests(unittest.TestCase):
    GLASS_EARTH_FILES = [
        "main.py",
        "ledger.py",
        "sealed_ledger.py",
        "run_log.py",
        "bot_helpers.py",
        "spend.py",
        "credit.py",
        "routing.py",
        "reforecast.py",
        "metered_llm.py",
        "GLASS_EARTH.md",
        "forecasts/README.md",
        "scripts/go_live.py",
        "scripts/backup_salts.py",
        "scripts/commit_and_push.sh",
        "scripts/timestamp_ledger.py",
        "scripts/learning_loop.py",
        "LESSONS.md",
        "forecasts/learning_state.json",
    ]

    def files(self):
        paths = [REPO / name for name in self.GLASS_EARTH_FILES]
        paths += sorted((REPO / "tests").rglob("*.py")) + sorted((REPO / "tests").rglob("*.json"))
        paths += sorted(WORKFLOWS.glob("*.yaml"))
        return [p for p in paths if p.exists()]

    def test_no_em_dashes(self):
        for path in self.files():
            self.assertNotIn(EM_DASH, text(path), str(path.relative_to(REPO)))

    def test_no_key_shaped_strings(self):
        pattern = re.compile(r"sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}")
        for path in self.files():
            self.assertIsNone(pattern.search(text(path)), str(path.relative_to(REPO)))


if __name__ == "__main__":
    unittest.main()
