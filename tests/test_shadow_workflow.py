"""
The shadow's workflow (.github/workflows/shadow_loop.yaml) and its log
script (scripts/shadow_log.sh), read as text as the other workflow tests do:
its own group that never cancels, no live group and no live entry point,
triggers that no push or pull request can start, every job off until the
repository variable is true, each job holding only its own secrets, the
least permissions, installs from the lock, quiet runs, uploads that are
encrypted or content-free, and pushes only to shadow-log, never forced. The
smoke job (scripts/shadow_smoke.py) runs only when started by hand in mode
smoke, with the OpenRouter key alone.
"""

import support  # noqa: F401  isort: skip  (the repository on sys.path, every network connection refused)

import importlib.util
import os
import re
import shutil
import sys
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import shadow
from support import REPO

WORKFLOWS = REPO / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "shadow_loop.yaml"
LOG_SCRIPT = REPO / "scripts" / "shadow_log.sh"
SMOKE_SCRIPT = REPO / "scripts" / "shadow_smoke.py"
LIVE_WORKFLOW = WORKFLOWS / "run_bot_on_tournament.yaml"
NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)


def text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def jobs(body: str) -> dict[str, str]:
    """Each job's text, by its id (two spaces in, under jobs:)."""
    after = body[body.index("\njobs:\n") + len("\njobs:\n"):]
    blocks: dict[str, list[str]] = {}
    current = None
    for line in after.splitlines():
        match = re.match(r"^  ([a-z_]+):\s*$", line)
        if match:
            current = match.group(1)
            blocks[current] = []
        elif current is not None:
            blocks[current].append(line)
    return {name: "\n".join(lines) for name, lines in blocks.items()}


def steps(job: str) -> list[str]:
    """A job's steps, each as its text."""
    found: list[list[str]] = []
    for line in job.splitlines():
        if line.startswith("      - "):
            found.append([line])
        elif found and (line.startswith("        ") or not line.strip()):
            found[-1].append(line)
    return ["\n".join(lines) for lines in found]


def field(block: str, name: str) -> str | None:
    match = re.search(rf"^\s*-?\s*{re.escape(name)}:\s*(.+?)\s*$", block, re.M)
    return match.group(1) if match else None


def secrets_in(block: str) -> set[str]:
    return set(re.findall(r"secrets\.([A-Z_]+)", block))


def smoke_module():
    """scripts/shadow_smoke.py, loaded once."""
    if "shadow_smoke" not in sys.modules:
        spec = importlib.util.spec_from_file_location("shadow_smoke", SMOKE_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        sys.modules["shadow_smoke"] = module
        spec.loader.exec_module(module)
    return sys.modules["shadow_smoke"]


class Workflow(unittest.TestCase):
    def setUp(self):
        self.body = text(WORKFLOW)
        self.jobs = jobs(self.body)

    def test_parses_as_yaml(self):
        # PyYAML comes with the locked dependencies. A plain value holding ": " fails here, as it does on GitHub.
        import yaml

        workflow = yaml.safe_load(self.body)
        self.assertEqual(set(workflow["jobs"]), set(self.jobs))
        self.assertEqual(set(workflow[True]), {"workflow_run", "schedule", "workflow_dispatch"})  # "on" reads as True
        self.assertEqual(workflow["concurrency"], {"group": "glass-earth-shadow", "cancel-in-progress": False})
        self.assertEqual(workflow["permissions"], {})
        self.assertEqual(workflow["jobs"]["smoke"]["permissions"], {"contents": "read"})
        for name, job in workflow["jobs"].items():
            for step in job["steps"]:
                if "run" in step:
                    self.assertIsInstance(step["run"], str, name)

    def test_own_group_and_never_cancels(self):
        self.assertEqual(re.findall(r"^\s*group:\s*(\S+)\s*$", self.body, re.M), ["glass-earth-shadow"])
        self.assertEqual(re.findall(r"^\s*cancel-in-progress:\s*(\S+)\s*$", self.body, re.M), ["false"])
        for path in WORKFLOWS.glob("*.yaml"):
            if path != WORKFLOW:
                self.assertNotIn("glass-earth-shadow", text(path), path.name)

    def test_no_live_group_name_and_no_main_py(self):
        for banned in (
            "main.py",
            "glass-earth-forecast",
            "glass-earth-model-spend",
            "secrets.GLASS_EARTH_LEDGER_KEY",
            "GLASS_EARTH_LEDGER_KEY",
            "commit_and_push.sh",
            "forecasts/spend.jsonl",
            "GLASS_EARTH_LIVE",
        ):
            self.assertNotIn(banned, self.body, banned)
        # The live ledger is only read, by the cards job.
        self.assertEqual(self.body.count("forecasts/"), 1)
        self.assertIn("--ledger forecasts/ledger.jsonl", self.jobs["cards"])

    def test_triggers(self):
        on = self.body[self.body.index("\non:\n") + 1 : self.body.index("\nconcurrency:")]
        triggers = re.findall(r"^  ([a-z_]+):", on, re.M)
        self.assertEqual(triggers, ["workflow_run", "schedule", "workflow_dispatch"])
        for banned in ("push", "pull_request", "pull_request_target", "workflow_call", "repository_dispatch",
                       "issue_comment", "release"):
            self.assertNotIn(banned, triggers)
        live_name = re.search(r"^name: (.+)$", text(LIVE_WORKFLOW), re.M).group(1).strip()
        self.assertIn(f'workflows: ["{live_name}"]', on)
        self.assertIn("types: [completed]", on)
        self.assertIn("branches: [main]", on)
        self.assertEqual(re.findall(r'cron: "([^"]+)"', on), ["17,37,57 * * * *"])
        self.assertIn("options: [shadow, smoke]", on)
        self.assertIn("default: shadow", on)

    def test_every_job_is_gated_off(self):
        self.assertEqual(set(self.jobs), {"cards", "loop", "record", "smoke"})
        cards, loop, record = self.jobs["cards"], self.jobs["loop"], self.jobs["record"]
        self.assertEqual(
            field(cards, "if"),
            "vars.GLASS_EARTH_SHADOW == 'true' && (github.event_name != 'workflow_dispatch' || inputs.mode == 'shadow')",
        )
        # The later jobs run only on the cards job's outputs, which a skipped cards job never sets.
        self.assertEqual(field(loop, "needs"), "cards")
        self.assertEqual(field(loop, "if"), "needs.cards.outputs.loop == 'yes'")
        self.assertEqual(field(record, "needs"), "[cards, loop]")
        self.assertEqual(field(record, "if"), "always() && needs.cards.outputs.record == 'yes'")
        # The switch is read again in Python: unset plans nothing and asks nothing.
        self.assertIn("GLASS_EARTH_SHADOW: ${{ vars.GLASS_EARTH_SHADOW }}", cards)
        self.assertIn("GLASS_EARTH_SHADOW: ${{ vars.GLASS_EARTH_SHADOW }}", loop)
        # The smoke job runs only when started by hand in mode smoke: starting it is the yes to spend.
        smoke = self.jobs["smoke"]
        self.assertEqual(field(smoke, "if"), "github.event_name == 'workflow_dispatch' && inputs.mode == 'smoke'")
        self.assertIsNone(field(smoke, "needs"))
        self.assertNotIn("GLASS_EARTH_SHADOW:", smoke)
        self.assertIn("--yes-spend-up-to 3.00", smoke)

        class Refuses:
            def __getattr__(self, name):
                raise AssertionError(f"{name} was used with the shadow off")

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "github_output"
            paths = shadow.CardsPaths(Path(folder) / "ledger.jsonl", Path(folder) / "log", Path(folder) / "handoff")
            with mock.patch.object(shadow.run_log, "show"):
                code = shadow.cards_command({"GITHUB_OUTPUT": str(out)}, now=NOW, paths=paths, reader=Refuses(),
                                            api=Refuses())
            self.assertEqual(code, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), "loop=no\nrecord=no\n")
            self.assertFalse(paths.out_dir.exists())

    def test_each_job_holds_only_its_secrets(self):
        self.assertEqual(secrets_in(self.jobs["cards"]), {"METACULUS_TOKEN", "GITHUB_TOKEN", "GLASS_EARTH_SHADOW_HANDOFF_KEY"})
        self.assertEqual(
            secrets_in(self.jobs["loop"]),
            {"OPENROUTER_API_KEY", "GLASS_EARTH_SHADOW_HANDOFF_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"},
        )
        self.assertEqual(secrets_in(self.jobs["record"]), set())
        self.assertEqual(secrets_in(self.jobs["smoke"]), {"OPENROUTER_API_KEY"})
        # Nothing outside the jobs, and every env is a step's own.
        self.assertEqual(secrets_in(self.body[: self.body.index("\njobs:\n")]), set())
        for line in self.body.splitlines():
            if line.strip() == "env:":
                self.assertEqual(len(line) - len(line.lstrip()), 8, line)
        # The loop job, which reads the cards, and the smoke job have no Metaculus token at all.
        self.assertNotIn("METACULUS", self.jobs["loop"])
        self.assertNotIn("METACULUS", self.jobs["smoke"])
        self.assertNotIn("ASKNEWS", self.jobs["smoke"])
        # AskNews's keys only while its switch is on.
        for name in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"):
            self.assertIn(
                f"{name}: ${{{{ vars.GLASS_EARTH_SHADOW_ASKNEWS == 'on' && secrets.{name} || '' }}}}", self.jobs["loop"]
            )
        # Secrets reach only the step that runs shadow.py, or the smoke test.
        for job in self.jobs.values():
            for step in steps(job):
                if secrets_in(step):
                    self.assertTrue("uv run python shadow.py" in step or "uv run python scripts/shadow_smoke.py" in step,
                                    step)

    def test_the_plan_step_knows_whether_the_log_was_checked_out(self):
        # The checkout of shadow-log goes on after an error (the branch is absent before the first record run),
        # so its outcome goes to the plan step, which halts when the branch exists but was not checked out.
        cards = steps(self.jobs["cards"])
        [log] = [step for step in cards if field(step, "ref") == "shadow-log"]
        self.assertEqual((field(log, "id"), field(log, "continue-on-error")), ("log", "true"))
        [plan] = [step for step in cards if field(step, "id") == "cards"]
        self.assertIn(f"          {shadow.LOG_CHECKOUT_ENV}: ${{{{ steps.log.outcome }}}}\n", plan + "\n")
        self.assertLess(cards.index(log), cards.index(plan))

    def test_permissions_and_credentials(self):
        self.assertIn("\npermissions: {}\n", self.body)
        expected = {
            "cards": ["contents: read", "actions: read"],
            "loop": ["contents: read"],
            "record": ["contents: write"],
            "smoke": ["contents: read"],
        }
        for name, wanted in expected.items():
            job = self.jobs[name]
            block = job[job.index("    permissions:\n") + len("    permissions:\n"):]
            granted = []
            for line in block.splitlines():
                if not line.startswith("      "):
                    break
                granted.append(line.split("#")[0].strip())
            self.assertEqual(granted, wanted, name)
        for name, job in self.jobs.items():
            checkouts = [step for step in steps(job) if "actions/checkout@" in step]
            self.assertTrue(checkouts, name)
            for step in checkouts:
                keeps = "persist-credentials: false" not in step
                # Only the record job's checkout of the log keeps the token, to push shadow-log.
                self.assertEqual(keeps, name == "record" and "path: log" in step, f"{name}: {step}")
        self.assertEqual(self.body.count("contents: write"), 1)

    def test_installs_from_the_lock_and_runs_quiet(self):
        live = text(LIVE_WORKFLOW)
        for pin in ("astral-sh/setup-uv@v10.3.0", 'version: "0.13.1"', 'python-version: "3.11"'):
            self.assertIn(pin, live)
            self.assertEqual(self.body.count(pin), 4, pin)
        runs = [line.strip()[len("run: "):] for line in self.body.splitlines() if line.strip().startswith("run: ")]
        self.assertEqual(
            runs,
            [
                "uv sync --locked",
                "uv run python shadow.py cards --ledger forecasts/ledger.jsonl --log ../log/shadow --out ../handoff",
                "uv sync --locked",
                "uv run python shadow.py loop --plan ../handoff/plan.json --cards ../handoff/cards.bin --out ../out",
                "uv sync --locked",
                "bash code/scripts/shadow_log.sh open log",
                'uv run python shadow.py record --plan ../handoff/plan.json --out ../out --log ../log/shadow '
                '--loop-result "${{ needs.loop.result }}"',
                'bash code/scripts/shadow_log.sh push log "Shadow log, run ${{ github.run_id }}"',
                "uv sync --locked",
                "uv run python scripts/shadow_smoke.py --cards tests/fixtures/shadow/smoke_cards.json --out ../out "
                '--public-key "$GLASS_EARTH_SHADOW_SEAL_PUBLIC_KEY" --yes-spend-up-to 3.00',
            ],
        )
        self.assertNotIn("run: |", self.body)
        # shadow.py run on GitHub Actions is quiet from its first line: counts, ids, codes and money only.
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(shadow.run_log, "start_quiet") as quiet, \
                mock.patch.object(shadow.run_log, "show"):
            missing = str(Path(folder) / "missing.json")
            code = shadow.main(
                ["record", "--plan", missing, "--out", folder, "--log", folder, "--loop-result", "success"],
                {"GITHUB_ACTIONS": "true"},
            )
        self.assertEqual(code, 1)
        quiet.assert_called_once()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(shadow.run_log, "start_quiet") as quiet, \
                mock.patch.object(shadow.run_log, "show"):
            shadow.main(["record", "--plan", str(Path(folder) / "missing.json"), "--out", folder, "--log", folder,
                         "--loop-result", "success"], {})
        quiet.assert_not_called()
        # So is the smoke test; here it refuses at once, for want of its spend flag.
        smoke = smoke_module()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(smoke.run_log, "start_quiet") as quiet, \
                mock.patch.object(smoke.run_log, "show"):
            code = smoke.main(["--cards", str(Path(folder) / "missing.json"), "--out", folder, "--public-key", "x"],
                              {"GITHUB_ACTIONS": "true"})
        self.assertEqual(code, 2)
        quiet.assert_called_once()

    def test_uploads_are_encrypted_or_content_free(self):
        uploads = []
        for name, job in self.jobs.items():
            for step in steps(job):
                if "actions/upload-artifact@" in step:
                    uploads.append((name, field(step, "name"), field(step, "path"), field(step, "retention-days")))
        self.assertEqual(
            sorted(uploads),
            [
                ("cards", "Keep the encrypted cards", "handoff/cards.bin", "1"),
                ("cards", "Keep the plan", "handoff/plan.json", "1"),
                ("loop", "Keep the sealed results", "out/", "7"),
                ("smoke", "Keep the smoke results", "out/", "7"),
            ],
        )
        artifacts = re.findall(r"^\s+name: (shadow-[a-z]+)$", self.body, re.M)
        self.assertEqual(
            artifacts, ["shadow-plan", "shadow-cards", "shadow-plan", "shadow-cards", "shadow-out", "shadow-plan",
                        "shadow-out", "shadow-smoke"]
        )
        # The plan is ids, times, reason codes and money; the cards are encrypted
        # (tests/test_shadow_mode.py); out/ holds what the record gate checks.
        self.assertEqual(shadow.OUT_FILES, ("sealed.jsonl", "boxes.jsonl", "status.jsonl", "spend.jsonl", "alerts.jsonl"))
        self.assertEqual((shadow.PLAN_FILE, shadow.CARDS_FILE), ("plan.json", "cards.bin"))

    def test_pushes_only_to_shadow_log_without_force(self):
        script = text(LOG_SCRIPT)
        code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))
        self.assertEqual(re.findall(r'^branch="([^"]+)"$', code, re.M), ["shadow-log"])
        pushes = [line.strip() for line in code.splitlines() if "git push" in line]
        self.assertEqual(pushes, ['git push --quiet origin "HEAD:$branch"; then'])
        for banned in ("--force", "push -f", " -f ", "+HEAD", "--delete", "--mirror", "add -A", "add .", "reset --hard",
                       "main", "forecasts"):
            self.assertNotIn(banned, code, banned)
        self.assertIn("for attempt in 1 2 3; do", script)
        self.assertIn("git add --ignore-removal -- \"$path\"", script)
        self.assertIn("for path in .gitattributes shadow/*.jsonl; do", script)
        # The workflow pushes only through the script, from the record job.
        self.assertNotIn("git push", self.body)
        self.assertNotIn("shadow_log.sh", self.jobs["cards"] + self.jobs["loop"] + self.jobs["smoke"])
        self.assertEqual(self.jobs["record"].count("bash code/scripts/shadow_log.sh"), 2)
        push_step = [step for step in steps(self.jobs["record"]) if "shadow_log.sh push" in step][0]
        self.assertIn("if: always() && steps.open.outcome == 'success'", push_step)


@unittest.skipUnless(
    os.name == "posix" and shutil.which("git") and shutil.which("bash"),
    "runs git and bash on a POSIX system (Linux on GitHub); on Windows, bash may not be Git's",
)
class LogScript(unittest.TestCase):
    """scripts/shadow_log.sh against a local bare repository: no network, and no wait unless a push fails."""

    def git(self, *args, cwd=None):
        identity = ["-c", "user.name=SYNTHETIC", "-c", "user.email=synthetic@example.invalid"]
        return subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True,
                              timeout=60).stdout

    def script(self, *args):
        return subprocess.run(["bash", str(LOG_SCRIPT), *args], cwd=self.root, capture_output=True, text=True,
                              timeout=120)

    def test_open_makes_an_orphan_then_pushes_append_and_main_is_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            self.root = Path(folder)
            self.git("init", "--quiet", "--bare", "origin.git", cwd=self.root)
            self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=self.root / "origin.git")
            self.git("init", "--quiet", "seed", cwd=self.root)
            seed = self.root / "seed"
            (seed / "forecasts").mkdir()
            (seed / "forecasts" / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
            self.git("add", "forecasts/ledger.jsonl", cwd=seed)
            self.git("commit", "--quiet", "-m", "SYNTHETIC main", cwd=seed)
            self.git("push", "--quiet", str(self.root / "origin.git"), "HEAD:refs/heads/main", cwd=seed)
            main_before = self.git("rev-parse", "main", cwd=self.root / "origin.git")
            for run, clone in ((1, "first"), (2, "second")):
                self.git("clone", "--quiet", "origin.git", clone, cwd=self.root)
                opened = self.script("open", clone)
                self.assertEqual(opened.returncode, 0, opened.stderr)
                self.assertFalse((self.root / clone / "forecasts").exists())
                with open(self.root / clone / "shadow" / "status.jsonl", "a", encoding="utf-8", newline="\n") as f:
                    f.write(f'{{"run": {run}}}\n')
                pushed = self.script("push", clone, f"Shadow log: run {run}")
                self.assertEqual(pushed.returncode, 0, pushed.stderr)
            origin = self.root / "origin.git"
            self.assertEqual(self.git("show", "shadow-log:shadow/status.jsonl", cwd=origin), '{"run": 1}\n{"run": 2}\n')
            self.assertEqual(self.git("rev-parse", "main", cwd=origin), main_before)
            files = self.git("ls-tree", "-r", "--name-only", "shadow-log", cwd=origin).split()
            self.assertEqual(files, [".gitattributes", "shadow/status.jsonl"])
            # Off the branch, nothing is pushed.
            self.git("clone", "--quiet", "origin.git", "third", cwd=self.root)
            refused = self.script("push", "third", "SYNTHETIC")
            self.assertEqual(refused.returncode, 1)


if __name__ == "__main__":
    unittest.main()
