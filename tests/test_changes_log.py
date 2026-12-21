"""
The change log's build check (scripts/check_changes.py, L7), on the real
files and on copies changed in memory. Nothing is written; nothing reaches
the network.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_changes  # noqa: E402

MAIN = (ROOT / "main.py").read_text(encoding="utf-8")
ROUTING = (ROOT / "routing.py").read_text(encoding="utf-8")
NUMERIC = (ROOT / "numeric.py").read_text(encoding="utf-8")
CHANGES = (ROOT / "CHANGES.md").read_text(encoding="utf-8")
TODAY = check_changes.fingerprint(MAIN, ROUTING, NUMERIC)


def changed(text: str, old: str, new: str) -> str:
    """The text with old replaced once; the old text must be there."""
    assert text.count(old) >= 1, old
    return text.replace(old, new, 1)


class ChangeLogTests(unittest.TestCase):
    def test_the_log_has_a_dated_line_for_the_prompts_and_models_in_the_code(self):
        ok, message = check_changes.check(CHANGES, TODAY)
        self.assertTrue(ok, message)

    def test_a_changed_prompt_with_no_log_line_fails_and_a_dated_line_passes(self):
        main = changed(MAIN, "You are a professional forecaster.", "You are a careful professional forecaster.")
        new = check_changes.fingerprint(main, ROUTING, NUMERIC)
        self.assertNotEqual(new, TODAY)
        ok, message = check_changes.check(CHANGES, new)
        self.assertFalse(ok)
        self.assertIn(f"- YYYY-MM-DD (fingerprint {new}): what changed.", message)
        # A line without a date, or with a date that is not one, does not count.
        for line in (f"- (fingerprint {new}): careful.", f"- 2026-13-40 (fingerprint {new}): careful."):
            self.assertFalse(check_changes.check(f"{CHANGES}\n{line}\n", new)[0], line)
        ok, message = check_changes.check(f"{CHANGES}\n- 2026-12-09 (fingerprint {new}): careful.\n", new)
        self.assertTrue(ok, message)
        self.assertIn("dated 2026-12-09", message)

    def test_a_changed_research_prompt_prompt_helper_or_model_id_fails_too(self):
        cases = {
            "research prompt": (
                changed(MAIN, "You do not produce forecasts yourself.", "You never forecast."),
                ROUTING,
            ),
            "prompt helper": (
                changed(MAIN, "The outcome can not be higher than", "The outcome cannot exceed"),
                ROUTING,
            ),
            # A line that starts with # inside a prompt or comment text is text, not a comment.
            "a heading in the posted comment": (
                changed(MAIN, "            # RESEARCH\n", "            # RESEARCH NOTES\n"),
                ROUTING,
            ),
            # Review finding 19: the text and filters the prompts are built from.
            "the not-stated text": (changed(MAIN, 'NOT_STATED = "not stated"', 'NOT_STATED = "unknown"'), ROUTING),
            "the field helper": (
                changed(MAIN, "return text.strip() if isinstance(text, str)", "return text if isinstance(text, str)"),
                ROUTING,
            ),
            "the research filter": (changed(MAIN, 'kept.append(" ".join(left))', "kept.append(line)"), ROUTING),
            "the address it filters": (
                changed(MAIN, 're.compile(r"metaculus\\.com", re.IGNORECASE)', 're.compile(r"metaculus\\.com")'),
                ROUTING,
            ),
            "model id in main.py": (
                changed(MAIN, '"openrouter/openai/gpt-6-luna"', '"openrouter/openai/gpt-6.1-luna"'),
                ROUTING,
            ),
            "model id in routing.py": (
                MAIN,
                changed(ROUTING, '"openrouter/anthropic/claude-opus-5.5"', '"openrouter/anthropic/claude-opus-5.6"'),
            ),
        }
        for name, (main, routing) in cases.items():
            with self.subTest(name):
                self.assertNotEqual(check_changes.fingerprint(main, routing, NUMERIC), TODAY)
                self.assertFalse(check_changes.check(CHANGES, check_changes.fingerprint(main, routing, NUMERIC))[0])

    def test_comments_docstrings_line_endings_and_other_code_do_not_count(self):
        cases = {
            "a comment line in a prompt function": changed(
                MAIN, "        prompt = clean_indents(\n", "        # SYNTHETIC note.\n        prompt = clean_indents(\n"
            ),
            "a comment after code": changed(
                MAIN, "        prompt = clean_indents(\n", "        prompt = clean_indents(  # SYNTHETIC note.\n"
            ),
            "a docstring": changed(
                MAIN, "The research prompt: the question with its dates", "The research prompt: the question, its dates"
            ),
            "a constant outside the prompts": changed(MAIN, "FORECASTER_MAX_TOKENS = 10000", "FORECASTER_MAX_TOKENS = 10001"),
            "Windows line endings": MAIN.replace("\n", "\r\n"),
        }
        for name, main in cases.items():
            with self.subTest(name):
                self.assertNotEqual(main, MAIN)
                self.assertEqual(check_changes.fingerprint(main, ROUTING, NUMERIC), TODAY)

    def test_a_changed_numeric_prompt_helper_fails_too(self):
        """numeric.py's text in P2's prompt counts; the rest of numeric.py does not."""
        for old, new in (
            ('lines += [f"Percentile {p}: XX" for p in PERCENTILES]', 'lines += [f"Percentile {p}: YY" for p in PERCENTILES]'),
            ('f"There is a problem with your answer: {problem[1]}."', 'f"There is a problem: {problem[1]}."'),
            ("PERCENTILES = (1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99)", "PERCENTILES = (1, 5, 10, 20, 50, 80, 90, 95, 99)"),
            ("PLAIN_DIGITS = 12", "PLAIN_DIGITS = 15"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, NUMERIC)
                changed_numeric = NUMERIC.replace(old, new)
                new_print = check_changes.fingerprint(MAIN, ROUTING, changed_numeric)
                self.assertNotEqual(new_print, TODAY)
                self.assertFalse(check_changes.check(CHANGES, new_print)[0])
        # A change outside the prompt helpers, and a comment, leave it as it is.
        for old, new in (
            ("TAIL_FLOOR = 0.02", "TAIL_FLOOR = 0.03"),
            ("def plain_number(value: float) -> str:", "def plain_number(value: float) -> str:  # a comment"),
        ):
            with self.subTest(old=old):
                self.assertIn(old, NUMERIC)
                self.assertEqual(check_changes.fingerprint(MAIN, ROUTING, NUMERIC.replace(old, new)), TODAY)
        names = [name for name, _ in check_changes.prompt_functions(NUMERIC, check_changes.NUMERIC_PROMPT_HELPERS)]
        self.assertEqual(sorted(names), sorted(check_changes.NUMERIC_PROMPT_HELPERS))

    def test_the_prompt_functions_found_include_every_forecast_and_research_prompt(self):
        names = [name for name, _ in check_changes.prompt_functions(MAIN)]
        for name in (
            "_get_research_prompt",
            "_run_forecast_on_binary",
            "_run_forecast_on_multiple_choice",
            "_run_forecast_on_numeric",
            "_run_forecast_on_date",
            "_question_for_prompt",
            "_criteria_for_prompt",
            "_today_for_prompt",
            "_unit_for_prompt",
            *check_changes.PROMPT_HELPERS,
        ):
            self.assertIn(name, names)

    def test_the_dated_lines_keep_their_history_newest_first(self):
        """
        The dated lines as written, top to bottom: (date, fingerprint). A new line goes on top, so the lines
        below it stay as pinned here: none dropped, doubled or moved (P2's trial merge, survivors R10, R12, R15
        and R16 of 21 December 2026). The dates never rise from top to bottom. Two lines may share a date and a
        fingerprint when they say different things (parity's line of 21 December 2026, on Alex's answer 8 of
        that evening, beside P2's: parity changed no prompt and no model id), so a line doubled is one whose
        first line of text is there twice.
        """
        dated = []
        firsts = []
        for line in CHANGES.splitlines():
            match = check_changes.DATED_LINE.match(line.strip())
            if match:
                dated.append((match.group(1), match.group(2)))
                firsts.append(line.strip())
        history = [
            ("2026-12-21", "ddaf292c8c80"),
            ("2026-12-21", "ddaf292c8c80"),
            ("2026-12-20", "6440f385f8c7"),
            ("2026-12-11", "14a73f5c6e06"),
            ("2026-12-10", "14a73f5c6e06"),
            ("2026-12-08", "51353f0de46f"),
        ]
        self.assertGreaterEqual(len(dated), len(history), dated)
        self.assertEqual(dated[len(dated) - len(history):], history)
        self.assertEqual(len(set(firsts)), len(firsts), "a dated line is there twice")
        self.assertTrue(firsts[-len(history)].endswith("Parity with the public bot"), firsts)
        self.assertTrue(firsts[-len(history) + 1].endswith("P2 numeric and the multiple choice"), firsts)
        dates = [day for day, _ in dated]
        self.assertEqual(dates, sorted(dates, reverse=True), "the dated lines are newest first")

    def test_the_script_and_the_workflow_run_the_check(self):
        result = subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts" / "check_changes.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            result.stdout.strip(),
            f"Change log: the prompts and model ids (fingerprint {TODAY}) are in CHANGES.md, "
            f"dated {check_changes.logged(CHANGES)[TODAY]}.",
        )
        workflow = (ROOT / ".github" / "workflows" / "offline_tests.yaml").read_text(encoding="utf-8")
        self.assertIn("uv run --locked python scripts/check_changes.py", workflow)


if __name__ == "__main__":
    unittest.main()
