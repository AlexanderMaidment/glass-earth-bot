"""
The change log's build check (L7).

CHANGES.md is the bot's dated log of significant updates: the tournament
rules ask that a bot's description include any significant updates. This
check fails when the bot's prompts or model ids change and no dated line in
CHANGES.md carries their new fingerprint. The offline tests workflow runs it
after the tests, and tests/test_changes_log.py runs it in the suite.

The fingerprint covers:
- every model id in main.py and routing.py: a quoted string that starts
  with openrouter/;
- the code of every function in main.py that builds a prompt: one whose
  name holds "prompt", one that calls clean_indents, and the helpers named
  in PROMPT_HELPERS. Comments, docstrings and blank lines are left out;
- the code of the numeric.py functions that write into P2's prompt
  (NUMERIC_PROMPT_HELPERS) and the constants they use
  (NUMERIC_PROMPT_CONSTANTS), the same way.
A model chosen by a repository variable (for example the fallback
forecaster) is a setting, not code, so this check cannot see it: log such a
change by hand.

To record a change, run python scripts/check_changes.py: it prints the
fingerprint. Then add a line to CHANGES.md, newest first:
    - YYYY-MM-DD (fingerprint 0123456789ab): what changed and why.
The check reads files only: no network, no keys, no cost.
"""

from __future__ import annotations

import ast
import hashlib
import io
import re
import sys
import tokenize
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGES_PATH = ROOT / "CHANGES.md"
# Helpers whose text goes into a prompt but whose name does not say so.
PROMPT_HELPERS = (
    "_bound_messages",
    "_create_upper_and_lower_bound_messages",
    "_get_conditional_disclaimer_if_necessary",
    "_stated",
    "_without_metaculus_lines",
)
# Module-level names whose values go into a prompt or decide what reaches one.
PROMPT_CONSTANTS = ("NOT_STATED", "_METACULUS_ADDRESS", "_SENTENCE_END")
# numeric.py's functions and constants that write into P2's prompt (p2_numeric.py).
NUMERIC_PROMPT_HELPERS = ("answer_format", "discrete_answer_format", "reask_text", "plain_number", "_named_ends")
NUMERIC_PROMPT_CONSTANTS = ("PERCENTILES", "PLAIN_DIGITS")
MODEL_ID = re.compile(r"""["'](openrouter/[^"'\s]+)["']""")
FINGERPRINT_CHARS = 12
DATED_LINE = re.compile(r"^- (\d{4}-\d{2}-\d{2}) \(fingerprint ([0-9a-f]{%d})\):" % FINGERPRINT_CHARS)


def _lines(source: str) -> str:
    """The source with one kind of line ending, so a Windows checkout gives the same fingerprint."""
    return source.replace("\r\n", "\n").replace("\r", "\n")


def model_ids(*sources: str) -> list[str]:
    """The model ids the sources name, sorted, each once."""
    return sorted({found for source in sources for found in MODEL_ID.findall(_lines(source))})


def _builds_a_prompt(node: ast.FunctionDef | ast.AsyncFunctionDef, names: tuple[str, ...] | None = None) -> bool:
    if names is not None:
        return node.name in names
    if "prompt" in node.name or node.name in PROMPT_HELPERS:
        return True
    return any(
        isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "clean_indents"
        for inner in ast.walk(node)
    )


def _comment_columns(source: str) -> dict[int, int]:
    """Line number to the column where a comment starts on that line."""
    found: dict[int, int] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            found[token.start[0]] = token.start[1]
    return found


def prompt_functions(source: str, names: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    """
    (name, code) of each function in the source that builds a prompt, in the
    order they appear; with names, of each function by one of those names.
    """
    source = _lines(source)
    lines = source.split("\n")
    comments = _comment_columns(source)
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not _builds_a_prompt(node, names):
            continue
        left_out: set[int] = set()
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            left_out.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
        kept = []
        for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
            if number in left_out:
                continue
            text = lines[number - 1]
            if number in comments:
                text = text[: comments[number]]
            text = text.rstrip()
            if text.strip():
                kept.append(text)
        found.append((node.lineno, node.name, "\n".join(kept)))
    return [(name, code) for _, name, code in sorted(found)]


def prompt_constants(source: str, wanted: tuple[str, ...] = PROMPT_CONSTANTS) -> list[tuple[str, str]]:
    """(name, code) of each module-level assignment to a name in wanted (PROMPT_CONSTANTS), comments left out."""
    source = _lines(source)
    lines = source.split("\n")
    comments = _comment_columns(source)
    found: list[tuple[str, str]] = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign):
            continue
        names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        if not any(name in wanted for name in names):
            continue
        kept = []
        for number in range(node.lineno, (node.end_lineno or node.lineno) + 1):
            text = lines[number - 1]
            if number in comments:
                text = text[: comments[number]]
            if text.strip():
                kept.append(text.rstrip())
        found.append((names[0], "\n".join(kept)))
    return found


def fingerprint(main_source: str, routing_source: str, numeric_source: str = "") -> str:
    """
    The prompts' and model ids' fingerprint: the first characters of a SHA-256.
    With numeric_source, numeric.py's prompt helpers count too.
    """
    parts = ["models", *model_ids(main_source, routing_source), "prompts"]
    for name, code in prompt_functions(main_source):
        parts += [f"def {name}", code]
    parts.append("constants")
    for name, code in prompt_constants(main_source):
        parts += [name, code]
    if numeric_source:
        parts.append("numeric")
        for name, code in prompt_functions(numeric_source, NUMERIC_PROMPT_HELPERS):
            parts += [f"def {name}", code]
        for name, code in prompt_constants(numeric_source, NUMERIC_PROMPT_CONSTANTS):
            parts += [name, code]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:FINGERPRINT_CHARS]


def logged(changes_text: str) -> dict[str, str]:
    """Each fingerprint that a dated line of the change log carries, with its date."""
    found: dict[str, str] = {}
    for line in _lines(changes_text).split("\n"):
        match = DATED_LINE.match(line.strip())
        if not match:
            continue
        try:
            date.fromisoformat(match.group(1))
        except ValueError:
            continue
        found.setdefault(match.group(2), match.group(1))
    return found


def check(changes_text: str, current: str) -> tuple[bool, str]:
    """Whether the change log has a dated line for the current fingerprint, and what to say."""
    day = logged(changes_text).get(current)
    if day is not None:
        return True, f"Change log: the prompts and model ids (fingerprint {current}) are in CHANGES.md, dated {day}."
    return False, (
        f"Change log: the prompts or model ids changed (fingerprint {current}) and CHANGES.md has no "
        f"dated line for them. Add one, newest first: - YYYY-MM-DD (fingerprint {current}): what changed."
    )


def main() -> int:
    current = fingerprint(
        (ROOT / "main.py").read_text(encoding="utf-8"),
        (ROOT / "routing.py").read_text(encoding="utf-8"),
        (ROOT / "numeric.py").read_text(encoding="utf-8"),
    )
    text = CHANGES_PATH.read_text(encoding="utf-8") if CHANGES_PATH.exists() else ""
    ok, message = check(text, current)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
