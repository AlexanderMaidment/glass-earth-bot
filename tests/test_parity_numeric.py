"""
Parity for numeric and discrete questions (parity.py, GLASS_EARTH_PARITY_NUMERIC, off by default): five draws on
P2's path (p2_numeric.ask_member), pooled with P2's floors, with today's six-percentile forecast made unposted for
the pair. Fakes and a virtual clock only: no model, no network, no real waiting.

NumericOffTests holds the switch off: with parity on and this switch unset, a run over every question type does what
the bot did at 4ee3299, before any of this was built. tests/fixtures/parity_numeric_off_golden.json was recorded by
this file from that commit's code (the commit that adds the golden changes no source). To record again, on purpose
only: set PARITY_GOLDEN=record and run this class.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from typing import Any
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import run_log
import test_parity_off as off
from spend import current_question
from support import FAKE_LEDGER_KEY_TEXT, FIXTURES, SyntheticModels

NUMERIC_ENV = "GLASS_EARTH_PARITY_NUMERIC"
OFF_GOLDEN = FIXTURES / "parity_numeric_off_golden.json"


# ------------------------------------------------------------ the switch off


def _without_seconds(value: Any) -> Any:
    """A captured run without the seconds the real clock gives in parity's sealed note."""
    if isinstance(value, dict):
        return {
            key: "<volatile>" if key in ("seconds", "started_s") else _without_seconds(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_without_seconds(item) for item in value]
    return value


class _Console:
    """A live run's console (run_log._console) that writes where the capture reads, so the per-question lines count."""

    def write(self, text: str) -> int:
        return sys.stdout.write(text)

    def flush(self) -> None:
        sys.stdout.flush()


class NumericOffTests(off.ParityOffTests):
    """Parity on and this switch off, over numeric and discrete questions among the others: byte for byte 4ee3299."""

    def setUp(self):
        super().setUp()
        for patched in (mock.patch.object(off, "GOLDEN", OFF_GOLDEN), mock.patch.object(run_log, "_console", _Console())):
            patched.start()
            self.addCleanup(patched.stop)
        # Each forecast's answer by its place among its own question's forecasts, whatever runs beside it.
        self.asked: Counter = Counter()

        def answer(model: str, prompt: str, n: int) -> str:
            tag = current_question.get()
            self.asked[tag.question_id] += 1
            return SyntheticModels.default_forecast_answer(model, prompt, self.asked[tag.question_id])

        self.models.forecast_answer = answer

    def run_with_parity(self, slug: str, args: list[str], **settings: str) -> dict[str, Any]:
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-batch-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_PARITY="true",
            GLASS_EARTH_SIDE_ALLOWANCE_USD="off",
            **settings,
        )
        self.metaculus.posts_page = off.every_type_page(slug)
        cap = ["--daily-cap-usd", "40.00", "--high-value-reserve-usd", "0"]
        return _without_seconds(self.capture(lambda: self.main.run([*args, *cap])))

    def live(self, **settings: str) -> dict[str, Any]:
        return self.run_with_parity("fall-futureeval-2026", [], **settings)

    def test_unset_a_live_run_is_byte_for_byte_as_before(self):
        self.check("live_run", self.live())

    def test_unset_a_dry_run_is_byte_for_byte_as_before(self):
        self.check("dry_run", self.run_with_parity("bot-testing-area", ["--mode", "test_questions", "--dry-run"]))

    def test_unset_eight_at_once_is_byte_for_byte_as_before(self):
        found = self.by_question(self.live(GLASS_EARTH_PARALLEL_QUESTIONS="8"))
        # The parsing calls of draws side by side end in no fixed order.
        for calls in found["model_calls"].values():
            calls.sort(key=lambda call: json.dumps(call, sort_keys=True))
        self.check("live_run_eight_at_once", found)

    def test_unset_beside_p2_on_is_byte_for_byte_as_before(self):
        self.check("live_run_p2_on", self.live(GLASS_EARTH_P2_NUMERIC="true"))

    def test_false_or_blank_is_off(self):
        if off.RECORD:
            self.skipTest("recording")
        for value in ("false", " ", "FALSE"):
            with self.subTest(value=value):
                self.recorder.calls.clear()
                self.metaculus.gets.clear()
                self.metaculus.posts.clear()
                self.asked.clear()
                shutil.rmtree("forecasts", ignore_errors=True)
                self.check("live_run", self.live(**{NUMERIC_ENV: value}))


# The parent's own scenarios run in tests/test_parity_off.py, not again here.
for _name in [name for name in dir(off.ParityOffTests) if name.startswith("test_")]:
    setattr(NumericOffTests, _name, None)
