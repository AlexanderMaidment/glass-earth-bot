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

import asyncio
import json
import shutil
import sys
from collections import Counter
from datetime import timedelta
from decimal import Decimal
from typing import Any
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

from forecasting_tools import DateQuestion

import numeric
import p2_numeric
import parity
import run_log
import test_parity_off as off
from p2_mix import site_problems
from run_budget import RunBudget
from parity_fakes import (
    FAR, NOW, UNREADABLE, ParityTestCase, binary, discrete_q, is_p2_prompt, numeric_q, yes,
)
from spend import current_question
from support import FAKE_LEDGER_KEY_TEXT, FIXTURES, SyntheticModels
from virtual_time import VirtualTimeLoop, run_virtual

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


# ------------------------------------------------------------ the switch on

D = Decimal
# What each kind of call costs, near today's: SYNTHETIC amounts.
COSTS = {"research": "0.065", "summary": "0.0004", "forecast": "0.04", "parser": "0.0003", "draw": "0.0228"}
SINGLE = "Reference class and base rate: SYNTHETIC.\n" + "\n".join(
    f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (11.25, 23.5, 41.75, 52.5, 66.25, 81.5))
)
CUT = {"finish_reason": "length", "output_tokens": 16000}
AGAIN = "There is a problem with your answer:"


def line_up(values: list[float], below: str | None = "0.5%", above: str | None = "0.5%") -> str:
    """A percentile answer P2 reads, for 0 to 100 points."""
    lines = ["SYNTHETIC reasoning.", "Unit: points"]
    lines += [f"Percentile {p}: {v}" for p, v in zip(numeric.PERCENTILES, values, strict=True)]
    lines += [f"Probability below 0: {below}"] if below else []
    lines += [f"Probability above 100: {above}"] if above else []
    return "\n".join(lines)


GOOD = [line_up([12 + 5 * i + shift for i in range(11)]) for shift in (0, 2, 4, 6, 8)]
MOSTLY_ABOVE = line_up([60, 70, 80, 90, 98, 104, 110, 115, 120, 125, 130], above="60%")
NONE_READ = {n: UNREADABLE for n in range(1, 60)}


def cdf_of(answer: str, question: Any) -> list[float]:
    """An answer's CDF before the floors, from P2's own reading of it."""
    grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
    _, points, _ = p2_numeric.read_answer(answer, grid, percent=False, unit=question.unit_of_measure)
    return numeric.cdf_from_percentiles(points, grid)


class NumericCase(ParityTestCase):
    def setUp(self):
        super().setUp()
        self.fakes.costs = dict(COSTS)
        self.fakes.draw_answers = dict(enumerate(GOOD, start=1))
        self.fakes.single_answer = SINGLE

    def bot(self, *, numeric_on: str = "true", p2: str = "", **kwargs: Any):
        self.set_env(**{NUMERIC_ENV: numeric_on}, GLASS_EARTH_P2_NUMERIC=p2)
        kwargs.setdefault("publish", True)
        return self.parity_bot(**kwargs)

    def one(self, question: Any = None, **kwargs: Any):
        """One question through the whole path: its bot, its posted CDF, its comment and its sealed record."""
        bot = self.bot(**kwargs)
        [report] = self.forecast(bot, [question or numeric_q(1)])
        self.assertNotIsInstance(report, BaseException, repr(report))
        [payload] = self.metaculus.forecasts()
        [comment] = self.metaculus.comments()
        [record] = self.sealed_records()
        return bot, payload["continuous_cdf"], comment["text"], record

    def rule_line(self, text: str) -> str:
        return next(line for line in text.splitlines() if line.startswith("*How the final prediction was made*"))

    def assert_site_takes(self, cdf: list[float], question: Any) -> None:
        self.assertEqual(
            site_problems(
                cdf, open_lower=question.open_lower_bound, open_upper=question.open_upper_bound,
                outcomes=question.cdf_size - 1,
            ),
            [],
        )

    def todays_cdf(self) -> list[float]:
        """What today's bot, with parity off, posts for the same question and the same answer."""
        case = _Today("runTest")
        case.setUp()
        try:
            return case.one(on=False, numeric_on="")[1]
        finally:
            case.tearDown()
            case.doCleanups()


class _Today(NumericCase):
    def runTest(self) -> None:  # unittest needs a method to name
        self.assertEqual(self.one(on=False, numeric_on="")[0].parity.on, False)


class SettingTests(NumericCase):
    def test_true_or_false_like_the_parity_switch_and_anything_else_stops_the_run(self):
        for raw, wanted in ((None, False), ("", False), (" ", False), ("false", False), ("True ", True)):
            env = {parity.PARITY_ENV: "true"} | ({} if raw is None else {NUMERIC_ENV: raw})
            self.assertEqual(parity.settings_from_env(env).takes_numeric, wanted, raw)
        for on in ("true", "false", ""):
            with self.assertRaisesRegex(parity.ParitySettingError, NUMERIC_ENV):
                parity.settings_from_env({parity.PARITY_ENV: on, NUMERIC_ENV: "yes"})

    def test_a_bad_value_stops_the_run_before_anything_is_fetched(self):
        import main

        self.set_env(**{NUMERIC_ENV: "on"})
        with self.assertRaisesRegex(SystemExit, NUMERIC_ENV):
            main.run(["--mode", "test_questions", "--dry-run"])
        self.assertEqual((self.metaculus.gets, self.fakes.requests), ([], []))

    def test_the_line_of_a_run_says_on_or_that_it_does_nothing_and_is_not_there_when_off(self):
        self.assertIsNone(parity.settings_from_env({parity.PARITY_ENV: "true"}).describe_numeric())
        self.assertIsNone(parity.settings_from_env({NUMERIC_ENV: "false"}).describe_numeric())
        both = parity.settings_from_env({parity.PARITY_ENV: "true", NUMERIC_ENV: "true"})
        self.assertIn("Parity numeric: on", both.describe_numeric())
        alone = parity.settings_from_env({NUMERIC_ENV: "true"})
        self.assertFalse(alone.takes_numeric)
        self.assertIn("so it does nothing", alone.describe_numeric())
        # An ensemble above one turns parity off for the run (ruling 17), and this with it.
        fitted, _ = parity.fit_to_ensemble(both, 3, "GLASS_EARTH_ENSEMBLE_SIZE")
        self.assertFalse(fitted.takes_numeric)
        self.assertIn("so it does nothing", fitted.describe_numeric())

    def test_a_run_shows_the_line_only_when_the_switch_is_on(self):
        import contextlib
        import io

        import main

        self.set_env(OPENROUTER_API_KEY="sk-or-synthetic-key")
        for parity_on, raw, wanted in (("true", "true", "Parity numeric: on"), ("false", "true", "does nothing"),
                                       ("true", "false", None), ("true", "", None)):
            with self.subTest(parity_on=parity_on, raw=raw):
                self.set_env(**{NUMERIC_ENV: raw}, GLASS_EARTH_PARITY=parity_on)
                shown = io.StringIO()
                with contextlib.redirect_stdout(shown):
                    main.run(["--mode", "test_questions", "--dry-run"])
                found = [line for line in shown.getvalue().splitlines() if line.startswith("Parity numeric:")]
                self.assertEqual(len(found), 0 if wanted is None else 1)
                if wanted is not None:
                    self.assertIn(wanted, found[0])

    def test_the_workflow_passes_the_repository_variable(self):
        text = (support.REPO / ".github" / "workflows" / "run_bot_on_tournament.yaml").read_text(encoding="utf-8")
        self.assertIn(f"{NUMERIC_ENV}: ${{{{ vars.{NUMERIC_ENV} }}}}", text)

    def test_the_change_log_has_a_dated_line_for_it(self):
        text = (support.REPO / "CHANGES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        line = next(e for e in (" ".join(entry.split()) for entry in text.split("\n- ")) if f"({NUMERIC_ENV}, " in e)
        self.assertIn(f"Parity for numeric and discrete questions ({NUMERIC_ENV}, off by default", line)
        self.assertIn(f"At least {parity.MIN_DRAWS} of the {parity.DRAWS} must be read", line)

    def test_with_parity_off_the_switch_changes_no_forecast(self):
        _, cdf, _, record = self.one(on=False)
        self.assertEqual(cdf, self.todays_cdf())
        self.assertNotIn("parity", record)
        self.assertEqual(self.fakes.counts["draw"], 0)


class FiveDrawsTests(NumericCase):
    def test_five_read_their_mean_is_posted_with_p2s_floors_once(self):
        question = numeric_q(1)
        _, cdf, comment, record = self.one(question)
        heights = [cdf_of(answer, question) for answer in GOOD]
        mean = [sum(column) / 5 for column in zip(*heights)]
        grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
        wanted = numeric.to_submission_p2(mean, grid, even_floor=numeric.EVEN_FLOOR_DEFAULT)
        for got, want in zip(cdf, wanted, strict=True):
            self.assertAlmostEqual(got, want, places=12)
        self.assert_site_takes(cdf, question)
        self.assertNotEqual(cdf, self.todays_cdf())
        rule = self.rule_line(comment)
        self.assertIn("the mean of 5 of 5 forecasts from anthropic/claude-opus-5.5 at reasoning effort high", rule)
        self.assertIn("each giving eleven percentiles and its chance beyond each open bound", rule)
        self.assertIn(
            "5% of the probability spread evenly over the range and at least 2% below it and 2% above it", rule
        )
        self.assertEqual(record["forecaster_model"], "anthropic/claude-opus-5.5")
        self.assertEqual(
            [m["model"] for m in record["model_forecasts"]],
            [f"anthropic/claude-opus-5.5 (parity draw {n})" for n in range(1, 6)],
        )

    def test_the_draws_ask_p2s_prompt_at_the_draws_settings_and_nothing_parses_them(self):
        self.one()
        draws = self.fakes.of("draw")
        self.assertEqual(len(draws), 5)
        for draw in draws:
            self.assertTrue(is_p2_prompt(draw["prompt"]))
            self.assertEqual(draw["model"], "openrouter/anthropic/claude-opus-5.5")
            self.assertEqual(draw["kwargs"]["max_tokens"], 16000)
            self.assertEqual(draw["kwargs"]["extra_body"], {"reasoning": {"effort": "high"}})
        [single] = self.fakes.of("forecast")
        self.assertFalse(is_p2_prompt(single["prompt"]))
        # The parsing is the unposted single forecast's: the draws read their own answers.
        parsed = len(self.fakes.of("parser"))
        self.assertEqual(
            self.calls_by_purpose(),
            {"researcher": 1, "summarizer": 1, "parity_forecaster": 5, "parity_old_shadow": 1 + parsed},
        )

    def test_the_sealed_note_holds_the_draws_numbers_and_the_pair(self):
        question = numeric_q(1)
        _, cdf, _, record = self.one(question)
        made = record["parity"]
        self.assertEqual((made["level"], made["draws_read"], made["posted"]["source"]), (parity.LEVEL_FULL, 5, "draws"))
        self.assertEqual(made["posted"]["forecast"], {"cdf": cdf})
        for n, draw in enumerate(made["draws"], start=1):
            self.assertEqual(draw["forecast"], {"heights": cdf_of(GOOD[n - 1], question)})
            self.assertEqual(draw["answer"]["stated"][0], [1, 12.0 + 2 * (n - 1)])
            self.assertEqual((draw["answer"]["result"], draw["answer"]["asked_again"]), ("used", False))
        self.assertTrue(made["old"]["made"])
        self.assertEqual(made["old"]["forecast"], {"cdf": self.todays_cdf()})
        self.assertEqual(D(made["cost_usd"]["parity_forecaster"]), 5 * D("0.0228"))
        self.assertNotIn("p2", record)

    def test_a_dry_run_makes_the_same_and_posts_nothing(self):
        self.fakes.draw_answers = {}
        bot = self.bot(publish=False)
        self.forecast(bot, [numeric_q(1), discrete_q(1)])
        self.assertEqual(self.metaculus.posts, [])
        self.assertEqual({q: n["draws_read"] for q, n in self.notes().items()}, {97001: 5, 98001: 5})

    def test_the_kinds_of_question(self):
        """Closed and open bounds, a log scale, discrete of 40 outcomes (one probability each) and over 40."""
        kinds = {
            "closed": (numeric_q(1, open_lower_bound=False, open_upper_bound=False), "percentiles"),
            "open above": (numeric_q(2, open_lower_bound=False), "percentiles"),
            "open below": (numeric_q(3, open_upper_bound=False), "percentiles"),
            "log": (numeric_q(4, lower_bound=1.0, upper_bound=1000.0, zero_point=0.0), "percentiles"),
            "discrete": (discrete_q(5), "pmf"),
            "discrete, open above": (discrete_q(6, open_upper_bound=True), "pmf"),
            "discrete of 40": (discrete_q(7, outcomes=40), "pmf"),
            "discrete of 41": (discrete_q(8, outcomes=41), "percentiles"),
            "discrete of 90, open": (discrete_q(9, outcomes=90, open_upper_bound=True), "percentiles"),
        }
        self.fakes.draw_answers = {}
        self.fakes.single_answer = None
        bot = self.bot(at_once=3)
        reports = self.forecast(bot, [question for question, _ in kinds.values()])
        self.assertEqual([r for r in reports if isinstance(r, BaseException)], [])
        self.assertEqual(len(self.metaculus.forecasts()), len(kinds))
        posted = {f["question"]: f["continuous_cdf"] for f in self.metaculus.forecasts()}
        notes = self.notes(publish=True)
        for name, (question, answer) in kinds.items():
            with self.subTest(name):
                made = notes[question.id_of_question]
                self.assertEqual((made["draws_read"], made["posted"]["source"], made["old"]["made"]), (5, "draws", True))
                self.assert_site_takes(posted[question.id_of_question], question)
                self.assertEqual(made["draws"][0]["answer"]["pmf"] is not None, answer == "pmf")
                heights = [draw["forecast"]["heights"] for draw in made["draws"]]
                grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
                wanted = numeric.to_submission_p2(
                    numeric.mixture(heights), grid, even_floor=numeric.EVEN_FLOOR_DEFAULT
                )
                self.assertEqual(posted[question.id_of_question], wanted)

    def test_a_groups_questions_each_get_their_own_draws(self):
        self.fakes.draw_answers = {}
        both = [
            numeric_q(
                n, id_of_post=9750, page_url="https://www.metaculus.com/questions/9750/",
                group_question_option=f"SYNTHETIC {n}", question_ids_of_group=[97001, 97002],
            )
            for n in (1, 2)
        ]
        self.forecast(self.bot(at_once=8), both)
        self.assertEqual(sorted(f["question"] for f in self.metaculus.forecasts()), [97001, 97002])
        self.assertEqual({q: n["draws_read"] for q, n in self.notes(publish=True).items()}, {97001: 5, 97002: 5})

    def test_yes_no_questions_are_as_they_were_beside_the_switch(self):
        self.fakes.draw_answers = {n: yes(10 * n) for n in range(1, 6)}
        self.fakes.single_answer = yes(64)
        self.forecast(self.bot(), [binary(1)])
        self.assertEqual(self.metaculus.forecasts()[0]["probability_yes"], 0.3)
        self.assertNotIn("reask_worst_case_usd", self.notes(publish=True)[90001]["plan"])


class KeepsTodaysPathTests(NumericCase):
    def lines(self, questions: list[Any]) -> list[str]:
        import main

        lines: list[str] = []
        bot = self.bot()
        with mock.patch.object(main, "note", lines.append):
            self.forecast(bot, questions)
        return [line for line in lines if line.startswith("Parity:")]

    def test_dates_conditionals_and_a_range_p2_has_no_bounds_for(self):
        when = DateQuestion(
            question_text="SYNTHETIC: When will the made-up event happen?", id_of_post=9900, id_of_question=99000,
            page_url="https://www.metaculus.com/questions/9900/", close_time=FAR, lower_bound=NOW,
            upper_bound=NOW + timedelta(days=300), open_lower_bound=False, open_upper_bound=True,
        )
        self.assertFalse(parity.takes_parity(when, numeric=True))
        part = numeric_q(1)
        self.assertTrue(parity.takes_parity(part, numeric=True))
        self.assertFalse(parity.takes_parity(part))
        part.conditional_type = "yes"
        self.assertFalse(parity.takes_parity(part, numeric=True))
        self.assertEqual(p2_numeric.bounds_for(numeric_q(2, cdf_size=101))[1], "grid")
        self.assertFalse(parity.takes_parity(numeric_q(2, cdf_size=101), numeric=True))

    def test_the_run_says_so_by_ids(self):
        [line] = self.lines([numeric_q(2, cdf_size=101)])
        self.assertEqual(
            line,
            "Parity: question 97002 (post 9702): 0 of 5 draws read: P2 has no bounds for its range; "
            "posted: today's path",
        )
        self.assertEqual(self.fakes.counts["draw"], 0)
        self.assertEqual(len(self.metaculus.forecasts()), 1)

    def test_the_run_says_so_for_a_part_of_a_conditional_question(self):
        part = numeric_q(1)
        part.conditional_type = "yes"
        [line] = self.lines([part])
        self.assertIn("0 of 5 draws read: its type keeps today's path; posted: today's path", line)


class ThreeOfFiveTests(NumericCase):
    def test_three_of_five_read_are_enough(self):
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in (2, 4)} | {
            1: GOOD[0], 3: GOOD[2], 5: GOOD[4]
        }
        _, cdf, comment, record = self.one(max_usd="9")
        made = record["parity"]
        self.assertEqual((made["draws_read"], made["retried"], made["posted"]["source"]), (3, False, "draws"))
        self.assertEqual([d.get("error") for d in made["draws"]], [None, "RuntimeError", None, "RuntimeError", None])
        self.assertIn("the mean of 3 of 5 forecasts", self.rule_line(comment))
        self.assert_site_takes(cdf, numeric_q(1))

    def test_two_of_five_after_the_retry_round_post_todays_path_once(self):
        self.fakes.draw_answers = NONE_READ | {1: GOOD[0], 2: GOOD[1]}
        _, cdf, comment, record = self.one(max_usd="9")
        made = record["parity"]
        self.assertEqual((made["draws_read"], made["retried"], made["stopped_by"]), (2, True, None))
        self.assertEqual(made["posted"], {"source": "single call", "forecast": {"cdf": cdf}})
        self.assertFalse(made["old"]["made"])
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual((len(self.fakes.of("forecast")), len(self.metaculus.forecasts())), (1, 1))
        self.assertIn("1 forecast from anthropic/claude-opus-5.5, submitted as", self.rule_line(comment))
        self.assertNotIn("parity_old_shadow", self.calls_by_purpose())

    def test_a_money_stop_with_two_read_posts_todays_path(self):
        # After two draws of 0.20 the question's cap has no room for a third.
        self.fakes.costs["draw"] = "0.20"
        _, cdf, _, record = self.one()
        made = record["parity"]
        self.assertEqual((made["draws_read"], made["stopped_by"], made["retried"]), (2, "question cap", False))
        self.assertEqual(made["posted"]["source"], "single call")
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual(len(self.fakes.of("forecast")), 1)

    def test_a_yes_no_question_still_posts_the_two_read_at_a_money_stop(self):
        self.fakes.costs["draw"] = "0.20"
        self.fakes.draw_answers = {n: yes(10 * n) for n in range(1, 6)}
        self.fakes.single_answer = yes(64)
        self.forecast(self.bot(), [binary(1)])
        made = self.notes(publish=True)[90001]
        self.assertEqual((made["draws_read"], made["posted"]["source"]), (2, "draws"))

    def test_a_cut_off_draw_is_dropped_whatever_it_wrote(self):
        self.fakes.draw_endings = {1: CUT, 3: CUT}
        _, _, _, record = self.one(max_usd="9")
        made = record["parity"]
        self.assertEqual(made["draws_read"], 3)
        cut = [draw for draw in made["draws"] if draw["outcome"] == "failed"]
        self.assertEqual([draw["error"] for draw in cut], ["CutOffAtLimit"] * 2)
        self.assertTrue(all("answer" not in draw and "forecast" not in draw for draw in cut))

    def test_a_cut_off_unposted_single_forecast_leaves_no_pair(self):
        self.fakes.single_ending = {"finish_reason": "length", "output_tokens": 10000}
        _, _, _, record = self.one()
        made = record["parity"]
        self.assertEqual((made["draws_read"], made["posted"]["source"]), (5, "draws"))
        self.assertEqual((made["old"]["made"], made["old"]["why"]), (False, "CutOffAtLimit"))
        self.assertNotIn("forecast", made["old"])


class ReaskTests(NumericCase):
    # Under this cap the draws run one at a time (two of them at their worst case pass it), so a re-ask has room.
    ONE_AT_A_TIME = {"max_usd": "0.78"}

    def asked_again(self) -> list[dict[str, Any]]:
        return [request for request in self.fakes.of("draw") if AGAIN in request["prompt"]]

    def one_bad_first(self, second: Any) -> None:
        """Draw 1's first answer cannot be read (request 1), and `second` answers its re-ask (request 2)."""
        self.fakes.draw_answers = {1: UNREADABLE, 2: second} | {n + 2: GOOD[n] for n in range(1, 5)}

    def test_a_draw_with_a_problem_is_asked_again_once_and_its_second_answer_is_used(self):
        self.one_bad_first(GOOD[0])
        _, _, _, record = self.one(**self.ONE_AT_A_TIME)
        first = record["parity"]["draws"][0]
        self.assertEqual(
            (first["outcome"], first["answer"]["asked_again"], first["answer"]["first_problem"]), ("ok", True, "invalid")
        )
        self.assertEqual((record["parity"]["draws_read"], record["parity"]["old"]["made"]), (5, True))
        [again] = self.asked_again()
        # Booked as the draw's own, at the draws' settings.
        self.assertEqual(self.calls_by_purpose()["parity_forecaster"], 6)
        self.assertEqual((again["kwargs"]["max_tokens"], "extra_body" in again["kwargs"]), (16000, True))

    def test_invalid_twice_is_a_failed_draw_counted_in_the_quarter_with_both_calls(self):
        self.one_bad_first(UNREADABLE)
        bot, _, _, record = self.one(**self.ONE_AT_A_TIME)
        first = record["parity"]["draws"][0]
        self.assertEqual((first["error"], first["answer"]["reason"]), ("DrawNotUsed", "invalid"))
        self.assertEqual(record["parity"]["draws_read"], 4)
        self.assertEqual(bot.meter.failed_draws_today, 2 * D("0.0228"))
        self.assertEqual(bot.meter.draws_running, D(0))

    def test_the_room_kept_for_the_single_forecast_can_stop_the_draws_at_two_read(self):
        # As for a yes/no question, draw 4 starts only with room for the pair's other half (ruling 6). Under this cap it
        # has none after a draw read nothing in two calls, so two are read: too few here, and today's path is posted.
        self.one_bad_first(UNREADABLE)
        _, cdf, _, record = self.one(max_usd="0.70")
        made = record["parity"]
        self.assertEqual((made["draws_read"], made["stopped_by"], made["posted"]["source"]),
                         (2, "question cap", "single call"))
        self.assertIsNotNone(made["kept_for_old_usd"])
        self.assertEqual(cdf, self.todays_cdf())

    def test_a_reask_whose_call_fails_or_is_cut_off_names_that_error(self):
        self.one_bad_first(RuntimeError("SYNTHETIC outage"))
        _, _, _, record = self.one(**self.ONE_AT_A_TIME)
        self.assertEqual(record["parity"]["draws"][0]["error"], "RuntimeError")

    def test_a_cut_off_reask_drops_an_invalid_draw(self):
        self.one_bad_first(GOOD[0])
        self.fakes.draw_endings = {2: CUT}
        _, _, _, record = self.one(**self.ONE_AT_A_TIME)
        self.assertEqual(record["parity"]["draws"][0]["error"], "CutOffAtLimit")
        self.assertEqual(record["parity"]["draws_read"], 4)

    def test_a_reask_is_not_made_while_another_draws_worst_case_is_in_the_way(self):
        # The 0.80 cap runs two draws side by side. The first one's re-ask at its worst case does not fit beside the
        # second, so that draw is dropped, and the others go on.
        self.one_bad_first(GOOD[0])
        self.fakes.seconds = {"draw": 30}
        _, _, _, record = self.one()
        first = record["parity"]["draws"][0]
        self.assertEqual((first["error"], first["answer"]["asked_again"]), ("DrawNotUsed", False))
        self.assertEqual((record["parity"]["draws_read"], self.asked_again()), (4, []))

    def test_a_reask_whose_worst_case_does_not_fit_the_question_is_not_made(self):
        # (c) A draw at its worst case is about US$0.36, its re-ask about US$0.445. After research (0.0654) and the
        # first answer (0.0228), 0.50 has room for a first ask and none for a re-ask.
        self.fakes.draw_answers = dict(NONE_READ)
        _, _, _, record = self.one(max_usd="0.50")
        failed = [d for d in record["parity"]["draws"] if d["outcome"] == "failed"]
        self.assertGreater(len(failed), 0)
        self.assertFalse(any(d["answer"]["asked_again"] for d in failed))
        self.assertEqual(record["parity"]["posted"]["source"], "single call")
        self.assertEqual(self.asked_again(), [])

    # Research and an answer in Chinese characters (SYNTHETIC): in a re-ask's three messages the meter counts each as six.
    HAN_RESEARCH = "\u4e2d\u6587\u7814\u7a76\u6587\u672c\u3002\n" * 750
    HAN_REASONING = "\u4e0d\u80fd\u56de\u7b54\u3002\n" * 3000

    def test_a_reask_whose_messages_cost_more_than_the_gate_held_is_not_made(self):
        # The checker's finding 1 of 22 Dec 2026: the gate held 0.445 for draw 3's re-ask, the call failed and was
        # booked at 0.497, and the question stood above its cap before any single forecast.
        self.models.research_answer = self.HAN_RESEARCH
        self.fakes.costs = dict(COSTS, draw="0.08")
        self.fakes.draw_answers = {
            1: GOOD[0], 2: GOOD[1], 3: self.HAN_REASONING, 4: RuntimeError("SYNTHETIC outage"), 5: GOOD[2], 6: GOOD[3],
        }
        _, _, _, record = self.one(**self.ONE_AT_A_TIME)
        made = record["parity"]
        third = made["draws"][2]
        self.assertEqual((third["error"], third["answer"]["asked_again"], third["answer"]["reason"]),
                         ("DrawNotUsed", False, "invalid"))
        self.assertEqual(self.asked_again(), [])
        held = D(made["plan"]["reask_worst_case_usd"])
        draws = [line for line in self.spend() if line.get("purpose") == "parity_forecaster"]
        self.assertTrue(all(D(line["worst_case_usd"]) <= held for line in draws))
        self.assertLessEqual(self.total(draws), D(made["plan"]["question_cap_usd"]))

    def test_a_usable_first_answer_stands_when_its_reask_would_cost_more_than_the_gate_held(self):
        self.models.research_answer = self.HAN_RESEARCH
        no_tail = line_up([12 + 5 * i for i in range(11)], above=None)
        self.fakes.draw_answers[1] = self.HAN_REASONING + no_tail
        _, _, _, record = self.one(max_usd="9")
        first = record["parity"]["draws"][0]
        self.assertEqual((first["outcome"], first["answer"]["asked_again"], first["answer"]["first_problem"]),
                         ("ok", False, "tails"))
        self.assertEqual((record["parity"]["draws_read"], self.asked_again()), (5, []))
        # The same answer in plain English is asked about: only the size of the messages stopped it.
        self.fakes.draw_answers = {len(self.fakes.of("draw")) + 1: no_tail}
        self.models.research_answer = "SYNTHETIC research."
        self.forecast(self.bot(max_usd="9"), [numeric_q(2)])
        self.assertEqual(len(self.asked_again()), 1)

    def test_a_run_past_its_time_makes_no_reask_for_a_draw(self):
        real = self.fakes._forecast_answer
        for late, reasks in ((False, 1), (True, 0)):
            with self.subTest(late=late):
                clock = [0.0]

                def answer(model: str, prompt: str, n: int) -> str:
                    # The run's budget and its grace pass while the first draw is answered.
                    clock[0] = 6 * 3600.0 if late else 0.0
                    return real(model, prompt, n)

                self.models.forecast_answer = answer
                done, asked = self.fakes.counts["draw"], len(self.asked_again())
                self.fakes.draw_answers = {done + 1: UNREADABLE}
                bot = self.bot(max_usd="9")
                bot.run_budget = RunBudget(30, clock=lambda: clock[0])
                [report] = self.forecast(bot, [numeric_q(1 + late)])
                self.assertNotIsInstance(report, BaseException, repr(report))
                self.assertEqual(len(self.asked_again()) - asked, reasks)
                first = self.notes(publish=True)[numeric_q(1 + late).id_of_question]["draws"][0]
                self.assertEqual((first["answer"]["asked_again"], first["outcome"]),
                                 (not late, "failed" if late else "ok"))

    def test_no_reask_starts_once_parity_is_stopped_for_the_day(self):
        meter = self.make_meter(cap="4.00", reserve="0", clock=self.now)  # The failed draws' quarter is 1.00.
        slot, other = meter.open_draw(D("0.36")), meter.open_draw(D("0.36"))
        other.booked = D("0.60")
        meter.close_draw(other, failed=True)
        slot.booked = D("0.02")
        # 0.60 failed and 0.36 running fit the quarter, and this re-ask adds nothing to the draw's own worst case.
        self.assertTrue(meter.widen_draw(slot, D("0.30")))
        # Another question's dearer draw finds no room even with none running: parity stops for the day, re-asks too.
        self.assertTrue(meter.parity_stopped(D("0.45")))
        self.assertFalse(meter.widen_draw(slot, D("0.30")))

    def test_a_reask_that_does_not_fit_the_failed_draws_quarter_is_not_made(self):
        # A cap of 1.80 gives failed draws 0.45: room for a draw's worst case, none for a first answer and its re-ask.
        self.one_bad_first(GOOD[0])
        _, _, _, record = self.one(cap="1.80")
        self.assertEqual(record["parity"]["draws"][0]["answer"]["asked_again"], False)
        self.assertEqual(self.asked_again(), [])

    def test_a_first_answer_mostly_beyond_a_bound_stands_when_its_reask_is_cut_off(self):
        # P2's own rule (numeric.settle_kinds): a range problem is asked about once, and the first answer stands.
        self.one_bad_first(GOOD[0])
        self.fakes.draw_answers[1] = MOSTLY_ABOVE
        self.fakes.draw_endings = {2: CUT}
        _, _, _, record = self.one(**self.ONE_AT_A_TIME)
        first = record["parity"]["draws"][0]
        self.assertEqual(
            (first["outcome"], first["answer"]["first_problem"], first["answer"]["asked_again"]), ("ok", "range", True)
        )

    def test_a_draw_with_a_missing_line_is_asked_again_and_is_never_lost(self):
        # The first answer can be used as it is, so whatever becomes of its re-ask the draw is read.
        for name, second, ending, options in (
            ("a whole second answer", GOOD[0], None, self.ONE_AT_A_TIME),
            ("a second answer that cannot be read", UNREADABLE, None, self.ONE_AT_A_TIME),
            ("a re-ask that fails", RuntimeError("SYNTHETIC outage"), None, self.ONE_AT_A_TIME),
            ("a re-ask cut off", GOOD[0], CUT, self.ONE_AT_A_TIME),
            ("no room for a re-ask in the failed draws' quarter", GOOD[0], None, {"cap": "1.80"}),
        ):
            with self.subTest(name):
                case = _Today("runTest")
                case.setUp()
                try:
                    case.fakes.draw_answers = {1: line_up([12 + 5 * i for i in range(11)], above=None)}
                    asked_again = options is self.ONE_AT_A_TIME
                    later = [second, *GOOD[1:]] if asked_again else GOOD[1:]
                    case.fakes.draw_answers |= dict(enumerate(later, start=2))
                    case.fakes.draw_endings = {} if ending is None else {2: ending}
                    _, _, _, record = case.one(**options)
                finally:
                    case.tearDown()
                    case.doCleanups()
                made = record["parity"]
                first = made["draws"][0]
                self.assertEqual((first["outcome"], first["answer"]["first_problem"]), ("ok", "tails"))
                # A call that fails is booked at its worst case, as ever, and under this cap that is the room of the
                # draws after it: two are read then, five otherwise.
                self.assertEqual(made["draws_read"], 2 if name == "a re-ask that fails" else 5)
                self.assertEqual(first["answer"]["asked_again"], asked_again)
                # Its stated chance above says which answer it stands on.
                self.assertEqual(first["answer"]["above"], 0.005 if name == "a whole second answer" else None)

    def test_the_gate_counts_a_running_reask_against_every_other_draw(self):
        plan = parity.Plan(
            level=parity.LEVEL_FULL, draws=5, old_forecast=True, extra_usd=D("2.00"), why="", max_usd=D("2.00"),
            draw_worst_usd=D("0.36"), old_worst_usd=D("0.26"), reask_worst_usd=D("0.45"),
        )
        booked = [D("0")]
        gate = parity.Gate(plan, lambda: booked[0])
        gate.running = 3

        def fits(worst: Decimal) -> bool:
            return True

        # The quarter has no room: nothing is counted.
        self.assertFalse(gate.start_reask(1, lambda worst: False))
        self.assertEqual(gate.in_flight, 3 * D("0.36"))
        self.assertTrue(gate.start_reask(1, fits))
        self.assertTrue(gate.start_reask(2, fits))
        self.assertEqual(gate.in_flight, 3 * D("0.36") + 2 * D("0.09"))
        # 0.65 booked, two re-asks and this one at 0.45 are 2.00, which fits exactly; a cent more does not.
        booked[0] = D("0.66")
        self.assertFalse(gate.start_reask(3, fits))
        booked[0] = D("0.65")
        self.assertTrue(gate.start_reask(3, fits))
        gate.draw_ended(1)
        self.assertEqual(gate.in_flight, 2 * D("0.45"))
        # Draws 4 and 5 keep the room for today's single forecast; the retry round's draws keep none.
        gate = parity.Gate(plan, lambda: booked[0])
        gate.running = 1
        booked[0] = D("1.30")
        self.assertFalse(gate.start_reask(4, fits))
        self.assertTrue(gate.start_reask(6, fits))

    def test_a_draw_does_not_start_in_the_room_a_running_reask_holds(self):
        plan = parity.Plan(
            level=parity.LEVEL_FIVE, draws=5, old_forecast=False, extra_usd=D("1.20"), why="", max_usd=D("1.20"),
            draw_worst_usd=D("0.36"), old_worst_usd=D("0.26"), reask_worst_usd=D("0.45"),
        )
        loop = VirtualTimeLoop()
        booked = [D(0)]
        started: dict[int, float] = {}
        gate = parity.Gate(plan, lambda: booked[0])

        async def make_draw(number: int) -> Any:
            started[number] = loop.time()
            await asyncio.sleep(10 if number == 1 else 20)
            booked[0] += D("0.02")
            if number == 1:
                self.assertTrue(gate.start_reask(1, lambda worst: True))
                await asyncio.sleep(100)
                booked[0] += D("0.02")
            return type("Draw", (), {"prediction_value": 0.3})()

        run = run_virtual(
            parity.run_draws(
                plan=plan, gate=gate, make_draw=make_draw, refusal_of=lambda error: None, timer=loop.time, needs_three=True
            ),
            loop,
        )
        self.assertEqual((len(run.read), run.limited), (5, None))
        # Draws 2 and 3 end at 20 s with 0.06 booked. Beside the re-ask (0.45) one draw's 0.36 fits 1.20 and two
        # (1.23) do not. Counted at a draw's 0.36, the re-ask would have let both start (1.14).
        self.assertEqual(started, {1: 0, 2: 0, 3: 0, 4: 20, 5: 40})

    def test_a_widened_slot_is_given_back_when_the_draw_ends(self):
        meter = self.make_meter(cap="4.00", reserve="0", clock=self.now)
        slot, other = meter.open_draw(D("0.40")), meter.open_draw(D("0.40"))
        slot.booked = D("0.05")
        self.assertFalse(meter.widen_draw(slot, D("0.56")))
        self.assertEqual((slot.worst_case, meter.draws_running), (D("0.40"), D("0.80")))
        self.assertTrue(meter.widen_draw(slot, D("0.55")))
        self.assertEqual((slot.worst_case, meter.draws_running), (D("0.60"), D("1.00")))
        self.assertIsNone(meter.open_draw(D("0.01")))
        meter.close_draw(slot, failed=False)
        self.assertEqual(meter.draws_running, D("0.40"))
        self.assertFalse(meter.widen_draw(slot, D("0.01")))
        meter.close_draw(other, failed=False)

    def test_every_call_of_a_draw_is_inside_the_worst_case_the_gate_counts(self):
        self.models.research_answer = "SYNTHETIC research sentence. " * 500
        # The first answer of each question's first draw cannot be read, so a re-ask is made for each.
        self.fakes.draw_answers = {n: "x" * 3000 for n in (1, 7, 13)}
        questions = [numeric_q(1), discrete_q(2, outcomes=40, open_upper_bound=True), discrete_q(3, outcomes=90)]
        self.forecast(self.bot(**self.ONE_AT_A_TIME), questions)
        plans = {q: made["plan"] for q, made in self.notes(publish=True).items()}
        lines = [line for line in self.spend() if line.get("purpose") == parity.FORECASTER_PURPOSE]
        self.assertEqual(len(self.asked_again()), 3)
        for request, line in zip(self.fakes.of("draw"), lines, strict=True):
            limit = "reask_worst_case_usd" if AGAIN in request["prompt"] else "draw_worst_case_usd"
            self.assertLessEqual(D(line["worst_case_usd"]), D(plans[line["question_id"]][limit]))


class FailedDrawTests(NumericCase):
    """A draw that failed, however it failed, is never counted as read and never reaches the posted mean."""

    # Room for five draws side by side, so requests 1 to 5 are the draws' first asks, whatever fails.
    ROOM = {"max_usd": "9", "cap": "60"}
    OUTSIDE = [99.5, 105, 110, 120, 130, 140, 150, 160, 170, 180, 190]
    # By the word a failed draw's note gives: what its calls answer, how they end, and its answer's reason.
    WAYS = {
        "nothing to read": (UNREADABLE, None, "DrawNotUsed", "invalid"),
        "percentiles that fall": (line_up([90 - 5 * i for i in range(11)]), None, "DrawNotUsed", "invalid"),
        "a slip of units": (line_up([1e6 + i for i in range(11)]), None, "DrawNotUsed", "units"),
        "refused by the floors": (line_up(OUTSIDE, None, "98%"), None, "DrawNotUsed", "floors"),
        "refused by the floors, its lines at fault too": (line_up(OUTSIDE, None, None), None, "DrawNotUsed", "floors"),
        "a call that fails": (RuntimeError("SYNTHETIC outage"), None, "RuntimeError", None),
        "cut off": (GOOD[0], CUT, "CutOffAtLimit", None),
        "no answer text": (GOOD[0], {"reasoning": GOOD[0]}, "NoAnswerText", None),
        "refused": (GOOD[0], {"finish_reason": "content_filter"}, "RefusedReply", None),
    }

    def failing(self, way: str, good: dict[int, str]) -> dict[str, Any]:
        """One question whose every draw call ends this way but the `good` ones: its record and its posted CDF."""
        answer, ending, _, _ = self.WAYS[way]
        case = _Today("runTest")
        case.setUp()
        try:
            bad = [n for n in range(1, 30) if n not in good]
            case.fakes.draw_answers = dict.fromkeys(bad, answer) | good
            case.fakes.draw_endings = {} if ending is None else dict.fromkeys(bad, ending)
            _, cdf, _, record = case.one(**self.ROOM)
        finally:
            case.tearDown()
            case.doCleanups()
        return {"cdf": cdf, "parity": record["parity"], "members": record["model_forecasts"]}

    def assert_failed(self, draw: dict[str, Any], way: str) -> None:
        _, _, error, reason = self.WAYS[way]
        self.assertEqual((draw["outcome"], draw["error"]), ("failed", error))
        self.assertNotIn("forecast", draw)
        self.assertEqual((draw.get("answer") or {}).get("reason"), reason)

    def test_two_failed_and_three_read_post_the_mean_of_the_three(self):
        question = numeric_q(1)
        heights = [cdf_of(GOOD[n], question) for n in (2, 3, 4)]
        grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
        wanted = numeric.to_submission_p2(numeric.mixture(heights), grid, even_floor=numeric.EVEN_FLOOR_DEFAULT)
        for way in self.WAYS:
            with self.subTest(way):
                found = self.failing(way, {3: GOOD[2], 4: GOOD[3], 5: GOOD[4]})
                made = found["parity"]
                self.assertEqual((made["draws_read"], made["posted"]["source"]), (3, "draws"))
                for draw in made["draws"][:2]:
                    self.assert_failed(draw, way)
                self.assertEqual([draw["outcome"] for draw in made["draws"][2:]], ["ok"] * 3)
                self.assertEqual(len(found["members"]), 3)
                for got, want in zip(found["cdf"], wanted, strict=True):
                    self.assertAlmostEqual(got, want, places=12)

    def test_two_read_are_never_three_whatever_failed_beside_them(self):
        todays = self.todays_cdf()
        for way in self.WAYS:
            with self.subTest(way):
                found = self.failing(way, {4: GOOD[3], 5: GOOD[4]})
                made = found["parity"]
                self.assertEqual((made["draws_read"], made["posted"]["source"]), (2, "single call"))
                failed = [draw for draw in made["draws"] if draw["outcome"] != "ok"]
                # Three of the five, and the one of the retry round.
                self.assertEqual((len(failed), made["retried"]), (4, True))
                for draw in failed:
                    self.assert_failed(draw, way)
                self.assertEqual(found["cdf"], todays)


class NeverTwoSinglesTests(NumericCase):
    """The unposted single forecast made for the pair is the posted one when the draws then do not stand."""

    # After three draws the question's cap has room for the single forecast at its worst case, not for it and a draw.
    TIGHT = {"max_usd": "0.75"}

    def test_the_single_forecast_is_made_between_the_draws_here(self):
        _, _, _, record = self.one(**self.TIGHT)
        self.assertEqual(record["parity"]["old"]["before_draw"], 4)
        self.assertEqual(record["parity"]["posted"]["source"], "draws")

    def test_pooling_refused_posts_the_one_already_made(self):
        with mock.patch.object(p2_numeric, "pooled", side_effect=numeric.DistributionError("SYNTHETIC")):
            _, cdf, comment, record = self.one(**self.TIGHT)
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual((len(self.fakes.of("forecast")), len(self.metaculus.forecasts())), (1, 1))
        made = record["parity"]
        self.assertEqual(
            (made["not_pooled"], made["posted"]["source"], made["old"]["made"]), ("DistributionError", "single call", False)
        )
        self.assertEqual(record["model_forecasts"][0]["model"], "anthropic/claude-opus-5.5")
        self.assertIn("1 forecast from anthropic/claude-opus-5.5, submitted as", self.rule_line(comment))

    def test_pooling_refused_with_no_single_made_yet_makes_it_now(self):
        with mock.patch.object(p2_numeric, "pooled", side_effect=ValueError("SYNTHETIC")):
            _, cdf, _, record = self.one(max_usd="9")
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual(len(self.fakes.of("forecast")), 1)
        self.assertEqual(record["parity"]["not_pooled"], "ValueError")
        self.assertNotIn("parity_old_shadow", self.calls_by_purpose())

    def test_pooling_is_tried_on_all_the_draws_before_anything_rests_on_them(self):
        real = p2_numeric.pooled

        def alone_only(predictions: Any, *rest: Any) -> Any:
            if len(predictions) > 1:
                raise numeric.DistributionError("SYNTHETIC")
            return real(predictions, *rest)

        with mock.patch.object(p2_numeric, "pooled", side_effect=alone_only):
            _, cdf, _, record = self.one(**self.TIGHT)
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual((record["parity"]["not_pooled"], record["parity"]["posted"]["source"]),
                         ("DistributionError", "single call"))
        self.assertEqual((len(self.fakes.of("forecast")), len(self.metaculus.forecasts())), (1, 1))

    def test_an_error_parity_did_not_plan_for_posts_the_one_already_made(self):
        with mock.patch.object(parity, "note", side_effect=ZeroDivisionError("SYNTHETIC")):
            _, cdf, _, record = self.one()
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual((len(self.fakes.of("forecast")), len(self.metaculus.forecasts())), (1, 1))
        self.assertNotIn("parity", record)

    def test_an_error_before_any_single_forecast_makes_it_now(self):
        with mock.patch.object(parity, "run_draws", side_effect=ZeroDivisionError("SYNTHETIC")):
            _, cdf, _, _ = self.one()
        self.assertEqual(cdf, self.todays_cdf())
        self.assertEqual(len(self.fakes.of("forecast")), 1)

    def test_one_the_fallback_forecaster_made_is_named_as_such_when_it_is_posted(self):
        real = self.fakes._forecast_answer

        def answer(model: str, prompt: str, n: int) -> str:
            # Today's prompt: Opus gives nothing that can be read, the fallback forecaster does.
            return UNREADABLE if "opus" in model and not is_p2_prompt(prompt) else real(model, prompt, n)

        self.models.forecast_answer = answer
        with mock.patch.object(parity, "note", side_effect=ZeroDivisionError("SYNTHETIC")):
            _, _, comment, record = self.one(max_usd="9")
        self.assertEqual([r["model"] for r in self.fakes.of("forecast")][-1], "openrouter/openai/gpt-6.1-terra")
        self.assertEqual(record["forecaster_model"], "openai/gpt-6.1-terra")
        self.assertEqual([m["model"] for m in record["model_forecasts"]], ["openai/gpt-6.1-terra"])
        self.assertIn("the fallback forecaster", self.rule_line(comment))
        self.assertEqual(len(self.metaculus.forecasts()), 1)


class BesideP2Tests(NumericCase):
    """GLASS_EARTH_P2_NUMERIC beside this switch: parity's draws first; P2 on is what follows where they do not post."""

    def test_p2_on_is_not_asked_where_the_draws_post(self):
        _, cdf, comment, record = self.one(p2="true")
        self.assertIn("the mean of 5 of 5 forecasts from anthropic/claude-opus-5.5 at reasoning effort high",
                      self.rule_line(comment))
        self.assertEqual(self.calls_by_purpose()["p2_forecaster"], 0)
        self.assertNotIn("p2", record)
        self.assertEqual((record["parity"]["draws_read"], record["parity"]["posted"]["forecast"]), (5, {"cdf": cdf}))

    def test_p2_on_is_the_fall_back_where_they_do_not(self):
        self.fakes.draw_answers = dict(NONE_READ)
        self.fakes.single_answer = GOOD[2]
        bot, cdf, comment, record = self.one(p2="true")
        self.assertEqual(self.calls_by_purpose()["p2_forecaster"], 1)
        self.assertIsNone(bot._p2_stood_down)
        self.assertTrue(record["p2"]["used"])
        self.assertEqual(record["parity"]["posted"], {"source": "single call", "forecast": {"cdf": cdf}})
        self.assertIn("1 forecast from anthropic/claude-opus-5.5, from eleven percentiles", self.rule_line(comment))

    def test_a_failed_draw_stands_nothing_down_and_raises_no_alert(self):
        self.fakes.draw_answers = {n: RuntimeError("SYNTHETIC outage") for n in range(1, 60)}
        self.fakes.single_answer = GOOD[2]
        bot = self.bot(p2="true", max_usd="9")
        with mock.patch.object(type(bot), "_alert", side_effect=AssertionError("an alert")):
            self.forecast(bot, [numeric_q(1)])
        [record] = self.sealed_records()
        failed = [draw["error"] for draw in record["parity"]["draws"] if draw["outcome"] == "failed"]
        self.assertGreater(len(failed), 0)
        self.assertEqual(set(failed), {"RuntimeError"})
        self.assertIsNone(bot._p2_stood_down)
        self.assertTrue(record["p2"]["used"])

    def test_with_p2_unset_nothing_of_its_own_path_runs(self):
        bot = self.bot()
        self.fakes.draw_answers = {2: RuntimeError("SYNTHETIC outage")}
        with (
            mock.patch.object(type(bot), "_p2_member", side_effect=AssertionError("P2 ran")),
            mock.patch.object(type(bot), "_p2_hand_off", side_effect=AssertionError("P2's shadow ran")),
        ):
            self.forecast(bot, [numeric_q(1), discrete_q(1)])
        self.assertEqual((bot.p2_numeric, bot._p2_notes, bot._p2_stood_down), ("off", {}, None))
        self.assertNotIn("p2_forecaster", self.calls_by_purpose())
        self.assertEqual(len(self.metaculus.forecasts()), 2)

    def test_with_this_switch_unset_p2s_forecasts_are_pooled_only_with_p2_on(self):
        # The checker's finding 5 of 22 Dec 2026: at shadow two P2 forecasts are combined by today's median, as before
        # this switch was built, never by P2's mean.
        question = numeric_q(1)
        grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
        for mode, pooled in (("shadow", False), ("true", True)):
            with self.subTest(p2=mode):
                bot = self.bot(numeric_on="", p2=mode)
                made = []
                for answer in (GOOD[0], MOSTLY_ABOVE):
                    heights = cdf_of(answer, question)
                    floored = numeric.to_submission_p2(heights, grid, even_floor=bot._p2_even_floor)
                    made.append(p2_numeric.p2_distribution(
                        floored, question, even_floor=bot._p2_even_floor, member_heights=heights
                    ))
                with mock.patch.object(bot, "_p2_pool", wraps=bot._p2_pool) as pool:
                    asyncio.run(bot._aggregate_predictions(made, question))
                self.assertEqual(pool.called, pooled)

    def test_shadow_is_asked_after_the_run_with_the_posted_forecast_as_its_live_one(self):
        self.set_env(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD="50.00")
        bot = self.bot(p2="shadow")

        async def both():
            reports = await bot.forecast_questions([numeric_q(1)], return_exceptions=True)
            asked = Counter(self.fakes.counts)
            line = await bot.p2_shadow_pass(start_by=NOW + timedelta(hours=1), stop_at=NOW + timedelta(hours=2))
            return reports, asked, line

        self.loop = VirtualTimeLoop()
        # The shadow's member gets SINGLE, which P2 cannot use, so its record falls back on the live forecast.
        [report], asked, line = run_virtual(both(), self.loop)
        self.assertNotIsInstance(report, BaseException, repr(report))
        [payload] = self.metaculus.forecasts()
        self.assertEqual((asked["draw"], asked["forecast"]), (5, 1))
        self.assertGreater(self.fakes.counts["forecast"], 1, line)
        [shadow] = self.sealed_records("forecasts/p2_shadow.jsonl", "forecasts/p2_shadow_boxes.jsonl")
        self.assertEqual((shadow["p2"]["mode"], shadow["p2"]["used"]), ("shadow", False))
        self.assertEqual(shadow["p2"]["cdf"], payload["continuous_cdf"])


class ConsoleTests(NumericCase):
    # Values no other text of a run holds.
    VALUES = ("12.375", "47.625", "13.875", "41.75", "66.25")

    def test_no_line_of_a_run_holds_a_draws_value_or_the_single_forecasts(self):
        """The public console, and the runner's log, while draws, a re-ask, a failure and the pair are made."""
        import main

        self.fakes.draw_answers = {
            1: UNREADABLE + "\nPercentile 1: 12.375", 2: "Percentile 50: 47.625",
            3: line_up([13.875 + 4.4375 * i for i in range(11)]), 4: GOOD[1], 5: GOOD[2], 6: GOOD[3],
        }
        lines: list[str] = []
        bot = self.bot(**ReaskTests.ONE_AT_A_TIME)
        with mock.patch.object(main, "note", lines.append), self.assertLogs(level="DEBUG") as logged:
            self.forecast(bot, [numeric_q(1)])
        made = self.notes(publish=True)[97001]
        self.assertEqual((made["posted"]["source"], made["old"]["made"]), ("draws", True))
        self.assertTrue(any(line.startswith("Parity:") for line in lines))
        for line in lines:
            for value in (*self.VALUES, "Percentile", "%"):
                self.assertNotIn(value, line)
        # In the runner's log the template's report of the posted forecast is today's and still lists the forecasts it
        # was made from (ruling 10): a posted draw's values are there and nowhere else, a dropped one's nowhere.
        for record in logged.records:
            text = record.getMessage() + str(record.exc_info or "")
            for value in ("12.375", "47.625", "41.75", "66.25"):
                self.assertNotIn(value, text, record.name)

    def test_the_line_for_too_few_draws_holds_counts_money_and_types_only(self):
        import main

        self.fakes.draw_answers = dict(NONE_READ)
        lines: list[str] = []
        bot = self.bot(max_usd="9")
        with mock.patch.object(main, "note", lines.append):
            self.forecast(bot, [numeric_q(1)])
        [line] = [text for text in lines if text.startswith("Parity:")]
        self.assertEqual(
            line,
            "Parity: question 97001 (post 9701): 0 of 5 draws read: 8 failed (8 DrawNotUsed); "
            "its one retry round was made; posted: today's single call",
        )


class EightAtOnceTests(NumericCase):
    def watch(self, bot: Any) -> dict[str, Decimal]:
        """The most the daily cap and the failed draws' quarter ever held, on worst cases, looked at after each change."""
        meter = bot.meter
        seen = {"cap": D(0), "quarter": D(0)}

        def then_look(real: Any) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                made = real(*args, **kwargs)
                seen["cap"] = max(seen["cap"], meter.counted_today + meter.in_flight)
                seen["quarter"] = max(seen["quarter"], meter.failed_draws_today + meter.draws_running)
                return made

            return call

        for name in ("reserve_call", "open_draw", "widen_draw", "close_draw"):
            setattr(meter, name, then_look(getattr(meter, name)))
        return seen

    def test_a_tight_day_never_passes_a_limit_and_every_question_gets_one_forecast(self):
        """
        8 questions side by side, a third of the draws' answers unreadable (so re-asks and failed draws), a fifth of
        the draws' calls near their worst case.
        """
        self.set_env(GLASS_EARTH_MINIBENCH_FULL_VALUE="true")
        self.fakes.seconds = {"research": 20, "draw": 30, "forecast": 25, "parser": 2}
        self.fakes.draw_answers = {n: UNREADABLE for n in range(3, 600, 3)}
        self.fakes.draw_costs = {n: "0.33" for n in range(5, 600, 5)}
        self.fakes.single_answer = None
        reasks = 0
        for cap, high in (("6.00", "1.60"), ("9.00", "0.80"), ("19.40", "1.60"), ("19.40", "0.80")):
            with self.subTest(cap=cap, high=high):
                shutil.rmtree("forecasts", ignore_errors=True)
                self.metaculus.posts.clear()
                self.fakes.counts.clear()
                self.fakes.requests.clear()
                bot = self.bot(cap=cap, high_value_max_usd=high, at_once=8)
                seen = self.watch(bot)
                questions = [q for n in range(1, 9) for q in (numeric_q(n), discrete_q(n))]
                self.forecast(bot, questions)
                self.assertLessEqual(seen["cap"], D(cap))
                self.assertLessEqual(seen["quarter"], D(cap) / 4)
                self.assertEqual((bot.meter.draws_running, bot.meter.in_flight), (D(0), D(0)))
                posted = Counter(f["question"] for f in self.metaculus.forecasts())
                self.assertEqual(posted, Counter(q.id_of_question for q in questions))
                notes = self.notes(publish=True)
                self.assertEqual(len(notes), len(questions))
                lines = self.spend()
                for question_id, made in notes.items():
                    # The question's cap holds for all but today's single call where that is the posted one (reading 10).
                    spent = self.total(lines, question_id=question_id)
                    if made["posted"]["source"] != "draws":
                        spent -= self.total(lines, question_id=question_id, purpose="forecaster")
                        spent -= self.total(lines, question_id=question_id, purpose="parser")
                    self.assertLessEqual(spent, D(made["plan"]["question_cap_usd"]))
                    self.assertEqual(made["posted"]["source"] == "draws", made["draws_read"] >= 3)
                reasks += sum(AGAIN in request["prompt"] for request in self.fakes.of("draw"))
        self.assertGreater(reasks, 0)
