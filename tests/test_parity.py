"""
Parity (parity.py, GLASS_EARTH_PARITY) on fakes: the settings, the five
draws and their aggregation, the 3 of 5 rule with its one retry round and
fall-back, the switch point, the paired record, how every call is booked,
the per-question cap, and the reserve. Each reading of a case the rule left
open (the list at the top of parity.py) has a test named for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import faulthandler
import io
import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from unittest import mock

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

from forecasting_tools import NumericQuestion, PredictedOption, PredictedOptionList

import parity
from guardrails import guard_binary
import test_p2_wiring as p2w
from parity_fakes import NOW, OPTIONS, TODAY, UNREADABLE, ParityTestCase, _call, binary, choice, history_lines, shares, write_history, yes
from spend import SpendCapReached
from support import OfflineTestCase, SyntheticModels, load_fixture
from virtual_time import VirtualTimeLoop, run_virtual

OPUS = "openrouter/anthropic/claude-opus-5.5"
DRAW_EFFORT = {"reasoning": {"effort": "high"}}


class SettingsTests(OfflineTestCase):
    def test_the_tests_start_with_every_parity_and_asknews_setting_unset(self):
        """
        Each name parity.py and asknews_source.py read is cleared by tests/support.py, so a value set in the shell
        never reaches a test (parity's rebase onto main with P2, the P2T checker's T101 of 21 December 2026), and
        every such name the bot's code holds is one of them.
        """
        import asknews_source

        names = {
            parity.PARITY_ENV, parity.MODEL_ENV, parity.MAX_USD_ENV, parity.HIGH_VALUE_MAX_USD_ENV, parity.NUMERIC_ENV,
            parity.DRAWS_ENV, parity.OLD_FORECAST_ENV,
            asknews_source.SWITCH_ENV, asknews_source.PRICE_ENV,
            asknews_source.API_KEY_ENV, asknews_source.CLIENT_ID_ENV, asknews_source.SECRET_ENV,
        }
        # Nine since Alex's answer 6 of 21 Dec 2026, evening (the high-value cap); ten with the numeric switch;
        # twelve with the two of 28 Dec 2026 (tests/test_parity_draws_setting.py).
        self.assertEqual(len(names), 12)
        top = Path(__file__).resolve().parent.parent
        source = (top / "tests" / "support.py").read_text(encoding="utf-8")
        cleared = re.search(r"for _name in \((.*?)\):\s*\n\s*os\.environ\.pop\(_name, None\)", source, re.S)
        self.assertIsNotNone(cleared)
        for name in sorted(names):
            with self.subTest(name=name):
                self.assertIn(f'"{name}"', cleared.group(1))
                self.assertNotIn(name, os.environ)
        held = set()
        for path in sorted(top.glob("*.py")) + sorted(top.glob("scripts/*.py")):
            held |= set(re.findall(r'"((?:GLASS_EARTH_(?:PARITY|ASKNEWS)|ASKNEWS_)[A-Z_]*)"', path.read_text(encoding="utf-8")))
        self.assertEqual(held, names)

    def test_parity_is_off_unless_set_to_true(self):
        for raw in (None, "", "  ", "false", "FALSE"):
            env = {} if raw is None else {parity.PARITY_ENV: raw}
            self.assertFalse(parity.settings_from_env(env).on, raw)
        for raw in ("true", " True "):
            self.assertTrue(parity.settings_from_env({parity.PARITY_ENV: raw}).on, raw)
        for raw in ("yes", "1", "on"):
            with self.assertRaises(parity.ParitySettingError):
                parity.settings_from_env({parity.PARITY_ENV: raw})

    def test_the_model_is_a_setting_and_defaults_to_opus_at_effort_high(self):
        # Ruling 4 of 21 Dec 2026: the draws' effort is high, for every model the setting may name.
        on = {parity.PARITY_ENV: "true"}
        default = parity.settings_from_env(on)
        self.assertEqual((default.model, default.effort), (OPUS, "high"))
        for name in ("anthropic/claude-fable-5.2", "openrouter/openai/gpt-6.3-astra", "anthropic/claude-opus-5.5"):
            chosen = parity.settings_from_env({**on, parity.MODEL_ENV: name})
            self.assertEqual(chosen.model, "openrouter/" + name.removeprefix("openrouter/"))
            self.assertEqual(chosen.effort, "high")
        with self.assertRaises(parity.ParitySettingError):
            parity.settings_from_env({**on, parity.MODEL_ENV: "openai/gpt-6-luna"})

    def test_every_parity_model_has_a_price_so_its_calls_can_be_metered(self):
        from spend import price_for

        for name in parity.DRAW_EFFORT:
            self.assertGreater(price_for("openrouter/" + name).completion, Decimal("0"))

    def test_the_parity_models_prices_are_the_ones_read_from_openrouters_list(self):
        # (m) OpenRouter's public model list as spend.MODEL_PRICES records it, US$ a token in and out, and
        # gpt-6.3-astra's dearer rate from 272,000 prompt tokens. A wrong price misstates every worst case.
        from spend import price_for

        listed = {
            "anthropic/claude-opus-5.5": (Decimal("0.000004"), Decimal("0.00002"), None, None, None),
            "anthropic/claude-opus-5.6": (Decimal("0.000004"), Decimal("0.00002"), None, None, None),
            "anthropic/claude-fable-5.2": (Decimal("0.000008"), Decimal("0.00004"), None, None, None),
            "openai/gpt-6.3-astra": (Decimal("0.000008"), Decimal("0.00004"), 272000, Decimal("0.000016"), Decimal("0.00006")),
        }
        self.assertEqual(set(listed), set(parity.DRAW_EFFORT))
        for name, values in listed.items():
            price = price_for("openrouter/" + name)
            self.assertEqual(
                (price.prompt, price.completion, price.long_prompt_from_tokens, price.long_prompt, price.long_completion),
                values,
                name,
            )

    def test_the_per_question_cap_defaults_to_80_cents(self):
        on = {parity.PARITY_ENV: "true"}
        self.assertEqual(parity.settings_from_env(on).max_usd, Decimal("0.80"))
        self.assertEqual(parity.settings_from_env({**on, parity.MAX_USD_ENV: "1.50"}).max_usd, Decimal("1.50"))
        for raw in ("0", "-1", "a lot"):
            with self.assertRaises(parity.ParitySettingError):
                parity.settings_from_env({**on, parity.MAX_USD_ENV: raw})

    def test_with_the_switch_off_the_other_settings_are_not_read(self):
        left = {parity.MODEL_ENV: "no such model", parity.MAX_USD_ENV: "nonsense"}
        self.assertEqual(parity.settings_from_env(left), parity.ParitySettings())

    def test_the_effort_goes_in_the_request_body_which_litellm_sends_as_it_is(self):
        self.assertEqual(parity.reasoning_request("high"), {"extra_body": DRAW_EFFORT})

    def test_parity_needs_an_ensemble_of_one(self):
        # Ruling 17 (tests/test_parity_rulings.py): with another size, parity is off and an alert says why.
        self.set_env(GLASS_EARTH_PARITY="true", GLASS_EARTH_ENSEMBLE_SIZE="3")
        bot = self.make_bot(publish=False)
        self.assertFalse(bot.parity.on)
        self.assertIsNone(bot._parity_llm)
        self.assertEqual([alert.kind for alert in bot.alerts.alerts], ["setting_ignored"])

    def test_unusable_parity_settings_stop_the_run_before_anything_is_fetched_or_spent(self):
        import main

        for name, value in (
            ("GLASS_EARTH_PARITY", "maybe"),
            ("GLASS_EARTH_PARITY_MODEL", "openai/gpt-6-luna"),
            ("GLASS_EARTH_PARITY_MAX_USD", "0"),
            ("GLASS_EARTH_PARITY_HIGH_VALUE_MAX_USD", "0"),
        ):
            with self.subTest(name=name):
                self.set_env(GLASS_EARTH_PARITY="true", OPENROUTER_API_KEY="sk-or-synthetic-key")
                self.set_env(**{name: value})
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stop:
                        main.run(["--mode", "test_questions", "--dry-run"])
                self.assertIn("Stopped before forecasting", str(stop.exception))
                self.assertEqual(self.models.calls, [])
                self.assertEqual(self.metaculus.gets, [])
                self.set_env(**{name: ""})

    def test_a_run_with_parity_on_says_so_and_a_run_with_it_off_says_nothing(self):
        import main

        for value, shown in (("true", True), ("false", False)):
            self.set_env(GLASS_EARTH_PARITY=value, OPENROUTER_API_KEY="sk-or-synthetic-key")
            with contextlib.redirect_stdout(io.StringIO()) as console:
                main.run(["--mode", "test_questions", "--dry-run", "--max-questions", "1"])
            self.assertEqual("Parity: on (GLASS_EARTH_PARITY)" in console.getvalue(), shown)

    def test_the_tournament_workflow_passes_the_settings(self):
        workflow = (Path(parity.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml")
        text = workflow.read_text(encoding="utf-8")
        for name in (parity.PARITY_ENV, parity.MODEL_ENV, parity.MAX_USD_ENV, parity.HIGH_VALUE_MAX_USD_ENV,
                     "GLASS_EARTH_ASKNEWS", "GLASS_EARTH_ASKNEWS_USD_PER_CALL"):
            self.assertIn(f"{name}: ${{{{ vars.{name} }}}}", text)


class AggregationTests(OfflineTestCase):
    @staticmethod
    def options(*probabilities, names=None):
        names = names or OPTIONS
        return PredictedOptionList(
            predicted_options=[PredictedOption(option_name=n, probability=p) for n, p in zip(names, probabilities)]
        )

    def test_the_median_is_clipped_to_1_and_99_percent(self):
        self.assertEqual(parity.median_clipped([0.1, 0.2, 0.3, 0.4, 0.9]), 0.3)
        self.assertEqual(parity.median_clipped([0.2, 0.3, 0.4, 0.5]), 0.35)
        self.assertEqual(parity.median_clipped([0.001, 0.002, 0.003, 0.5, 0.6]), 0.01)
        self.assertEqual(parity.median_clipped([0.999, 0.998, 0.997]), 0.99)

    def test_a_draw_is_held_between_1_and_99_percent_and_any_other_forecast_keeps_todays_bounds(self):
        self.assertEqual(guard_binary(0.001), 0.02)
        self.assertEqual(guard_binary(0.999), 0.98)

        def a_draw():
            # Each draw runs in its own task, so in its own context.
            parity.start_draw()
            with self.assertRaises(ValueError):
                guard_binary(1.2)
            return guard_binary(0.001), guard_binary(0.999), guard_binary(0.4)

        self.assertEqual(contextvars.copy_context().run(a_draw), (0.01, 0.99, 0.4))
        # Outside the draw's context, today's bounds stand.
        self.assertEqual(guard_binary(0.001), 0.02)
        self.assertEqual(guard_binary(0.999), 0.98)

    def test_the_mean_of_the_vectors_is_renormalised_with_no_option_under_1_percent(self):
        mean = parity.mean_of_option_lists(
            [self.options(0.6, 0.4, 0.0), self.options(0.8, 0.2, 0.0), self.options(0.7, 0.3, 0.0)]
        )
        values = [option.probability for option in mean.predicted_options]
        self.assertAlmostEqual(sum(values), 1.0, places=9)
        self.assertAlmostEqual(values[2], 0.01, places=9)
        # The floor's 1% comes from the other two in proportion: 0.7 and 0.3 of 0.99.
        self.assertAlmostEqual(values[0], 0.693, places=9)
        self.assertAlmostEqual(values[1], 0.297, places=9)

    def test_the_mean_differs_from_todays_median(self):
        lists = [self.options(0.5, 0.3, 0.2), self.options(0.5, 0.3, 0.2), self.options(0.2, 0.3, 0.5)]
        mean = parity.mean_of_option_lists(lists)
        self.assertAlmostEqual(mean.predicted_options[0].probability, 0.4, places=9)

    def test_reading_7_with_more_than_50_options_the_guardrails_own_floor_stands(self):
        from guardrails import multiple_choice_floor

        names = [f"SYNTHETIC option {n}" for n in range(60)]
        vector = [0.03] * 30 + [0.1 / 30] * 30
        mean = parity.mean_of_option_lists([self.options(*vector, names=names)] * 3)
        low = min(option.probability for option in mean.predicted_options)
        # 60 options at 1% each would take 60% of the probability; the guardrail gives them half between them.
        self.assertAlmostEqual(multiple_choice_floor(60), 0.5 / 60, places=12)
        self.assertAlmostEqual(low, 0.5 / 60, places=9)
        self.assertAlmostEqual(sum(option.probability for option in mean.predicted_options), 1.0, places=9)

    def test_draws_with_different_options_are_refused(self):
        with self.assertRaises(ValueError):
            parity.mean_of_option_lists([self.options(0.5, 0.3, 0.2), self.options(0.5, 0.5, names=OPTIONS[:2])])


class DrawEngineTests(OfflineTestCase):
    """run_draws alone, with made-up draws on a virtual clock."""

    def run_engine(self, *, plan, fail=(), cap_refusal=(), cost="0.05", seconds=10.0, base="0.08"):
        booked = [Decimal(base)]
        state = {"running": 0, "most": 0, "made": []}
        loop = VirtualTimeLoop()

        async def make_draw(number):
            state["running"] += 1
            state["most"] = max(state["most"], state["running"])
            state["made"].append(number)
            try:
                await asyncio.sleep(seconds)
                booked[0] += Decimal(cost)
                if number in cap_refusal:
                    raise SpendCapReached("SYNTHETIC refusal")
                if number in fail:
                    raise ValueError("SYNTHETIC unreadable")
                return type("Draw", (), {"prediction_value": 0.3})()
            finally:
                state["running"] -= 1

        gate = parity.Gate(plan, lambda: booked[0])
        run = run_virtual(
            parity.run_draws(
                plan=plan, gate=gate, make_draw=make_draw,
                refusal_of=lambda error: "daily cap" if isinstance(error, SpendCapReached) else None, timer=loop.time,
            ),
            loop,
        )
        return run, state, booked[0]

    @staticmethod
    def plan(**overrides):
        values = dict(room=Decimal("9"), draw_worst=Decimal("0.22"), old_worst=Decimal("0.21"), max_usd=Decimal("0.80"))
        values.update(overrides)
        return parity.choose_plan(**values)

    def test_draws_start_only_as_the_limits_allow_on_worst_cases(self):
        # 0.08 booked: three worst cases of 0.22 fit under 0.80 at once, a fourth does not.
        run, state, _ = self.run_engine(plan=self.plan())
        self.assertEqual(state["most"], 3)
        self.assertEqual([draw.number for draw in run.read], [1, 2, 3, 4, 5])
        self.assertFalse(run.retried)

    def test_the_per_question_cap_stops_further_draws_and_those_made_are_kept(self):
        # Each draw books 0.21: after three, 0.71 is booked and a fourth worst case does not fit.
        run, state, booked = self.run_engine(plan=self.plan(), cost="0.21")
        self.assertEqual(state["made"], [1, 2, 3])
        self.assertEqual([draw.number for draw in run.read], [1, 2, 3])
        self.assertEqual([(d.number, d.outcome, d.error) for d in run.draws if d.outcome != "ok"],
                         [(4, "not started", "question cap"), (5, "not started", "question cap")])
        self.assertLessEqual(booked, Decimal("0.80"))
        self.assertEqual((run.limited, run.stands, run.retried), ("question cap", True, False))

    def test_reading_3_a_limit_that_stops_the_draws_makes_those_read_stand_even_one_or_two(self):
        # Under a cap of 0.60 two draws fit at once; each books 0.21, and a third worst case does not fit.
        run, state, booked = self.run_engine(plan=self.plan(max_usd=Decimal("0.60")), cost="0.21")
        self.assertEqual(state["made"], [1, 2])
        self.assertEqual((run.limited, len(run.read), run.stands, run.retried), ("question cap", 2, True, False))
        self.assertLessEqual(booked, Decimal("0.60"))
        # One read, one unreadable: the one read stands, and nothing is retried after a limit.
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("0.60")), cost="0.21", fail={2})
        self.assertEqual((state["made"], len(run.read), run.stands, run.retried), ([1, 2], 1, True, False))

    def test_reading_3_a_limit_with_no_draw_read_does_not_stand(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("0.60")), cost="0.21", fail={1, 2})
        self.assertEqual((state["made"], run.limited, run.read, run.stands), ([1, 2], "question cap", [], False))

    def test_without_a_limit_one_or_two_read_do_not_stand(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("5")), fail={1, 2, 3, 6})
        self.assertEqual(state["made"], [1, 2, 3, 4, 5, 6])
        self.assertEqual((run.limited, len(run.read), run.stands, run.retried), (None, 2, False, True))

    def test_reading_1_one_retry_is_one_round_of_only_the_missing_draws(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("5")), fail={1, 2, 3})
        # Two read of five: one more draw, not three and not five.
        self.assertEqual(state["made"], [1, 2, 3, 4, 5, 6])
        self.assertTrue(run.retried)
        self.assertEqual([draw.number for draw in run.read], [4, 5, 6])

    def test_there_is_only_one_retry_round(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("5")), fail=set(range(1, 20)))
        self.assertEqual(state["made"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(run.read, [])

    def test_three_read_of_five_needs_no_retry(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("5")), fail={2, 4})
        self.assertEqual(state["made"], [1, 2, 3, 4, 5])
        self.assertFalse(run.retried)
        self.assertEqual([draw.number for draw in run.read], [1, 3, 5])

    def test_a_refusal_by_the_daily_cap_ends_the_draws_and_is_never_retried(self):
        run, state, _ = self.run_engine(plan=self.plan(max_usd=Decimal("5")), cap_refusal={1, 2, 3, 4, 5})
        self.assertEqual(state["made"], [1, 2, 3, 4, 5])
        self.assertFalse(run.retried)
        self.assertEqual((run.read, run.limited, run.stands), ([], "daily cap", False))

    def test_the_plans_extra_stops_the_retry_round_before_the_draws_book_past_it(self):
        # Under a cap of US$5 a full plan holds 5 x 0.22 + 0.21 = 1.31 of the daily cap. Five draws book
        # 0.22 each and none is read: a retry draw would take parity's bookings to 1.32, past the 1.31 held.
        plan = self.plan(max_usd=Decimal("5"))
        self.assertEqual((plan.level, plan.extra_usd), (parity.LEVEL_FULL, Decimal("1.31")))
        run, state, booked = self.run_engine(plan=plan, fail=set(range(1, 20)), cost="0.22")
        self.assertEqual(state["made"], [1, 2, 3, 4, 5])
        self.assertEqual((run.limited, run.retried, run.stands), ("plan", True, False))
        self.assertEqual([(d.number, d.error) for d in run.draws if d.outcome == "not started"],
                         [(6, "plan"), (7, "plan"), (8, "plan")])
        self.assertLessEqual(booked - Decimal("0.08"), plan.extra_usd)

    def test_reading_2_the_per_question_cap_counts_the_research_too(self):
        plan = self.plan(max_usd=Decimal("0.50"))
        gate = parity.Gate(plan, lambda: Decimal("0.30"))
        # Nothing of parity is booked yet, and still a draw of 0.22 does not fit beside 0.30 of research.
        self.assertEqual(gate.refusal(Decimal("0.22")), "question cap")
        self.assertIsNone(parity.Gate(plan, lambda: Decimal("0.28")).refusal(Decimal("0.22")))

    def test_a_cancelled_question_cancels_its_draws(self):
        loop = VirtualTimeLoop()
        cancelled = []

        async def make_draw(number):
            try:
                await asyncio.sleep(1000)
            except asyncio.CancelledError:
                cancelled.append(number)
                raise

        async def scenario():
            plan = self.plan(max_usd=Decimal("5"))
            task = asyncio.ensure_future(
                parity.run_draws(plan=plan, gate=parity.Gate(plan, lambda: Decimal("0")), make_draw=make_draw,
                                 refusal_of=lambda error: None, timer=loop.time)
            )
            await asyncio.sleep(1)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        run_virtual(scenario(), loop)
        self.assertEqual(sorted(cancelled), [1, 2, 3, 4, 5])


class PlanTests(OfflineTestCase):
    def choose(self, room, **overrides):
        values = dict(room=Decimal(room), draw_worst=Decimal("0.20"), old_worst=Decimal("0.15"), max_usd=Decimal("5"))
        values.update(overrides)
        return parity.choose_plan(**values)

    def test_the_plan_drops_the_old_forecast_first_then_goes_to_three_draws_then_a_single_call(self):
        self.assertEqual(
            [(self.choose(room).level, self.choose(room).draws, self.choose(room).old_forecast)
             for room in ("1.15", "1.14", "1.00", "0.99", "0.60", "0.59", "0", "-3")],
            [
                (parity.LEVEL_FULL, 5, True),
                (parity.LEVEL_FIVE, 5, False),
                (parity.LEVEL_FIVE, 5, False),
                (parity.LEVEL_THREE, 3, False),
                (parity.LEVEL_THREE, 3, False),
                (parity.LEVEL_SINGLE, 0, False),
                (parity.LEVEL_SINGLE, 0, False),
                (parity.LEVEL_SINGLE, 0, False),
            ],
        )
        self.assertEqual(self.choose("0.59").extra_usd, Decimal("0"))

    def test_a_plan_never_holds_more_than_the_per_question_cap(self):
        plan = self.choose("0.80", max_usd=Decimal("0.80"))
        self.assertEqual((plan.level, plan.extra_usd), (parity.LEVEL_FULL, Decimal("0.80")))
        self.assertEqual(self.choose("0.79", max_usd=Decimal("0.80")).level, parity.LEVEL_THREE)

    def test_reading_5_questions_to_come_adds_those_open_now_to_the_busiest_day_minus_those_done(self):
        self.assertEqual(parity.questions_to_come(59, 40, 0), 99)
        self.assertEqual(parity.questions_to_come(5, 40, 10), 35)
        self.assertEqual(parity.questions_to_come(5, 40, 55), 5)
        self.assertEqual(parity.questions_to_come(0, 0, 0), 0)

    def test_the_single_call_price_is_the_7_day_mean_and_at_least_15_cents(self):
        write_history(history_lines("2026-12-20", 4, "0.30") + history_lines("2026-12-14", 4, "0.10", first_id=2000))
        self.assertEqual(parity.read_history([Path("forecasts/spend.jsonl")], TODAY).single_call_price_usd, Decimal("0.20"))
        Path("forecasts/spend.jsonl").unlink()
        write_history(history_lines("2026-12-20", 4, "0.10"))
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual((history.single_call_price_usd, history.priced_questions), (Decimal("0.15"), 4))

    def test_the_single_call_price_reads_what_the_cap_counted_before_what_was_paid(self):
        # A line whose two amounts differ is priced at cap_basis_usd, what the daily cap counted, the reading
        # that holds more back. The meter itself writes the two equal, or cost_usd "Unknown" for a failed call.
        write_history(history_lines("2026-12-20", 1, "0.10", cap_basis_usd="0.30"))
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual((history.single_call_price_usd, history.priced_questions), (Decimal("0.30"), 1))

    def test_a_question_forecast_by_the_fallback_forecaster_alone_counts_as_forecast_and_as_done(self):
        write_history(
            history_lines("2026-12-20", 1, "0.20", first_id=1000, purpose="forecaster_fallback")
            + history_lines("2026-12-20", 1, "0.20", first_id=1001)
            + history_lines(TODAY, 1, "0.20", first_id=1002, purpose="forecaster_fallback")
        )
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual(
            (history.busiest_day, history.priced_questions, history.done_today), (2, 2, frozenset({1002}))
        )

    def test_reading_6_the_days_are_complete_utc_days_before_today(self):
        write_history(
            history_lines("2026-12-13", 9, "0.90")  # 8 days before: counted for the busiest day, not for the price
            + history_lines("2026-12-06", 30, "0.90", first_id=3000)  # 15 days before: neither
            + history_lines("2026-12-20", 2, "0.20", first_id=4000)
            + history_lines(TODAY, 3, "0.90", first_id=5000)  # today: done today, neither price nor busiest
        )
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual(history.single_call_price_usd, Decimal("0.20"))
        self.assertEqual(history.busiest_day, 9)
        self.assertEqual(history.done_today, frozenset({5000, 5001, 5002}))

    def test_reading_6_the_busiest_day_is_read_back_to_the_14th_day_before_today(self):
        # 2026-12-07 is the 14th complete UTC day before 2026-12-21.
        write_history(history_lines("2026-12-07", 50) + history_lines("2026-12-20", 5, first_id=3000))
        self.assertEqual(parity.read_history([Path("forecasts/spend.jsonl")], TODAY).busiest_day, 50)

    def test_reading_6_todays_questions_count_as_done_and_never_as_the_busiest_day(self):
        write_history(history_lines("2026-12-20", 5) + history_lines(TODAY, 9, first_id=3000))
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual((history.busiest_day, len(history.done_today)), (5, 9))

    def test_the_price_counts_forecast_runs_only_and_leaves_the_draws_out_and_the_busiest_day_counts_every_run(self):
        write_history(
            history_lines("2026-12-20", 2, "0.20")
            + history_lines("2026-12-20", 2, "0.50", purpose=parity.FORECASTER_PURPOSE)  # the same two questions' draws
            + history_lines("2026-12-20", 5, "0.90", first_id=6000, dry_run=True)
            + history_lines("2026-12-20", 5, "0.90", first_id=7000, run_mode="test_questions")
            + history_lines("2026-12-20", 1, "0.01", first_id=8000, purpose="researcher")
            + [{"event": "question_skipped", "utc_day": "2026-12-20", "question_id": 9000}]
        )
        with Path("forecasts/spend.jsonl").open("a", encoding="utf-8") as out:
            out.write("not json\n")
        history = parity.read_history([Path("forecasts/spend.jsonl")], TODAY)
        self.assertEqual((history.single_call_price_usd, history.priced_questions), (Decimal("0.20"), 2))
        # Ruling 11: the test area's 5 count for the busiest day; the dry run's 5 do not.
        self.assertEqual(history.busiest_day, 7)

    def test_reading_9_no_history_gives_the_floor_and_no_busiest_day(self):
        history = parity.read_history([Path("forecasts/none.jsonl")], TODAY)
        self.assertEqual((history.single_call_price_usd, history.busiest_day, history.done_today),
                         (Decimal("0.15"), 0, frozenset()))


class DrawTests(ParityTestCase):
    def test_five_separate_calls_from_the_same_research_each_at_effort_high_and_16000_tokens(self):
        # Ruling 4 of 21 Dec 2026: only the draws change. Today's single forecast keeps its 10,000
        # tokens and asks for no reasoning effort.
        bot = self.parity_bot()
        [report] = self.forecast(bot, [binary(1)])
        self.assertFalse(isinstance(report, BaseException))
        draws = self.fakes.of("draw")
        self.assertEqual(len(draws), 5)
        self.assertEqual(len(self.fakes.of("research")), 1)
        for draw in draws:
            self.assertEqual(draw["model"], OPUS)
            self.assertEqual(draw["kwargs"]["extra_body"], DRAW_EFFORT)
            self.assertEqual(draw["kwargs"]["max_tokens"], 16000)
        # One research text: every draw, and today's single forecast, reads the same prompt.
        [old] = self.fakes.of("forecast")
        self.assertEqual({draw["prompt"] for draw in draws}, {old["prompt"]})
        self.assertNotIn("extra_body", old["kwargs"])
        self.assertEqual(old["kwargs"]["max_tokens"], 10000)

    def test_the_model_setting_changes_the_draws_model_and_not_todays_forecast(self):
        bot = self.parity_bot(model="anthropic/claude-fable-5.2", max_usd="5.00")
        self.forecast(bot, [binary(1)])
        self.assertEqual({draw["model"] for draw in self.fakes.of("draw")}, {"openrouter/anthropic/claude-fable-5.2"})
        self.assertEqual([old["model"] for old in self.fakes.of("forecast")], [OPUS])

    def test_binary_posts_the_median_of_the_five_draws(self):
        self.fakes.draw_answers = {1: yes(10), 2: yes(90), 3: yes(40), 4: yes(20), 5: yes(30)}
        bot = self.parity_bot()
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.3)

    def test_binary_median_is_clipped_to_1_and_99_percent_not_todays_2_and_98(self):
        self.fakes.draw_answers = {n: yes(0.2) for n in range(1, 6)}
        [low] = self.forecast(self.parity_bot(), [binary(1)])
        self.assertEqual(low.prediction, 0.01)
        self.fakes.draw_answers = {n: yes(99.9) for n in range(6, 11)}
        [high] = self.forecast(self.parity_bot(), [binary(2)])
        self.assertEqual(high.prediction, 0.99)

    def test_multiple_choice_posts_the_mean_of_the_five_vectors(self):
        self.fakes.draw_answers = {
            1: shares(50, 30, 20), 2: shares(60, 30, 10), 3: shares(40, 40, 20), 4: shares(70, 20, 10), 5: shares(30, 30, 40),
        }
        [report] = self.forecast(self.parity_bot(), [choice(1)])
        values = [option.probability for option in report.prediction.predicted_options]
        for value, expected in zip(values, (0.5, 0.3, 0.2)):
            self.assertAlmostEqual(value, expected, places=9)
        self.assertEqual([option.option_name for option in report.prediction.predicted_options], OPTIONS)

    def test_multiple_choice_mean_has_no_option_under_1_percent(self):
        self.fakes.draw_answers = {n: shares(99.6, 0.3, 0.1) for n in range(1, 6)}
        [report] = self.forecast(self.parity_bot(), [choice(1)])
        values = [option.probability for option in report.prediction.predicted_options]
        self.assertAlmostEqual(sum(values), 1.0, places=9)
        self.assertGreaterEqual(min(values), 0.01 - 1e-12)

    def test_a_draw_that_fails_to_parse_is_dropped_and_the_rest_are_aggregated(self):
        self.fakes.draw_answers = {1: yes(10), 2: UNREADABLE, 3: yes(20), 4: yes(30), 5: yes(40)}
        [report] = self.forecast(self.parity_bot(), [binary(1)])
        self.assertEqual(report.prediction, 0.25)
        self.assertEqual(len(self.fakes.of("draw")), 5)
        note = self.notes()[90001]
        self.assertEqual((note["draws_read"], note["retried"]), (4, False))
        self.assertEqual([d["outcome"] for d in note["draws"]], ["ok", "failed", "ok", "ok", "ok"])

    def test_a_draw_whose_call_fails_is_dropped_too(self):
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: RuntimeError("SYNTHETIC outage"), 4: yes(30), 5: yes(40)}
        [report] = self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(report.prediction, 0.25)
        self.assertEqual(len(self.fakes.of("draw")), 5)

    def test_three_of_five_parsed_is_enough_to_aggregate(self):
        self.fakes.draw_answers = {1: UNREADABLE, 2: yes(20), 3: UNREADABLE, 4: yes(30), 5: yes(70)}
        [report] = self.forecast(self.parity_bot(), [binary(1)])
        self.assertEqual(report.prediction, 0.3)
        self.assertEqual(len(self.fakes.of("draw")), 5)
        self.assertEqual(self.fakes.of("forecast")[0]["model"], OPUS)  # the unposted single forecast only

    def test_two_of_five_gets_one_retry_round_of_the_one_missing_draw(self):
        self.fakes.draw_answers = {1: UNREADABLE, 2: yes(20), 3: UNREADABLE, 4: UNREADABLE, 5: yes(70), 6: yes(30)}
        [report] = self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(report.prediction, 0.3)
        self.assertEqual(len(self.fakes.of("draw")), 6)
        self.assertTrue(self.notes()[90001]["retried"])

    def test_fewer_than_three_after_the_retry_falls_back_to_todays_single_call_and_never_skips(self):
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 20)}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertFalse(isinstance(report, BaseException))
        self.assertEqual(report.prediction, 0.64)
        self.assertEqual(len(self.fakes.of("draw")), 8)  # five, then the three missing
        self.assertEqual(len(self.fakes.of("forecast")), 1)
        note = self.notes()[90001]
        self.assertEqual(note["posted"], {"source": "single call", "forecast": {"probability_yes": 0.64}})
        self.assertEqual(note["old"], {"made": False, "why": "the posted forecast is today's single call"})
        # The single call is booked as today's: forecaster and parser.
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertEqual(bot.meter.skips, [])

    def test_the_fall_back_is_todays_single_call_with_todays_bounds(self):
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 20)}
        self.fakes.single_answer = yes(0.5)
        [report] = self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(report.prediction, 0.02)

    def test_the_fall_back_is_described_by_todays_rule_and_not_paritys(self):
        self.fakes.draw_answers = {n: UNREADABLE for n in range(1, 20)}
        self.fakes.single_answer = yes(64)
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        [line] = self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        self.assertEqual(line["parity"]["posted"]["source"], "single call")
        self.assertEqual(line["combined_by"], "1 forecast from anthropic/claude-opus-5.5, held between 2% and 98%.")

    def test_a_three_draw_plan_makes_three_draws_and_posts_their_median(self):
        import main

        question = binary(1)
        worst = self.parity_bot(max_usd="5.00")._worst_case_question_cost(question, main.DEFAULT_FORECASTER)
        # Room above the reserve for three draws at their worst case (1.16) and not for five (1.93).
        bot = self.parity_bot(max_usd="5.00", cap=str(worst + Decimal("1.50")))
        self.fakes.draw_answers = {1: yes(10), 2: yes(50), 3: yes(30)}
        self.fakes.single_answer = yes(64)
        [report] = self.forecast(bot, [question])
        note = self.notes()[90001]
        self.assertEqual((note["level"], note["plan"]["draws"], note["draws_read"]), (parity.LEVEL_THREE, 3, 3))
        self.assertEqual(len(self.fakes.of("draw")), 3)
        self.assertEqual(report.prediction, 0.3)
        self.assertEqual(note["posted"], {"source": "draws", "forecast": {"probability_yes": 0.3}})
        self.assertEqual(note["old"], {"made": False, "why": "dropped by the plan"})
        self.assertEqual(self.fakes.of("forecast"), [])

    def test_a_three_draw_plan_gets_its_one_retry_round_and_posts_the_median_of_three(self):
        # U3: the rule's one retry holds for a three-draw plan too. Draw 2 cannot be read, so draw 4 is
        # made, and the median of the three read is posted, not today's single call after three paid draws.
        import main

        question = binary(1)
        worst = self.parity_bot(max_usd="5.00")._worst_case_question_cost(question, main.DEFAULT_FORECASTER)
        bot = self.parity_bot(max_usd="5.00", cap=str(worst + Decimal("1.50")))
        self.fakes.draw_answers = {1: yes(10), 2: UNREADABLE, 3: yes(30), 4: yes(50)}
        self.fakes.single_answer = yes(64)
        [report] = self.forecast(bot, [question])
        note = self.notes()[90001]
        self.assertEqual((note["level"], note["retried"], note["draws_read"]), (parity.LEVEL_THREE, True, 3))
        self.assertEqual([d["outcome"] for d in note["draws"]], ["ok", "failed", "ok", "ok"])
        self.assertEqual(len(self.fakes.of("draw")), 4)
        self.assertEqual(note["posted"], {"source": "draws", "forecast": {"probability_yes": 0.3}})
        self.assertEqual(report.prediction, 0.3)
        self.assertEqual(self.fakes.of("forecast"), [])


class SwitchPointTests(ParityTestCase):
    def test_numeric_and_discrete_keep_todays_path_with_parity_on(self):
        import main

        page = load_fixture("synthetic_group_posts.json")
        for post in page["results"]:
            post["projects"]["tournament"][0]["slug"] = "bot-testing-area"
        self.metaculus.posts_page = page
        self.set_env(GLASS_EARTH_PARITY="true", OPENROUTER_API_KEY="sk-or-synthetic-key", GLASS_EARTH_SIDE_ALLOWANCE_USD="4.00")
        with contextlib.redirect_stdout(io.StringIO()):
            reports = main.run(["--mode", "test_questions", "--dry-run", "--daily-cap-usd", "9.00"])
        self.assertTrue(reports)
        self.assertEqual(self.fakes.of("draw"), [])
        lines = self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        self.assertEqual({line["type"] for line in lines}, {"numeric", "discrete"})
        self.assertTrue(all("parity" not in line for line in lines))
        purposes = {line["purpose"] for line in self.read_jsonl("forecasts/dry_run/spend.jsonl")}
        self.assertEqual(purposes & {parity.FORECASTER_PURPOSE, parity.OLD_FORECAST_PURPOSE}, set())

    def test_the_switch_point_names_binary_and_multiple_choice_only(self):
        self.assertTrue(parity.takes_parity(binary(1)))
        self.assertTrue(parity.takes_parity(choice(1)))
        numeric = NumericQuestion(
            question_text="SYNTHETIC: How many?", id_of_post=1, id_of_question=2, page_url="https://www.metaculus.com/questions/1/",
            upper_bound=10, lower_bound=0, open_upper_bound=False, open_lower_bound=False,
        )
        self.assertFalse(parity.takes_parity(numeric))

    def test_reading_8_the_cheaper_path_keeps_todays_single_call(self):
        bot = self.parity_bot()
        question = binary(1)
        route = bot._route_for(question)
        plan = bot._parity_plan_for(question, route, Decimal("0.30"), True, 0)
        self.assertEqual((plan.level, plan.draws, plan.extra_usd), (parity.LEVEL_SINGLE, 0, Decimal("0")))

    def test_the_unposted_forecasts_worst_case_is_priced_at_its_own_model_not_the_parity_model(self):
        import main

        bot = self.parity_bot(model="anthropic/claude-fable-5.2")
        question = binary(1)
        route = bot._route_for(question)
        plan = bot._parity_plan_for(question, route, Decimal("0.30"), False, 0)
        own = route.model or main.DEFAULT_FORECASTER
        self.assertNotEqual(own, bot.parity.model)
        self.assertEqual(plan.old_worst_usd, bot._forecast_worst(question, own, main.FORECASTER_MAX_TOKENS))
        self.assertEqual(plan.draw_worst_usd, bot._forecast_worst(question, bot.parity.model, main.PARITY_DRAW_MAX_TOKENS))
        # fable-5.2 is listed at twice opus-5.5's price, so the draws' worst case is the dearer one.
        self.assertLess(plan.old_worst_usd, plan.draw_worst_usd)

    def test_with_the_switch_off_no_plan_is_made_and_no_draw_model_is_built(self):
        bot = self.parity_bot(on=False)
        question = binary(1)
        self.assertIsNone(bot._parity_plan_for(question, bot._route_for(question), Decimal("0.30"), False, 0))
        self.assertIsNone(bot._parity_llm)
        self.forecast(bot, [question])
        self.assertEqual(self.fakes.of("draw"), [])
        self.assertEqual(self.notes(), {})


class PairedRecordTests(ParityTestCase):
    def run_binary(self, publish=True):
        self.fakes.draw_answers = {1: yes(10), 2: yes(90), 3: yes(40), 4: yes(20), 5: yes(30)}
        self.fakes.single_answer = yes(55)
        self.fakes.seconds = {"draw": 40.0, "forecast": 25.0}
        self.fakes.costs = {"research": "0.08", "draw": "0.04", "forecast": "0.039", "parser": "0.0002", "summary": "0.0003"}
        bot = self.parity_bot(publish=publish)
        return bot, self.forecast(bot, [binary(1)])

    def test_the_sealed_record_holds_the_five_draws_the_posted_forecast_the_old_forecast_costs_and_times(self):
        bot, [report] = self.run_binary()
        [record] = self.sealed_records()
        note = record["parity"]
        self.assertEqual(record["final_forecast"], {"probability_yes": 0.3})
        self.assertEqual((note["version"], note["level"], note["model"], note["effort"]),
                         (2, "five_and_old", "anthropic/claude-opus-5.5", "high"))
        self.assertEqual([d["forecast"]["probability_yes"] for d in note["draws"]], [0.1, 0.9, 0.4, 0.2, 0.3])
        self.assertEqual([d["n"] for d in note["draws"]], [1, 2, 3, 4, 5])
        self.assertTrue(all(d["seconds"] == 40.0 for d in note["draws"]))
        # (c) A draw's worst case is about 39 cents at its 16,000 tokens: beside 8 cents of research,
        # one fits under the 80 cent cap at a time. Before draw 4 the cap must also have room for the old
        # forecast (26 cents at worst): it is made there, in 25 seconds, and draws 4 and 5 follow
        # (ruling 6 of 21 Dec 2026).
        self.assertEqual(note["plan"]["draw_worst_case_usd"], "0.3851404")
        self.assertEqual(note["plan"]["old_worst_case_usd"], "0.2603404")
        self.assertEqual([d["started_s"] for d in note["draws"]], [0.0, 40.0, 80.0, 145.0, 185.0])
        self.assertEqual((note["old"]["before_draw"], note["kept_for_old_usd"]), (4, None))
        self.assertEqual((note["draws_read"], note["retried"], note["stopped_by"]), (5, False, None))
        self.assertEqual(note["posted"], {"source": "draws", "forecast": {"probability_yes": 0.3}})
        self.assertEqual(note["old"]["made"], True)
        self.assertEqual(note["old"]["forecast"], {"probability_yes": 0.55})
        self.assertEqual((note["old"]["model"], note["old"]["tries"], note["old"]["seconds"]),
                         ("anthropic/claude-opus-5.5", 1, 25.0))
        self.assertEqual(note["seconds"], 225.0)
        self.assertEqual(note["cost_usd"], {"before_the_draws": "0.0803", "parity_forecaster": "0.2020", "parity_old_shadow": "0.0394"})
        self.assertEqual(Decimal(record["cost_usd"]), Decimal("0.3217"))
        self.assertEqual(note["plan"]["question_cap_usd"], "0.80")
        self.assertEqual(record["forecaster_model"], "anthropic/claude-opus-5.5")
        self.assertEqual(len(record["model_forecasts"]), 5)
        self.assertIn("the median of 5 of 5 forecasts from anthropic/claude-opus-5.5 at reasoning effort high", record["combined_by"])
        self.assertIn("held between 1% and 99%", record["combined_by"])

    def test_the_old_forecast_is_never_posted(self):
        self.run_binary()
        self.assertEqual(self.metaculus.forecasts(), [{"question": 90001, "probability_yes": 0.3, "source": "api"}])
        [comment] = self.metaculus.comments()
        self.assertIn("*Final Prediction*: 30.0%", comment["text"])
        for old in ("55%", "55.0%", "0.55"):
            self.assertNotIn(old, comment["text"])

    def test_a_dry_run_writes_the_same_note_unsealed(self):
        self.run_binary(publish=False)
        note = self.notes()[90001]
        self.assertEqual(note["old"]["forecast"], {"probability_yes": 0.55})
        self.assertEqual(self.metaculus.posts, [])

    def test_the_note_holds_no_question_text_and_no_option_names(self):
        self.fakes.draw_answers = {n: shares(50, 30, 20) for n in range(1, 6)}
        # Today's single forecast, kept unposted: the same shares as the draws, in another order.
        self.fakes.single_answer = shares(20, 30, 50)
        bot = self.parity_bot(publish=True)
        question = choice(1)
        self.forecast(bot, [question])
        [record] = self.sealed_records()
        text = json.dumps(record["parity"])
        for words in [question.question_text, *OPTIONS, "SYNTHETIC"]:
            self.assertNotIn(words, text)
        self.assertEqual(record["parity"]["draws"][0]["forecast"], {"probabilities": [0.5, 0.3, 0.2]})
        # The unposted single forecast's own shares, in the question's option order.
        self.assertEqual(record["parity"]["old"]["forecast"], {"probabilities": [0.2, 0.3, 0.5]})
        self.assertEqual(len(record["parity"]["posted"]["forecast"]["probabilities"]), 3)

    def test_a_dropped_draw_is_named_in_the_record_as_without_a_forecast(self):
        self.fakes.draw_answers = {1: yes(10), 2: UNREADABLE, 3: yes(20), 4: yes(30), 5: yes(40)}
        bot = self.parity_bot(publish=True)
        self.forecast(bot, [binary(1)])
        [record] = self.sealed_records()
        self.assertEqual(record["models_without_forecast"], ["anthropic/claude-opus-5.5 (parity draw 2)"])
        self.assertEqual([entry["model"] for entry in record["model_forecasts"]],
                         [f"anthropic/claude-opus-5.5 (parity draw {n})" for n in (1, 3, 4, 5)])
        self.assertIn("the median of 4 of 5 forecasts", record["combined_by"])

    def test_draws_a_limit_left_unstarted_are_not_named_as_without_a_forecast(self):
        # The per-question cap stops the draws after three, all read. Draws 4 and 5 were never asked,
        # so no model failed to give a forecast.
        self.fakes.costs = {"research": "0.08", "draw": "0.16"}
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(60)}
        bot = self.parity_bot(publish=True)
        self.forecast(bot, [binary(1)])
        [record] = self.sealed_records()
        self.assertEqual([d["outcome"] for d in record["parity"]["draws"]], ["ok", "ok", "ok", "not started", "not started"])
        self.assertEqual(record["models_without_forecast"], [])

    def test_a_draw_whose_call_raises_is_noted_by_its_error_type_only(self):
        self.fakes.draw_answers = {1: yes(10), 2: RuntimeError("SYNTHETIC model words"), 3: yes(20), 4: yes(30), 5: yes(40)}
        bot = self.parity_bot(publish=True, max_usd="5.00")
        self.forecast(bot, [binary(1)])
        [record] = self.sealed_records()
        draws = {draw["n"]: draw for draw in record["parity"]["draws"]}
        self.assertEqual((draws[2]["outcome"], draws[2]["error"]), ("failed", "RuntimeError"))
        self.assertNotIn("SYNTHETIC model words", json.dumps(record))

    def test_the_old_forecast_that_fails_is_recorded_and_never_fails_the_question(self):
        self.fakes.single_answer = UNREADABLE
        bot = self.parity_bot(publish=True, max_usd="5.00")
        [report] = self.forecast(bot, [binary(1)])
        self.assertFalse(isinstance(report, BaseException))
        [record] = self.sealed_records()
        old = record["parity"]["old"]
        self.assertEqual((old["made"], old["tries"]), (False, 3))  # today's two tries, then the fallback forecaster
        self.assertTrue(old["why"].startswith("failed ("))
        self.assertEqual(bot.alerts.counts().get("retry_used", 0), 0)

    def test_a_meter_refusal_of_the_unposted_forecast_ends_its_tries(self):
        # The daily cap or the meter's rest refuses the unposted single forecast: no later try (today's
        # second try, the fallback forecaster) is asked for a forecast that is never posted.
        from spend import ModelRested

        for make, name in (
            (lambda: SpendCapReached("SYNTHETIC refusal"), "daily cap"),
            (lambda: ModelRested("SYNTHETIC rest"), "model rest"),
        ):
            with self.subTest(limit=name):
                self.tearDown()
                self.setUp()
                bot = self.parity_bot(max_usd="5.00")
                real = bot.meter._ensure_affordable

                def refusing(amount, model, purpose, _real=real, _make=make):
                    if purpose == parity.OLD_FORECAST_PURPOSE:
                        raise _make()
                    return _real(amount, model, purpose)

                bot.meter._ensure_affordable = refusing
                [report] = self.forecast(bot, [binary(1)])
                self.assertFalse(isinstance(report, BaseException))
                note = self.notes()[90001]
                self.assertEqual(note["old"], {"made": False, "why": name, "tries": 1})
                self.assertEqual(note["posted"]["source"], "draws")
                self.assertEqual(self.calls_by_purpose()[parity.OLD_FORECAST_PURPOSE], 0)


class CostTests(ParityTestCase):
    def test_every_call_is_booked_under_parity_forecaster_or_parity_old_shadow(self):
        # (rule) The two names the spend log books parity's calls under.
        self.assertEqual((parity.FORECASTER_PURPOSE, parity.OLD_FORECAST_PURPOSE), ("parity_forecaster", "parity_old_shadow"))
        bot = self.parity_bot()
        self.forecast(bot, [binary(1)])
        self.assertEqual(
            self.calls_by_purpose(),
            Counter({"researcher": 1, "summarizer": 1, parity.FORECASTER_PURPOSE: 15, parity.OLD_FORECAST_PURPOSE: 3}),
        )
        models = Counter((line["purpose"], line["model"]) for line in self.spend())
        # Reading 4: a draw's parsing calls are booked under parity_forecaster too.
        self.assertEqual(models[(parity.FORECASTER_PURPOSE, "anthropic/claude-opus-5.5")], 5)
        self.assertEqual(models[(parity.FORECASTER_PURPOSE, "openai/gpt-6-luna")], 10)
        self.assertEqual(models[(parity.OLD_FORECAST_PURPOSE, "anthropic/claude-opus-5.5")], 1)
        self.assertEqual(models[(parity.OLD_FORECAST_PURPOSE, "openai/gpt-6-luna")], 2)

    def test_the_daily_cap_counts_every_parity_call(self):
        self.fakes.costs = {"research": "0.08", "draw": "0.04", "forecast": "0.039", "parser": "0.0002", "summary": "0.0003"}
        bot = self.parity_bot()
        self.forecast(bot, [binary(1)])
        lines = self.spend()
        self.assertEqual(bot.meter.spent_today, self.total(lines))
        self.assertEqual(self.total(lines, purpose=parity.FORECASTER_PURPOSE), Decimal("0.202"))
        self.assertEqual(self.total(lines, purpose=parity.OLD_FORECAST_PURPOSE), Decimal("0.0394"))
        self.assertEqual(bot.meter.spent_today, Decimal("0.3217"))

    def test_a_question_holds_its_plan_of_the_daily_cap_while_it_runs(self):
        held = []
        bot = self.parity_bot(at_once=8)
        real = self.fakes.inner

        async def watching(messages, **kwargs):
            held.append(bot.meter.committed)
            return await real(messages, **kwargs)

        self.fakes.inner = watching
        self.forecast(bot, [binary(1)])
        # The question's worst case on today's path plus the plan's 80 cents.
        self.assertGreaterEqual(max(held), Decimal("0.80"))
        self.assertEqual(bot.meter.committed, bot.meter.spent_today)

    def test_the_per_question_cap_stops_further_draws_and_aggregates_those_made(self):
        # Beside 0.08 of research, three draws at 0.16 book 0.56: a fourth at its worst case (0.39) would pass 0.80.
        self.fakes.costs = {"research": "0.08", "draw": "0.16"}
        self.fakes.draw_answers = {1: yes(10), 2: yes(20), 3: yes(60)}
        bot = self.parity_bot()
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.2)
        self.assertEqual(len(self.fakes.of("draw")), 3)
        note = self.notes()[90001]
        self.assertEqual([(d["n"], d["outcome"], d.get("error")) for d in note["draws"][3:]],
                         [(4, "not started", "question cap"), (5, "not started", "question cap")])
        # The old forecast has no room either: 0.56 booked and 0.26 at its worst pass 0.80.
        self.assertEqual(note["old"], {"made": False, "why": "question cap", "tries": 0})
        self.assertEqual(self.fakes.of("forecast"), [])
        self.assertEqual((note["stopped_by"], note["retried"]), ("question cap", False))
        self.assertLessEqual(bot.meter.question_cost(90001).cap_basis, Decimal("0.80"))

    def test_the_old_forecast_starts_only_if_its_worst_case_fits_under_the_per_question_cap(self):
        # Three draws are read beside 0.0803 of research and summary, and the cap stops the fourth. The old
        # forecast's worst case is 0.2603: it fits under 0.80 beside 0.5309 booked, and not beside 0.5609.
        for draw, booked, made in (("0.15", "0.5315", True), ("0.16", "0.5615", False)):
            with self.subTest(draw=draw):
                self.tearDown()
                self.setUp()
                self.fakes.costs = {"research": "0.08", "summary": "0.0003", "draw": draw, "parser": "0.0002", "forecast": "0.04"}
                bot = self.parity_bot()
                [report] = self.forecast(bot, [binary(1)])
                self.assertFalse(isinstance(report, BaseException))
                note = self.notes()[90001]
                self.assertEqual((note["level"], note["draws_read"], note["stopped_by"]), (parity.LEVEL_FULL, 3, "question cap"))
                self.assertEqual(note["plan"]["old_worst_case_usd"], "0.2603404")
                self.assertEqual(Decimal(note["cost_usd"]["before_the_draws"]) + Decimal(note["cost_usd"]["parity_forecaster"]), Decimal(booked))
                self.assertEqual(note["old"]["made"], made)
                self.assertEqual(len(self.fakes.of("forecast")), 1 if made else 0)
                if not made:
                    self.assertEqual(note["old"], {"made": False, "why": "question cap", "tries": 0})

    def test_the_plans_extra_is_held_of_the_cap_and_adds_nothing_to_how_far_past_the_cap_a_question_may_go(self):
        holds = {}
        for on in (False, True):
            self.tearDown()
            self.setUp()
            bot = self.parity_bot(on=on)
            seen = []
            real = self.fakes.inner

            async def watching(messages, _bot=bot, _seen=seen, _real=real, **kwargs):
                _seen.extend((h.reservation, h.allowance, h.worst_case) for h in _bot.meter._holds.values())
                return await _real(messages, **kwargs)

            self.fakes.inner = watching
            self.forecast(bot, [binary(1)])
            holds[on] = set(seen)
        [(off_reservation, off_allowance, off_worst)] = holds[False]
        [(on_reservation, on_allowance, on_worst)] = holds[True]
        self.assertEqual(self.notes()[90001]["plan"]["extra_usd"], "0.80")
        # The question holds the plan's 80 cents more of the cap, and may go no further past it than today.
        self.assertEqual((on_reservation - off_reservation, on_worst - off_worst), (Decimal("0.80"), Decimal("0.80")))
        self.assertEqual(on_allowance, off_allowance)

    def test_reading_3_when_the_cap_stops_the_draws_those_already_read_are_aggregated_even_one_or_two(self):
        self.fakes.costs = {"research": "0.08", "draw": "0.21"}
        self.fakes.draw_answers = {1: yes(64)}
        bot = self.parity_bot(max_usd="0.50")
        [report] = self.forecast(bot, [binary(1)])
        # One draw fits under 50 cents; it is the forecast, and no single call is paid for on top.
        self.assertEqual(report.prediction, 0.64)
        self.assertEqual(len(self.fakes.of("draw")), 1)
        self.assertEqual(self.fakes.of("forecast"), [])
        note = self.notes()[90001]
        self.assertEqual((note["draws_read"], note["stopped_by"], note["posted"]["source"]), (1, "question cap", "draws"))
        self.assertEqual(self.calls_by_purpose()["forecaster"], 0)
        [line] = self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        self.assertIn("the median of 1 of 1 forecasts", line["combined_by"])
        self.assertLessEqual(bot.meter.question_cost(90001).cap_basis, Decimal("0.50"))

    def test_reading_3_a_cap_that_stops_the_draws_with_none_read_gives_todays_single_call(self):
        self.fakes.costs = {"research": "0.08", "draw": "0.21"}
        self.fakes.draw_answers = {1: UNREADABLE}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(max_usd="0.50")
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        self.assertEqual(len(self.fakes.of("draw")), 1)
        note = self.notes()[90001]
        self.assertEqual((note["draws_read"], note["stopped_by"], note["posted"]["source"]), (0, "question cap", "single call"))
        self.assertEqual(self.calls_by_purpose()["forecaster"], 1)
        self.assertEqual(bot.meter.skips, [])

    def test_reading_10_the_fall_back_single_call_is_made_even_at_the_per_question_cap(self):
        self.fakes.costs = {"research": "0.08", "draw": "0.21", "forecast": "0.25"}
        self.fakes.draw_answers = {1: UNREADABLE}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot(max_usd="0.50")
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        # 0.08 + 0.21 + 0.25: past the 50 cent cap by the single call, which is never skipped.
        self.assertGreater(bot.meter.question_cost(90001).cap_basis, Decimal("0.50"))
        self.assertEqual(bot.meter.skips, [])

    def test_a_refusal_by_the_meter_ends_the_draws_and_those_read_are_aggregated(self):
        from spend import ModelRested

        for refusal, name in ((SpendCapReached("SYNTHETIC refusal"), "daily cap"), (ModelRested("SYNTHETIC rest"), "model rest")):
            with self.subTest(limit=name):
                self.tearDown()
                self.setUp()
                # Beside 8 cents of research the draws run one at a time: the first is read, the second is refused.
                self.fakes.costs = {"research": "0.08"}
                self.fakes.draw_answers = {1: yes(64), 2: refusal}
                bot = self.parity_bot()
                [report] = self.forecast(bot, [binary(1)])
                self.assertEqual(report.prediction, 0.64)
                self.assertEqual(len(self.fakes.of("draw")), 2)
                note = self.notes()[90001]
                self.assertEqual((note["stopped_by"], note["retried"], note["draws_read"]), (name, False, 1))
                self.assertEqual(note["old"], {"made": False, "why": name, "tries": 0})
                self.assertEqual(self.fakes.of("forecast"), [])

    def test_a_draw_makes_one_try_with_the_connection_retry_on_so_the_per_question_cap_holds(self):
        # D2: a dropped connection fails the draw, which is dropped; it is never tried again within the draw.
        self.set_env(GLASS_EARTH_CONNECTION_RETRY="true")
        self.fakes.costs = {"research": "0.08", "summary": "0.0003"}
        self.fakes.draw_answers = {n: ConnectionError("SYNTHETIC: the connection dropped") for n in range(1, 40)}
        self.fakes.single_answer = yes(64)
        bot = self.parity_bot()
        self.assertTrue(bot.connection_retry)
        [report] = self.forecast(bot, [binary(1)])
        self.assertEqual(report.prediction, 0.64)
        note = self.notes()[90001]
        made = [draw for draw in note["draws"] if draw["outcome"] != "not started"]
        draw_lines = [line for line in self.spend() if line.get("purpose") == parity.FORECASTER_PURPOSE]
        self.assertEqual(len(draw_lines), len(made))
        self.assertTrue(all(line["outcome"] == "failed (ConnectionError)" for line in draw_lines))
        drawn = Decimal(note["cost_usd"][parity.FORECASTER_PURPOSE])
        self.assertLessEqual(drawn, Decimal(note["plan"]["extra_usd"]))
        self.assertLessEqual(Decimal(note["cost_usd"]["before_the_draws"]) + drawn, Decimal("0.80"))
        self.assertEqual(note["posted"]["source"], "single call")

    def test_a_failed_draw_books_its_worst_case_like_any_failed_call(self):
        self.fakes.draw_answers = {1: RuntimeError("SYNTHETIC outage")}
        bot = self.parity_bot(max_usd="5.00")
        self.forecast(bot, [binary(1)])
        failed = [line for line in self.spend() if str(line.get("outcome", "")).startswith("failed")]
        self.assertEqual([(line["purpose"], line["cap_basis_usd"] == line["worst_case_usd"]) for line in failed],
                         [(parity.FORECASTER_PURPOSE, True)])


class ReserveTests(ParityTestCase):
    def levels(self, bot, questions):
        self.forecast(bot, questions)
        notes = self.notes()
        return [notes[q.id_of_question]["level"] for q in questions]

    def test_draws_are_paid_only_from_what_is_left_above_the_reserve(self):
        # The busiest of the last 14 days had 40 questions: 40 x 0.15 = 6.00 is held back.
        write_history(history_lines("2026-12-20", 40))
        self.assertEqual(self.levels(self.parity_bot(cap="6.50"), [binary(1)]), ["single"])
        self.assertEqual(self.fakes.of("draw"), [])
        note = self.notes()[90001]
        self.assertEqual((note["plan"]["questions_to_come"], note["plan"]["reserve_usd"], note["plan"]["single_call_price_usd"]),
                         (40, "6.00", "0.15"))
        self.assertEqual(note["why"], "the reserve left no room for extra draws")
        # A question at the single level is today's question: its calls and their purposes.
        self.assertEqual(self.calls_by_purpose(), Counter({"researcher": 1, "summarizer": 1, "forecaster": 1, "parser": 2}))

    def test_with_room_above_the_reserve_the_question_gets_five_draws_and_the_old_forecast(self):
        write_history(history_lines("2026-12-20", 40))
        self.assertEqual(self.levels(self.parity_bot(cap="8.00"), [binary(1)]), ["five_and_old"])

    def test_the_reserve_counts_the_questions_waiting_in_the_batch(self):
        bot = self.parity_bot(cap="50.00")
        self.forecast(bot, [binary(n) for n in range(1, 5)])
        notes = self.notes()
        self.assertEqual([notes[90000 + n]["plan"]["questions_to_come"] for n in range(1, 5)], [3, 2, 1, 0])

    def test_questions_done_today_come_off_the_busiest_day(self):
        write_history(history_lines("2026-12-20", 10) + history_lines(TODAY, 4, first_id=3000))
        bot = self.parity_bot(cap="50.00")
        self.forecast(bot, [binary(1), binary(2)])
        notes = self.notes()
        # 10 on the busiest day, 4 done before this run: 1 waiting + 6, then 0 waiting + 5.
        self.assertEqual([notes[90001]["plan"]["questions_to_come"], notes[90002]["plan"]["questions_to_come"]], [7, 5])

    def test_a_question_forecast_earlier_today_is_not_counted_as_done_before_itself(self):
        # Busiest day 10. Today's log has this question (90001) and three others: 0 waiting + (10 - 3).
        write_history(
            history_lines("2026-12-20", 10)
            + history_lines(TODAY, 1, first_id=90001)
            + history_lines(TODAY, 3, first_id=3000)
        )
        self.forecast(self.parity_bot(cap="50.00"), [binary(1)])
        self.assertEqual(self.notes()[90001]["plan"]["questions_to_come"], 7)

    def test_a_spend_line_that_is_not_utf_8_is_left_out_and_every_question_is_forecast(self):
        # D1: the meter reads the log with bad bytes replaced; the plan must read it the same way.
        write_history(history_lines("2026-12-20", 3))
        with Path("forecasts/spend.jsonl").open("ab") as out:
            out.write(b"SYNTHETIC \xff\xfe line\n")
        self.assertEqual(parity.read_history([Path("forecasts/spend.jsonl")], TODAY).busiest_day, 3)
        bot = self.parity_bot()
        reports = self.forecast(bot, [binary(1), binary(2)])
        self.assertTrue(all(not isinstance(report, BaseException) for report in reports), reports)
        notes = self.notes()
        # Busiest day 3: 1 waiting + 3, then 0 waiting + (3 - 1 done).
        self.assertEqual([notes[q]["plan"]["questions_to_come"] for q in (90001, 90002)], [4, 2])
        self.assertEqual(bot.meter.skips, [])

    def test_reading_12_a_plan_that_cannot_be_made_leaves_the_question_on_todays_path_and_never_skips_it(self):
        # D1, the reading that spends less and never skips: no draws, no paired record, today's single call.
        def unreadable(paths, day):
            raise OSError("SYNTHETIC: the spend log cannot be read")

        self.fakes.single_answer = yes(64)
        bot = self.parity_bot()
        with mock.patch.object(parity, "read_history", unreadable):
            reports = self.forecast(bot, [binary(1), binary(2)])
        self.assertTrue(all(not isinstance(report, BaseException) for report in reports), reports)
        self.assertEqual([report.prediction for report in reports], [0.64, 0.64])
        self.assertEqual(self.fakes.of("draw"), [])
        self.assertEqual(len(self.fakes.of("forecast")), 2)
        self.assertEqual(self.notes(), {})
        self.assertEqual(self.calls_by_purpose()[parity.OLD_FORECAST_PURPOSE], 0)
        self.assertEqual(bot.meter.skips, [])

    def test_reading_12_holds_for_any_error_in_making_the_plan(self):
        # U2: not only an unreadable spend log. Whatever error making the plan raises, the question takes
        # today's path and the next question is forecast too.
        for error in (RuntimeError, ValueError, KeyError, InvalidOperation):
            with self.subTest(error=error.__name__):
                self.tearDown()
                self.setUp()

                def failing(paths, day, _error=error):
                    raise _error("SYNTHETIC: the plan cannot be made")

                self.fakes.single_answer = yes(64)
                bot = self.parity_bot()
                with mock.patch.object(parity, "read_history", failing):
                    reports = self.forecast(bot, [binary(1), binary(2)])
                self.assertTrue(all(not isinstance(report, BaseException) for report in reports), reports)
                self.assertEqual([report.prediction for report in reports], [0.64, 0.64])
                self.assertEqual(self.fakes.of("draw"), [])
                self.assertEqual(self.notes(), {})
                self.assertEqual(bot.meter.skips, [])

    def test_a_run_that_passes_midnight_utc_reads_the_new_days_history(self):
        # The run starts at 23:59 UTC on 2026-12-21. The first question's draws take 70 seconds each, so
        # the second starts on 2026-12-22. Busiest day before it: 10 (2026-12-20), none done that day yet,
        # so 0 waiting + 10. The first question: 1 waiting + (10 - 4 done on 2026-12-21).
        start = datetime(2026, 12, 21, 23, 59, tzinfo=timezone.utc)
        self.now = lambda: start + timedelta(seconds=self.loop.time())
        write_history(history_lines("2026-12-20", 10) + history_lines(TODAY, 4, first_id=3000))
        self.fakes.seconds = {"draw": 70.0}
        bot = self.parity_bot(cap="50.00")
        self.forecast(bot, [binary(1), binary(2)])
        self.assertEqual(bot.meter.day, "2026-12-22")
        notes = self.notes()
        self.assertEqual([notes[q]["plan"]["questions_to_come"] for q in (90001, 90002)], [7, 10])

    def test_draws_for_a_low_value_question_leave_the_high_value_reserve_alone(self):
        # The meter keeps US$2.00 of the US$3.00 cap for high-value questions. For the low-value question
        # what is left after its worst case on today's path is under a three-draw hold, so it gets today's
        # single call. The high-value one may use the reserve, so it gets every draw.
        bot = self.parity_bot(cap="3.00", reserve="2.00")
        low, high = binary(1), binary(2, slug="fall-futureeval-2026")
        self.assertEqual(self.levels(bot, [low, high]), [parity.LEVEL_SINGLE, parity.LEVEL_FULL])
        room = Decimal(self.notes()[90001]["plan"]["room_usd"])
        self.assertLess(room, 3 * Decimal("0.2603404"))
        self.assertEqual(bot.meter.skips, [])

    def test_when_the_reserve_runs_short_the_plan_steps_down_question_by_question(self):
        self.fakes.costs = {"research": "0.08", "draw": "0.04", "forecast": "0.04", "parser": "0.0002", "summary": "0.0003"}
        bot = self.parity_bot(cap="2.40")
        levels = self.levels(bot, [binary(n) for n in range(1, 7)])
        self.assertEqual(levels[0], "five_and_old")
        self.assertEqual(levels[-1], "single")
        order = ["five_and_old", "five", "three", "single"]
        self.assertEqual(levels, sorted(levels, key=order.index))
        self.assertEqual(bot.meter.skips, [])
        self.assertLessEqual(bot.meter.spent_today, Decimal("2.40"))

    def test_arrival_order_decides_never_content(self):
        costs = {"research": "0.08", "draw": "0.04", "forecast": "0.04", "parser": "0.0002", "summary": "0.0003"}
        seen = []
        for first, second in ((binary, choice), (choice, binary)):
            with self.subTest(first=first.__name__):
                self.tearDown()
                self.setUp()
                self.fakes.costs = dict(costs)
                # The first three to close are one kind, the last three the other.
                questions = [first(n) for n in (1, 2, 3)] + [second(n) for n in (4, 5, 6)]
                seen.append(self.levels(self.parity_bot(cap="2.40"), questions))
        self.assertEqual(seen[0], seen[1])
        self.assertEqual((seen[0][0], seen[0][-1]), ("five_and_old", "single"))


class WithP2Tests(ParityTestCase):
    """
    Parity and P2 on together, on main with P2 (parity's rebase, 21 December 2026). P2 forecasts the numeric
    question, parity the binary and the multiple choice one; fakes and a virtual clock only.
    """

    def setUp(self) -> None:
        super().setUp()
        faulthandler.dump_traceback_later(120, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

        def answer(model: str, prompt: str, n: int) -> str:
            kind, number = _call.get()
            # P2's first ask and its re-ask: eleven SYNTHETIC percentiles that P2 can use.
            if "There is a problem with your answer:" in prompt or "Percentile 99:" in prompt:
                return p2w.FINE
            if kind == "draw" and number in self.fakes.draw_answers:
                return self.fakes.draw_answers[number]
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer

    def test_no_note_of_a_finished_question_stays_in_the_bot(self):
        """
        At the end of each question the bot drops its P2 notes and its parity notes (main.py,
        _run_individual_question). The P2T checker's T50 and T51: either left in place fails here.
        """
        self.set_env(GLASS_EARTH_P2_NUMERIC="true")
        bot = self.parity_bot()
        numeric_question = p2w.numeric_question()
        questions = [binary(1), choice(1), numeric_question]
        reports = self.forecast(bot, questions)
        self.assertEqual([r for r in reports if isinstance(r, BaseException)], [])
        # Each note was made: parity planned the binary and the multiple choice question, P2 answered the numeric one.
        self.assertEqual(sorted(self.notes()), sorted(q.id_of_question for q in questions[:2]))
        lines = {line["question_id"]: line for line in self.read_jsonl("forecasts/dry_run/ledger.jsonl")}
        self.assertIn("p2", lines[numeric_question.id_of_question])
        self.assertEqual(sorted(bot._p2_notes), [], "P2 notes left behind, by question ID")
        self.assertEqual(sorted(bot._parity_notes), [], "parity notes left behind, by question ID")
