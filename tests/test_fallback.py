"""
The fallback forecaster (routing.py, main.py): when the question's own model
gives no usable forecast after its tries, another lab's model forecasts on
the same research, and the comment, the ledger and an alert all say which
model the forecast came from. All questions, answers and costs are SYNTHETIC;
nothing reaches the network.
"""

import asyncio
from pathlib import Path

import main
import routing
from routing import SettingError, check_fallback_forecaster, fallback_forecaster_from_env
from support import OfflineTestCase, SyntheticModels
from test_bot_basics import binary

OPUS = "openrouter/anthropic/claude-opus-5.5"
TERRA = "openrouter/openai/gpt-6.1-terra"
RESEARCH = "openrouter/openai/gpt-6.1-terra:online"
NO_ANSWER = "Reference class and base rate: SYNTHETIC.\nThe SYNTHETIC forecaster forgot its final line."


def opus_never_answers(model, prompt, n):
    if model == OPUS:
        return NO_ANSWER
    return SyntheticModels.default_forecast_answer(model, prompt, n)


class SettingTests(OfflineTestCase):
    def test_the_default_is_another_labs_priced_model(self):
        self.assertEqual(fallback_forecaster_from_env(), TERRA)
        self.assertEqual(fallback_forecaster_from_env("  "), TERRA)
        self.assertNotEqual(TERRA.split("/")[1], OPUS.split("/")[1])
        self.assertEqual(check_fallback_forecaster(TERRA), TERRA)

    def test_off_switches_it_off(self):
        for text in ("off", " OFF "):
            self.assertIsNone(fallback_forecaster_from_env(text))
        self.set_env(GLASS_EARTH_FALLBACK_FORECASTER="off")
        bot = self.make_bot(publish=False, skip=False)
        self.assertIsNone(bot.fallback_forecaster)
        self.assertEqual(len(bot._forecast_steps()), main.MAIN_FORECAST_ATTEMPTS)

    def test_a_model_the_bot_cannot_meter_stops_the_run(self):
        for bad in (
            "openrouter/made-up/unpriced-model",  # no price recorded
            "gpt-6.1-terra",  # not an OpenRouter name
            RESEARCH,  # a web search model
            OPUS,  # the main forecaster itself
            routing.HIGH_VALUE_FORECASTER,
            "true",
        ):
            with self.assertRaises(SettingError, msg=bad):
                fallback_forecaster_from_env(bad)
        self.set_env(GLASS_EARTH_FALLBACK_FORECASTER="openrouter/made-up/unpriced-model")
        with self.assertRaises(SystemExit) as stop:
            main.run(["--dry-run"])
        self.assertTrue(
            str(stop.exception.code).startswith("Stopped before forecasting: GLASS_EARTH_FALLBACK_FORECASTER")
        )
        self.assertEqual(self.models.calls, [])


class FallbackTests(OfflineTestCase):
    def forecast(self, bot, question=None):
        (report,) = asyncio.run(bot.forecast_questions([question or binary()], return_exceptions=True))
        return report

    def calls_to(self, model):
        return [call for call in self.models.calls if call["model"] == model]

    def test_the_fallback_forecasts_when_the_main_model_gives_nothing_usable(self):
        self.models.forecast_answer = opus_never_answers
        bot = self.make_bot(publish=False, skip=False)
        report = self.forecast(bot)
        self.assertNotIsInstance(report, BaseException)
        # One research call, reused by all three tries.
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)
        self.assertEqual(
            [call["model"] for call in self.models.forecast_calls], [OPUS] * main.MAIN_FORECAST_ATTEMPTS + [TERRA]
        )
        self.assertEqual(
            bot.alerts.counts(), {"retry_used": main.MAIN_FORECAST_ATTEMPTS, "fallback_forecaster": 1}
        )
        alert = [a for a in bot.alerts.alerts if a.kind == "fallback_forecaster"][0]
        self.assertEqual(alert.level, "warning")
        self.assertIn("anthropic/claude-opus-5.5 gave no usable forecast", alert.detail)
        self.assertIn("forecast by openai/gpt-6.1-terra", alert.detail)
        # The published comment names the model that made the forecast.
        self.assertIn("openai/gpt-6.1-terra", report.explanation)
        self.assertIn(
            "1 forecast from openai/gpt-6.1-terra, the fallback forecaster "
            "(anthropic/claude-opus-5.5 gave no usable forecast)",
            report.explanation,
        )
        # So does the ledger: the forecast under its own model, Opus without one.
        line = self.read_jsonl("forecasts/dry_run/ledger.jsonl")[0]
        self.assertEqual([entry["model"] for entry in line["model_forecasts"]], ["openai/gpt-6.1-terra"])
        self.assertEqual(line["models_without_forecast"], ["anthropic/claude-opus-5.5"])
        self.assertIn("the fallback forecaster", line["combined_by"])
        # The record's one model field agrees: it names the model that forecast.
        self.assertEqual(line["forecaster_model"], "openai/gpt-6.1-terra")
        # Its calls are metered under their own purpose.
        spend = self.read_jsonl("forecasts/dry_run/spend.jsonl") or self.read_jsonl("forecasts/spend.jsonl")
        self.assertIn("forecaster_fallback", {entry.get("purpose") for entry in spend})

    def test_a_model_outage_goes_to_the_fallback_too(self):
        self.models.fail_models = {OPUS}
        bot = self.make_bot(publish=False, skip=False)
        report = self.forecast(bot)
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(bot.alerts.counts()["fallback_forecaster"], 1)
        self.assertEqual(len(self.calls_to(RESEARCH)), 1)

    def test_a_usual_question_never_calls_the_fallback(self):
        bot = self.make_bot(publish=False, skip=False)
        report = self.forecast(bot)
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(self.calls_to(TERRA), [])
        self.assertIn("1 forecast from anthropic/claude-opus-5.5", report.explanation)
        line = self.read_jsonl("forecasts/dry_run/ledger.jsonl")[0]
        self.assertEqual(line["forecaster_model"], "anthropic/claude-opus-5.5")
        self.assertNotIn("fallback", report.explanation)

    def test_the_question_fails_only_when_the_fallback_fails_too(self):
        self.models.forecast_answer = lambda model, prompt, n: NO_ANSWER
        bot = self.make_bot(publish=False, skip=False)
        report = self.forecast(bot)
        self.assertIsInstance(report, BaseException)
        counts = bot.alerts.counts()
        self.assertEqual(counts["question_failed"], 1)
        self.assertNotIn("fallback_forecaster", counts)
        self.assertEqual(len(self.models.forecast_calls), main.MAIN_FORECAST_ATTEMPTS + 1)

    def test_an_ensemble_says_how_many_forecasts_came_from_the_fallback(self):
        # Member 1's Opus tries are calls 0 and 3; both fail, so it falls back.
        def answer(model, prompt, n):
            if model == OPUS and n in (0, 3):
                return NO_ANSWER
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        bot = self.make_bot(publish=False, skip=False, ensemble_size=3)
        report = self.forecast(bot)
        self.assertNotIsInstance(report, BaseException)
        self.assertIn(
            "3 independent forecasts from anthropic/claude-opus-5.5 "
            "(1 of them from the fallback forecaster openai/gpt-6.1-terra)",
            report.explanation,
        )
        line = self.read_jsonl("forecasts/dry_run/ledger.jsonl")[0]
        self.assertEqual(len(line["model_forecasts"]), 3)

    def test_the_fallback_count_does_not_leak_into_the_next_question(self):
        self.models.forecast_answer = opus_never_answers
        bot = self.make_bot(publish=False, skip=False)
        self.forecast(bot)
        self.assertEqual(bot._fallback_forecasts, {})
        self.models.forecast_answer = SyntheticModels.default_forecast_answer
        report = self.forecast(bot, binary(105, 1005))
        self.assertNotIn("fallback", report.explanation)

    def test_the_workflow_passes_the_setting(self):
        text = (
            Path(main.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "GLASS_EARTH_FALLBACK_FORECASTER: ${{ vars.GLASS_EARTH_FALLBACK_FORECASTER }}", text
        )
