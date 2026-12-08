"""
L4: a second lab behind research and parsing, a dropped connection tried
again, and empty answers counted with an alert at three in a row
(metered_llm.py, main.py). Every question, answer and error is SYNTHETIC;
nothing reaches the network, and no test waits on the real clock: the
library's retry wait and the connection retry's wait are both replaced.
"""

import contextlib
import io
import types
from pathlib import Path
from unittest import mock

import httpx
import litellm
import tenacity
from forecasting_tools.ai_models.model_interfaces import retryable_model

import main
import metered_llm
from support import FAKE_LEDGER_KEY_TEXT, OfflineTestCase, SyntheticModels
from test_bot_batch import binary_post

REQUEST = httpx.Request("POST", "https://openrouter.example/")


def dropped():
    return litellm.APIConnectionError(
        message="SYNTHETIC: the connection dropped", llm_provider="openrouter", model="synthetic"
    )


class ErrorKindTests(OfflineTestCase):
    def test_a_dropped_connection_is_told_from_a_timeout_or_an_answer(self):
        for error in (
            dropped(),
            httpx.ConnectError("SYNTHETIC", request=REQUEST),
            httpx.RemoteProtocolError("SYNTHETIC", request=REQUEST),
            ConnectionResetError("SYNTHETIC"),
        ):
            self.assertTrue(metered_llm.is_dropped_connection(error), repr(error))
        wrapped = RuntimeError("SYNTHETIC")
        wrapped.__cause__ = httpx.ConnectError("SYNTHETIC", request=REQUEST)
        self.assertTrue(metered_llm.is_dropped_connection(wrapped))
        for error in (
            litellm.Timeout(message="SYNTHETIC", model="synthetic", llm_provider="openrouter"),
            httpx.ReadTimeout("SYNTHETIC", request=REQUEST),
            TimeoutError("SYNTHETIC"),
            RuntimeError("SYNTHETIC"),
            litellm.InternalServerError(message="SYNTHETIC", llm_provider="openrouter", model="synthetic"),
        ):
            self.assertFalse(metered_llm.is_dropped_connection(error), repr(error))

    def test_the_watch_alerts_once_at_three_empty_answers_in_a_row(self):
        streaks = []
        watch = metered_llm.AnswerWatch(on_streak=lambda model, purpose, n: streaks.append((model, n)))
        for empty in (True, True, False, True, True):
            watch.note("m", "parser", empty)
        self.assertEqual(streaks, [])
        for _ in range(3):
            watch.note("m", "parser", True)
        watch.note("other", "parser", True)
        self.assertEqual(streaks, [("m", 3)])
        self.assertEqual(watch.total, 8)


class RunCase(OfflineTestCase):
    """main.py as the tournament workflow runs it, on one SYNTHETIC question."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-l4-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_ALERTS="false",
            GLASS_EARTH_DAILY_CAP_USD="20.00",
        )
        self.metaculus.posts_page = {"next": None, "previous": None, "results": [binary_post(1)]}
        self.naps = []

        async def fake_nap(seconds):
            self.naps.append(seconds)

        for patch in (
            mock.patch.object(metered_llm, "nap", fake_nap),
            mock.patch.object(retryable_model, "wait_random_exponential", lambda **_: tenacity.wait_none()),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_main(self):
        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run([])
                stop = None
            except (SystemExit, RuntimeError) as error:
                stop = error
        return console.getvalue(), stop

    def alerts(self, kind):
        path = Path("forecasts/alerts.jsonl")
        return [a for a in self.read_jsonl(path) if a["kind"] == kind] if path.exists() else []

    def called(self):
        return [call["model"] for call in self.models.calls]


class SecondLabTests(RunCase):
    def test_off_by_default_a_failed_research_fails_the_question_as_today(self):
        self.models.fail_models = {main.RESEARCH_MODEL}
        console, _ = self.run_main()
        self.assertIn("Second lab: off (GLASS_EARTH_SECOND_LAB)", console)
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertNotIn(main.SECOND_RESEARCH_MODEL, self.called())
        self.assertEqual({a["question_id"] for a in self.alerts("question_failed")}, {70001})
        self.assertEqual(self.alerts("second_lab"), [])

    def test_a_failing_research_client_switches_to_the_other_lab(self):
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        self.models.fail_models = {main.RESEARCH_MODEL}
        console, stop = self.run_main()
        self.assertIn("Second lab: on (GLASS_EARTH_SECOND_LAB)", console)
        self.assertIsNone(stop)
        [forecast] = self.metaculus.forecasts()
        self.assertEqual(forecast["question"], 70001)
        self.assertEqual(self.called().count(main.SECOND_RESEARCH_MODEL), 1)
        [alert] = self.alerts("second_lab")
        self.assertEqual(alert["level"], "warning")
        # Review finding 18: the alert says who stands in, not that it answered.
        self.assertEqual(
            alert["detail"],
            f"research by {main.RESEARCH_MODEL} failed (RuntimeError); {main.SECOND_RESEARCH_MODEL} stands in",
        )
        self.assertEqual(self.alerts("question_failed"), [])

    def test_a_failing_parser_switches_lab_without_asking_the_forecaster_again(self):
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        self.models.fail_models = {main.HELPER_MODEL}
        _, stop = self.run_main()
        self.assertIsNone(stop)
        [forecast] = self.metaculus.forecasts()
        self.assertAlmostEqual(forecast["probability_yes"], 0.30)
        self.assertEqual(len(self.models.forecast_calls), 1)
        self.assertIn(main.SECOND_PARSER_MODEL, self.called())
        self.assertTrue(
            any(
                "parsing failed" in a["detail"] and a["detail"].endswith(f"{main.SECOND_PARSER_MODEL} stands in")
                for a in self.alerts("second_lab")
            )
        )

    def test_when_both_labs_fail_the_question_fails_and_nothing_is_posted(self):
        self.set_env(GLASS_EARTH_SECOND_LAB="true")
        self.models.fail_models = {main.RESEARCH_MODEL, main.SECOND_RESEARCH_MODEL}
        self.run_main()
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertEqual({a["question_id"] for a in self.alerts("question_failed")}, {70001})

    def test_a_setting_the_bot_cannot_use_stops_the_run(self):
        self.set_env(GLASS_EARTH_SECOND_LAB="yes")
        _, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_SECOND_LAB"))
        self.assertEqual(self.models.calls, [])

    def test_the_workflow_passes_the_switch(self):
        workflow = Path(main.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("GLASS_EARTH_SECOND_LAB: ${{ vars.GLASS_EARTH_SECOND_LAB }}", text)


class ConnectionRetrySwitchTests(RunCase):
    """Review finding 1: the retry books each failed try at its worst case, so it is off by default."""

    def test_off_by_default_a_dropped_connection_fails_its_try_as_before(self):
        self.models.raise_next = [dropped()]
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Connection retry: off (GLASS_EARTH_CONNECTION_RETRY)", console)
        self.assertEqual(self.naps, [])
        # The library's own second try answers, as before L4.
        self.assertEqual(self.called()[:2], [main.RESEARCH_MODEL, main.RESEARCH_MODEL])
        self.assertEqual(len(self.metaculus.forecasts()), 1)

    def test_a_setting_the_bot_cannot_use_stops_the_run(self):
        self.set_env(GLASS_EARTH_CONNECTION_RETRY="yes")
        _, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_CONNECTION_RETRY"))
        self.assertEqual(self.models.calls, [])

    def test_the_workflow_passes_the_switch(self):
        workflow = Path(main.__file__).resolve().parent / ".github" / "workflows" / "run_bot_on_tournament.yaml"
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("GLASS_EARTH_CONNECTION_RETRY: ${{ vars.GLASS_EARTH_CONNECTION_RETRY }}", text)


class DroppedConnectionTests(RunCase):
    """L4's retry, with its switch on."""

    def setUp(self):
        super().setUp()
        self.set_env(GLASS_EARTH_CONNECTION_RETRY="true")

    def test_a_connection_error_with_no_status_is_tried_again(self):
        self.models.raise_next = [dropped()]
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Connection retry: on (GLASS_EARTH_CONNECTION_RETRY)", console)
        self.assertEqual(self.naps, [5.0])
        self.assertEqual(self.called()[:2], [main.RESEARCH_MODEL, main.RESEARCH_MODEL])
        self.assertEqual(len(self.metaculus.forecasts()), 1)
        self.assertEqual(self.alerts("question_failed"), [])

    def test_a_connection_that_keeps_dropping_is_given_up_after_its_waits(self):
        # The run tries the question twice; each try's research makes two
        # library tries, each a first call and two more after 5 and 20 seconds.
        self.models.raise_next = [dropped() for _ in range(12)]
        self.run_main()
        self.assertEqual(self.naps, [5.0, 20.0] * 4)
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertEqual({a["question_id"] for a in self.alerts("question_failed")}, {70001})

    def test_a_timeout_is_not_tried_again_by_this_guard(self):
        self.models.raise_next = [litellm.Timeout(message="SYNTHETIC", model="synthetic", llm_provider="openrouter")]
        _, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.naps, [])
        self.assertEqual(len(self.metaculus.forecasts()), 1)


class EmptyAnswerTests(RunCase):
    def test_an_empty_answer_is_logged_and_counted_and_three_in_a_row_alert(self):
        self.models.forecast_answer = lambda model, prompt, n: ""
        with self.assertLogs(metered_llm.logger, "WARNING") as logs:
            self.run_main()
        empty_lines = [line for line in logs.output if "Empty answer from" in line]
        self.assertIn(f"Empty answer from {main.DEFAULT_FORECASTER} (forecaster): 1 in a row", empty_lines[0])
        found = self.alerts("empty_answers")
        self.assertEqual({a["level"] for a in found}, {"error"})
        self.assertIn(
            f"{main.DEFAULT_FORECASTER} (forecaster) answered empty 3 times in a row", [a["detail"] for a in found]
        )
        self.assertEqual(self.metaculus.forecasts(), [])

    def test_an_answer_with_text_starts_the_count_again(self):
        self.models.forecast_answer = lambda model, prompt, n: (
            "" if n < 2 else SyntheticModels.default_forecast_answer(model, prompt, n)
        )
        _, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.alerts("empty_answers"), [])
        self.assertEqual(len(self.metaculus.forecasts()), 1)


class EmptyReplyTests(OfflineTestCase):
    """Review finding 17: a reply with only reasoning text is an answer (the library reads it)."""

    @staticmethod
    def reply(content, reasoning=None):
        message = types.SimpleNamespace(content=content, reasoning_content=reasoning)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    def test_only_a_reply_with_no_text_anywhere_is_empty(self):
        self.assertFalse(metered_llm.is_empty_answer(self.reply(None, "Probability: 30%")))
        self.assertFalse(metered_llm.is_empty_answer(self.reply("Probability: 30%")))
        self.assertTrue(metered_llm.is_empty_answer(self.reply(None, "  ")))
        self.assertTrue(metered_llm.is_empty_answer(self.reply(None)))
        self.assertTrue(metered_llm.is_empty_answer(self.reply("  \n")))
        self.assertFalse(metered_llm.is_empty_answer(object()))  # not a reply: not counted
