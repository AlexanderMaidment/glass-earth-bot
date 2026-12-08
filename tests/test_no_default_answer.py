"""
L3: no default answer is ever posted. A try whose answer cannot be read, or
that gives every option the same probability, fails: the question is asked
again once, then the fallback forecaster answers, and with nothing usable
after that the question gets no forecast and an alert. A flat forecast
scored -13.4 a yes/no question and -14.3 a multiple choice question in T1
(measured); a question with no forecast scores 0. A model's own 50% on a
yes/no question is sent: it is an answer, not a default. All questions,
answers and costs are SYNTHETIC; nothing reaches the network.
"""

import asyncio
import re

import main
from support import OfflineTestCase, SyntheticModels
from test_bot_basics import binary, multiple_choice

OPUS = "openrouter/anthropic/claude-opus-5.5"
TERRA = "openrouter/openai/gpt-6.1-terra"
HEAD = "Reference class and base rate: SYNTHETIC.\nCurrent evidence: SYNTHETIC.\n"
NOT_FOUND = "<<REQUESTED TYPE WAS NOT FOUND IN TEXT>>"
# A text the SYNTHETIC parser below cannot read, though it ends in a final line.
UNREADABLE_MARK = "SYNTHETIC text the parser fails on"
# A reply that treats the question as decided. The parser is told not to
# read a forecast from such a text (main.py, the resolved-question rule).
RESOLVED = (
    HEAD
    + "The SYNTHETIC event already happened last month, so this question has already resolved.\n"
    + "Probability: 99%"
)
RESOLVED_RULE = "already resolved *in the past*"


def options_in(prompt):
    return re.findall(r"'([^']+)'", prompt.split("The options are: [", 1)[1].split("]", 1)[0])


def flat_answer(model, prompt, n):
    """Every option the same: what a forecast with nothing decided looks like."""
    if "Option_A" in prompt:
        options = options_in(prompt)
        share = round(100 / len(options), 4)
        return HEAD + "\n".join(f"{option}: {share}%" for option in options)
    return HEAD + "Probability: 50%"


def parser_with_rules(prompt):
    """
    The SYNTHETIC parser, with two rules a real one follows: a text marked
    unreadable gives nothing, and so does a text that treats the question as
    already resolved, when the parser was given the resolved-question rule.
    """
    if UNREADABLE_MARK in prompt:
        return NOT_FOUND
    if "SYNTHETIC event already happened" in prompt and RESOLVED_RULE in prompt:
        return NOT_FOUND
    return SyntheticModels.parse_answer(prompt)


class NoDefaultAnswer(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.models.parse_answer = parser_with_rules
        self.bot = self.make_bot(publish=True, skip=True)

    def forecast(self, question):
        (report,) = asyncio.run(self.bot.forecast_questions([question], return_exceptions=True))
        return report

    def forecasters_asked(self):
        return [call["model"] for call in self.models.forecast_calls]

    def sent_for(self, question_id):
        return [body for body in self.metaculus.forecasts() if body["question"] == question_id]

    def test_a_parser_that_fails_twice_ends_in_the_fallbacks_parsed_answer(self):
        def answer(model, prompt, n):
            text = SyntheticModels.default_forecast_answer(model, prompt, n)
            return f"{UNREADABLE_MARK}\n{text}" if model == OPUS else text

        for question in (binary(), multiple_choice()):
            with self.subTest(question=type(question).__name__):
                self.models.forecast_calls.clear()
                self.models.forecast_answer = lambda model, prompt, n: answer(
                    model, prompt, len(self.models.forecast_calls) - 1
                )
                report = self.forecast(question)
                self.assertNotIsInstance(report, BaseException)
                self.assertEqual(self.forecasters_asked(), [OPUS] * main.MAIN_FORECAST_ATTEMPTS + [TERRA])
                [sent] = self.sent_for(question.id_of_question)
                # The fallback is the third forecast call (n = 2): 42% on a
                # yes/no question, 40%, 40% and 20% on three options.
                if "probability_yes" in sent:
                    self.assertAlmostEqual(sent["probability_yes"], 0.42, places=9)
                else:
                    shares = sent["probability_yes_per_category"]
                    self.assertAlmostEqual(shares["Red"], 0.4, places=2)
                    self.assertAlmostEqual(shares["Blue"], 0.2, places=2)
                    self.assertEqual(len(set(round(s, 6) for s in shares.values())), 2)
                self.assertIn("openai/gpt-6.1-terra, the fallback forecaster", report.explanation)
        counts = self.bot.alerts.counts()
        self.assertEqual(counts["fallback_forecaster"], 2)
        self.assertEqual(counts["retry_used"], 2 * main.MAIN_FORECAST_ATTEMPTS)
        self.assertNotIn("question_failed", counts)

    def test_an_equal_split_raises_and_is_not_posted(self):
        self.models.forecast_answer = flat_answer
        report = self.forecast(multiple_choice())
        self.assertIsInstance(report, BaseException)
        self.assertIn("FlatAnswer", main.error_kind(report))
        # Asked again once, then the fallback: every try was made.
        self.assertEqual(self.forecasters_asked(), [OPUS] * main.MAIN_FORECAST_ATTEMPTS + [TERRA])
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertEqual(self.metaculus.comments(), [])
        counts = self.bot.alerts.counts()
        self.assertEqual(counts["question_failed"], 1)
        self.assertNotIn("weak_forecast", counts)
        [failed] = [a for a in self.bot.alerts.alerts if a.kind == "question_failed"]
        self.assertEqual((failed.question_id, failed.level), (1002, "error"))

    def test_a_models_own_fifty_percent_on_a_yes_no_question_is_sent(self):
        # Not a default: the bot never makes one up, and a model's 50% is
        # often a real belief (a conditional question's parent, say).
        self.models.forecast_answer = flat_answer
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(self.forecasters_asked(), [OPUS])
        [sent] = self.sent_for(1001)
        self.assertEqual(sent["probability_yes"], 0.5)

    def test_a_flat_first_answer_is_asked_again_and_the_real_one_is_sent(self):
        def answer(model, prompt, n):
            if n == 0:
                return flat_answer(model, prompt, n)
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        report = self.forecast(multiple_choice())
        self.assertNotIsInstance(report, BaseException)
        self.assertEqual(self.forecasters_asked(), [OPUS, OPUS])
        [sent] = self.sent_for(1002)
        # The second call (n = 1): 60%, 30% and 10%.
        self.assertAlmostEqual(sent["probability_yes_per_category"]["Red"], 0.6, places=2)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})
        (alert,) = self.bot.alerts.alerts
        self.assertIn("FlatAnswer", alert.detail)

    def test_a_reply_that_says_already_resolved_is_asked_again_once(self):
        def answer(model, prompt, n):
            if n == 0:
                return RESOLVED
            return SyntheticModels.default_forecast_answer(model, prompt, n)

        self.models.forecast_answer = answer
        report = self.forecast(binary())
        self.assertNotIsInstance(report, BaseException)
        # Asked twice, the same model on the same research: not three times,
        # and not the fallback.
        self.assertEqual(self.forecasters_asked(), [OPUS, OPUS])
        first, second = self.models.forecast_calls
        self.assertEqual(first["prompt"], second["prompt"])
        # The second answer (n = 1, 35%) is the one sent, not the 99% in the
        # reply that treated the question as decided.
        [sent] = self.sent_for(1001)
        self.assertAlmostEqual(sent["probability_yes"], 0.35, places=9)
        self.assertEqual(self.bot.alerts.counts(), {"retry_used": 1})
        # The parser was given the rule that made it refuse the first reply.
        parser_prompts = [
            call["prompt"] for call in self.models.calls
            if "You are a data analyst helping to convert text into structured data" in call["prompt"]
        ]
        self.assertTrue(parser_prompts)
        self.assertTrue(all(RESOLVED_RULE in prompt for prompt in parser_prompts))

    def test_with_the_fallback_off_two_flat_answers_end_in_no_forecast_and_an_alert(self):
        self.set_env(GLASS_EARTH_FALLBACK_FORECASTER="off")
        self.bot = self.make_bot(publish=True, skip=True)
        self.models.forecast_answer = flat_answer
        report = self.forecast(multiple_choice())
        self.assertIsInstance(report, BaseException)
        self.assertEqual(self.forecasters_asked(), [OPUS] * main.MAIN_FORECAST_ATTEMPTS)
        self.assertEqual(self.metaculus.forecasts(), [])
        self.assertEqual(self.bot.alerts.counts()["question_failed"], 1)
