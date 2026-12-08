"""
R1a: every prompt holds what the question says. Each of the four forecast
prompts (yes/no, multiple choice, numeric, date) holds the criteria with
"not yet satisfied", the fine print, the dates, today's date in UTC, and for
a numeric or date question the unit and the bounds; a missing unit prints
"not stated". The research prompt holds the same, asks for the latest value
with its date, and asks for nothing from Metaculus; a research line that
holds a metaculus.com address never reaches the forecaster. All questions
and answers are SYNTHETIC; nothing reaches the network.
"""

import asyncio
from datetime import datetime, timezone
from unittest import mock

from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, NumericQuestion

import main
from support import OfflineTestCase

# 23:30 UTC on 8 December: already 9 December in Brisbane, so a prompt that
# took the date from the machine's own clock zone would be a day out there.
NOW = datetime(2026, 12, 8, 23, 30, tzinfo=timezone.utc)
TODAY = "Today is 2026-12-08 (UTC)."
CLOSES = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
RESOLVES = datetime(2026, 12, 31, 18, 0, tzinfo=timezone.utc)
CRITERIA = "SYNTHETIC criteria: it resolves by what the SYNTHETIC agency publishes."
FINE_PRINT = "SYNTHETIC fine print: revisions after the close do not count."
FIELDS = dict(
    background_info="SYNTHETIC background.",
    resolution_criteria=CRITERIA,
    fine_print=FINE_PRINT,
    tournament_slugs=["bot-testing-area"],
    close_time=CLOSES,
    scheduled_resolution_time=RESOLVES,
)
UNIT = "SYNTHETIC tonnes"
RESEARCH_PROMPT = "You are an assistant to a superforecaster"


def binary():
    return BinaryQuestion(
        question_text="Will the SYNTHETIC event happen?",
        id_of_post=111, id_of_question=1101, page_url="https://www.metaculus.com/questions/111/", **FIELDS,
    )


def multiple_choice():
    return MultipleChoiceQuestion(
        question_text="Which SYNTHETIC option wins?", options=["Red", "Green", "Blue"],
        id_of_post=112, id_of_question=1102, page_url="https://www.metaculus.com/questions/112/", **FIELDS,
    )


def numeric(unit=UNIT):
    return NumericQuestion(
        question_text="How large will the SYNTHETIC quantity be?",
        id_of_post=113, id_of_question=1103, page_url="https://www.metaculus.com/questions/113/",
        lower_bound=12.5, upper_bound=87.5, open_lower_bound=True, open_upper_bound=False,
        unit_of_measure=unit, cdf_size=201, **FIELDS,
    )


def date():
    return DateQuestion(
        question_text="When will the SYNTHETIC event happen?",
        id_of_post=114, id_of_question=1104, page_url="https://www.metaculus.com/questions/114/",
        lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc),
        upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
        open_lower_bound=True, open_upper_bound=False, **FIELDS,
    )


def missing_from(prompt, question):
    """What the question says that the prompt leaves out: empty when it holds all of it."""
    wanted = {
        "criteria": CRITERIA,
        "not yet satisfied": "These criteria have not yet been satisfied",
        "fine print": FINE_PRINT,
        "close date": "2026-12-20 12:00 UTC",
        "resolution date": "2026-12-31 18:00 UTC",
        "today in UTC": TODAY,
    }
    if isinstance(question, NumericQuestion):
        wanted |= {"unit": question.unit_of_measure or "not stated", "lower bound": "12.5", "upper bound": "87.5"}
    if isinstance(question, DateQuestion):
        wanted |= {"lower bound": "2027-01-01", "upper bound": "2028-01-01"}
    return [name for name, text in wanted.items() if text not in prompt]


class PromptsHoldTheQuestion(OfflineTestCase):
    def prompts(self, question):
        """The research prompt and the forecast prompt the bot sent for the question."""
        with mock.patch.object(main, "_utc_now", return_value=NOW):
            bot = self.make_bot(publish=False, skip=False)
            # A date question's SYNTHETIC answer is not a date, so its
            # forecast fails after the prompts are sent: only they matter here.
            asyncio.run(bot.forecast_questions([question], return_exceptions=True))
        [research] = [c["prompt"] for c in self.models.calls if RESEARCH_PROMPT in c["prompt"]]
        forecast = self.models.forecast_calls[0]["prompt"]
        return research, forecast

    def test_each_type_of_prompt_holds_the_fine_print_criteria_dates_unit_and_bounds(self):
        for make in (binary, multiple_choice, numeric, date):
            question = make()
            with self.subTest(type=type(question).__name__):
                self.models.calls.clear()
                self.models.forecast_calls.clear()
                research, forecast = self.prompts(question)
                self.assertEqual(missing_from(forecast, question), [])
                self.assertEqual(missing_from(research, question), [])
                self.assertNotIn("2026-12-09", forecast + research)

    def test_the_check_fails_on_a_prompt_without_the_fine_print(self):
        # The build fails, not only the bot: the check above finds the gap.
        _, forecast = self.prompts(numeric())
        self.assertEqual(missing_from(forecast.replace(FINE_PRINT, ""), numeric()), ["fine print"])

    def test_a_missing_unit_prints_not_stated(self):
        question = numeric(unit=None)
        research, forecast = self.prompts(question)
        self.assertIn("Units for answer: not stated", forecast)
        self.assertIn("The answer is given in: not stated.", research)
        for prompt in (research, forecast):
            bounds = [line for line in prompt.split("\n") if "12.5" in line or "87.5" in line]
            self.assertTrue(bounds)
            for line in bounds:
                self.assertIn("(unit not stated)", line)
                self.assertNotIn("None", line)

    def test_the_research_prompt_asks_for_the_latest_value_and_nothing_from_metaculus(self):
        research, _ = self.prompts(numeric())
        self.assertIn("give its latest published value, with the date that value is for and its source", research)
        self.assertIn("Do not look up or report any forecast for this question from Metaculus", research)
        self.assertIn(f"The answer is given in: {UNIT}.", research)

    def test_a_research_line_that_cites_a_metaculus_address_never_reaches_the_forecaster(self):
        self.models.research_answer = "\n".join([
            "SYNTHETIC line one.",
            "The community forecast at https://www.metaculus.com/questions/111/ is 70%.",
            "SYNTHETIC line three, as METACULUS.COM/questions/5 says.",
            "SYNTHETIC line four mentions Metaculus by name only.",
        ])
        _, forecast = self.prompts(binary())
        self.assertIn("SYNTHETIC line one.", forecast)
        self.assertIn("SYNTHETIC line four mentions Metaculus by name only.", forecast)
        self.assertNotIn("community forecast", forecast)
        self.assertNotIn("metaculus.com", forecast.lower())

    def test_the_line_filter_on_its_own(self):
        kept, dropped = main._without_metaculus_lines("a\nsee www.Metaculus.com/x\nb\n\nmetaculus.com")
        self.assertEqual((kept, dropped), ("a\nb\n", 2))
        self.assertEqual(main._without_metaculus_lines("no address here"), ("no address here", 0))

    def test_in_a_paragraph_only_the_sentence_with_the_address_goes(self):
        # Review finding 4: the rest of the paragraph is kept.
        research = (
            "Intro.\nRates rose in May. The crowd is at 40% (metaculus.com/questions/1/). "
            "Analysts expect a cut.\nEnd."
        )
        kept, dropped = main._without_metaculus_lines(research)
        self.assertEqual(kept, "Intro.\nRates rose in May. Analysts expect a cut.\nEnd.")
        self.assertEqual(dropped, 1)
