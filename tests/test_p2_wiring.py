"""
P2 numeric wired into the bot (P2 design, sections 2, 4, 7 and 8; part 2):
GLASS_EARTH_P2_NUMERIC, P2's prompt and parser, the re-ask, the failure
ladder to the six-percentile path, the guarded class, the comment, the ledger
note, the worst case, the alert and the shadow. Fake models (SyntheticModels
with a scripted forecaster), a fake Metaculus and a virtual clock: nothing
waits on the real clock, spends or leaves this computer. Every number and
answer here is SYNTHETIC.
"""

import asyncio
import faulthandler
import json
import re
import types
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest import mock

# First: support refuses the network and keeps .env unread before anything else is imported.
from support import OfflineTestCase  # isort: skip

import forecasting_tools.ai_models.general_llm as general_llm
from forecasting_tools import BinaryQuestion, DateQuestion, DiscreteQuestion, NumericQuestion, Percentile

import guardrails
import numeric
import p2_numeric
import sealed_ledger as sl
from spend import SpendCapReached, estimate_tokens, price_for, worst_case_call_cost
from virtual_time import VirtualTimeLoop, run_virtual

HARD_LIMIT_SECONDS = 120
RUN_LIMIT_SECONDS = 3600
FIXED_NOW = datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)
# P2's shadow pass after the batch (GlassEarthBot.p2_shadow_pass): its window, open at FIXED_NOW (rule).
SHADOW_START_BY = FIXED_NOW + timedelta(minutes=10)
SHADOW_STOP_AT = FIXED_NOW + timedelta(minutes=15)
UNIT = "SYNTHETIC-UNIT-WORDS"
TITLE = "How large will the SYNTHETIC quantity be?"
COMMON = dict(
    background_info="SYNTHETIC background.",
    resolution_criteria="SYNTHETIC criteria.",
    fine_print="SYNTHETIC fine print.",
    tournament_slugs=["bot-testing-area"],
)


def setUpModule():
    faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS * 10, exit=True)


def tearDownModule():
    faulthandler.cancel_dump_traceback_later()


def numeric_question(question_id=91001, *, low=0.0, high=100.0, open_lower=True, open_upper=True,
                     zero_point=None, cdf_size=201, kind=NumericQuestion, unit=UNIT):
    post_id = question_id - 90000
    return kind(
        question_text=TITLE,
        id_of_post=post_id,
        id_of_question=question_id,
        page_url=f"https://www.metaculus.com/questions/{post_id}/",
        lower_bound=low,
        upper_bound=high,
        open_lower_bound=open_lower,
        open_upper_bound=open_upper,
        zero_point=zero_point,
        cdf_size=cdf_size,
        unit_of_measure=unit,
        **COMMON,
    )


# Today's six-percentile answer: fixed, so a run with P2 and one without give the same live forecast.
LIVE = "SYNTHETIC live reasoning.\n" + "\n".join(
    f"Percentile {p}: {v}" for p, v in zip((10, 20, 40, 60, 80, 90), (20, 30, 45, 55, 70, 80))
)


def p2_answer(values, *, below="3%", above="3%", head="SYNTHETIC P2 reasoning."):
    lines = [head, f"Unit: {UNIT}"] + [f"Percentile {p}: {v}" for p, v in zip(numeric.PERCENTILES, values)]
    if below is not None:
        lines.append(f"Probability below 0: {below}")
    if above is not None:
        lines.append(f"Probability above 100: {above}")
    return "\n".join(lines)


FINE_VALUES = [-4, 2, 8, 18, 30, 45, 58, 72, 84, 94, 104]
FINE = p2_answer(FINE_VALUES)
OTHER_FINE = p2_answer([-2, 4, 12, 24, 36, 50, 62, 74, 86, 95, 103])
MISSING = p2_answer(FINE_VALUES[:5] + FINE_VALUES[6:]).replace("Percentile 65", "Percentile 64")
EQUAL = p2_answer([50] * 11, below=None, above=None)
UNITS = p2_answer([1000 + 100 * i for i in range(11)], below=None, above=None)
MOSTLY_ABOVE = p2_answer([99.5, 105, 110, 120, 130, 140, 150, 160, 170, 180, 190], below=None, above=None)
TAIL_CONTRADICTS = p2_answer(FINE_VALUES, below="5%")


class Script:
    """
    The fake forecaster: P2's re-ask ("There is a problem with your answer:"), P2's first ask ("Percentile 99:")
    and today's prompt, answered by kind. An answer may be a text, a dict by ensemble member, or an exception to raise.
    """

    def __init__(self, first=FINE, again=None, live=LIVE):
        self.answers = {"first": first, "again": again, "live": live}
        self.calls: list[tuple[str, int]] = []

    def __call__(self, model, prompt, n):
        import main

        first = "Percentile 99:" in prompt or "Give one probability for each outcome below" in prompt
        kind = "again" if "There is a problem with your answer:" in prompt else "first" if first else "live"
        member = main._ensemble_member.get()
        self.calls.append((kind, member))
        answer = self.answers[kind]
        if isinstance(answer, dict):
            answer = answer[member]
        if isinstance(answer, BaseException):
            raise answer
        if answer is None:
            raise AssertionError(f"SYNTHETIC: no {kind} answer scripted")
        return answer

    def count(self, kind):
        return sum(1 for k, _ in self.calls if k == kind)


class P2Case(OfflineTestCase):
    def setUp(self):
        super().setUp()
        faulthandler.dump_traceback_later(HARD_LIMIT_SECONDS, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    def bot(self, mode, *, ensemble=1, publish=True, allowance=None):
        if mode is None:
            self.set_env(GLASS_EARTH_P2_NUMERIC="")
        else:
            self.set_env(GLASS_EARTH_P2_NUMERIC=mode)
        if allowance is not None:
            self.set_env(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD=allowance)
        meter = None
        if mode == "shadow":
            # The shadow's book keeps the meter's clock: the fixed one, so that no day here is the real clock's.
            meter = self.make_meter(dry_run=not publish, clock=lambda: FIXED_NOW)
        bot = self.make_bot(publish=publish, skip=False, ensemble_size=ensemble, meter=meter)
        bot.clock = lambda: FIXED_NOW
        return bot

    def run_one(self, mode, script, question=None, *, ensemble=1, publish=True, bot=None):
        """One question through the whole path; returns the bot, its report and what was posted for it."""
        self.models.forecast_answer = script
        bot = bot or self.bot(mode, ensemble=ensemble, publish=publish)
        question = question or numeric_question()
        before_f, before_c = len(self.metaculus.forecasts()), len(self.metaculus.comments())
        [report] = run_virtual(
            asyncio.wait_for(bot.forecast_questions([question], return_exceptions=True), RUN_LIMIT_SECONDS),
            VirtualTimeLoop(),
        )
        self.assertNotIsInstance(report, BaseException, repr(report))
        forecasts = self.metaculus.forecasts()[before_f:]
        comments = self.metaculus.comments()[before_c:]
        return bot, report, forecasts, comments

    def run_shadow(self, script, question=None, *, ensemble=1, publish=True, bot=None, allowance="50.00",
                   start_by=SHADOW_START_BY, stop_at=SHADOW_STOP_AT):
        """
        One question through the whole path at shadow, then P2's shadow pass, as main.run runs them (allowance in US
        dollars, SYNTHETIC, unless the bot is given); returns the bot, its report, what was posted for it and the
        pass's line.
        """
        self.models.forecast_answer = script
        bot = bot or self.bot("shadow", ensemble=ensemble, publish=publish, allowance=allowance)
        question = question or numeric_question()
        before_f, before_c = len(self.metaculus.forecasts()), len(self.metaculus.comments())

        async def batch_then_pass():
            reports = await bot.forecast_questions([question], return_exceptions=True)
            return reports, await bot.p2_shadow_pass(start_by=start_by, stop_at=stop_at)

        [report], line = run_virtual(asyncio.wait_for(batch_then_pass(), RUN_LIMIT_SECONDS), VirtualTimeLoop())
        self.assertNotIsInstance(report, BaseException, repr(report))
        forecasts = self.metaculus.forecasts()[before_f:]
        comments = self.metaculus.comments()[before_c:]
        return bot, report, forecasts, comments, line

    def shadow_records(self):
        """The shadow's sealed records (forecasts/p2_shadow.jsonl), opened with the SYNTHETIC key."""
        return self.sealed_records("forecasts/p2_shadow.jsonl", "forecasts/p2_shadow_boxes.jsonl")

    @staticmethod
    def rule_line(comment):
        return next(line for line in comment["text"].splitlines() if line.startswith("*How the final prediction was made*"))

    @staticmethod
    def llms_line(comment):
        return next(line for line in comment["text"].splitlines() if line.startswith("*LLMs*"))

    def p2_alerts(self, bot):
        return [a for a in bot.alerts.alerts if a.kind == "p2_fell_back"]


class SettingTests(P2Case):
    def test_the_fallback_alert_title_holds_letters_and_spaces_only(self):
        # A live run's log allows an alert title of letters and spaces only (tests/test_run_log.py, ALERT_LINE).
        import alerts

        self.assertRegex(alerts.KINDS["p2_fell_back"][1], r"^[A-Za-z ]+$")
        self.assertEqual(alerts.KINDS["p2_fell_back"][0], "warning")

    def test_the_switch_reads_false_true_or_shadow_and_stops_on_anything_else(self):
        for raw, mode in ((None, "off"), ("", "off"), ("  ", "off"), ("false", "off"), (" FALSE ", "off"),
                          ("true", "on"), ("True", "on"), ("shadow", "shadow"), (" SHADOW", "shadow")):
            with self.subTest(raw=raw):
                self.assertEqual(p2_numeric.p2_mode_from_env(raw), mode)
        for raw in ("yes", "on", "1", "off", "shadows"):
            with self.subTest(raw=raw), self.assertRaises(p2_numeric.P2SettingError) as caught:
                p2_numeric.p2_mode_from_env(raw)
            self.assertEqual(
                str(caught.exception),
                f"GLASS_EARTH_P2_NUMERIC must be true, false or shadow, but it is {raw!r}. Leave it unset for off.",
            )
        self.set_env(GLASS_EARTH_P2_NUMERIC="shadow")
        self.assertEqual(p2_numeric.p2_mode_from_env(), "shadow")

    def test_a_bad_switch_value_stops_the_run_before_anything_is_spent(self):
        import contextlib
        import io

        import main

        self.set_env(GLASS_EARTH_P2_NUMERIC="yes")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main.run(["--dry-run"])
        self.assertEqual(
            str(caught.exception.code),
            "Stopped before forecasting: GLASS_EARTH_P2_NUMERIC must be true, false or shadow, but it is 'yes'. "
            "Leave it unset for off.",
        )
        self.assertEqual(self.models.calls, [])
        self.assertEqual(self.metaculus.posts, [])

    def test_the_startup_line_names_the_switch(self):
        self.assertEqual(
            p2_numeric.p2_text("off"),
            "P2 numeric: off (GLASS_EARTH_P2_NUMERIC). Numeric and discrete questions use the six-percentile path, as before.",
        )
        self.assertEqual(
            p2_numeric.p2_text("on"),
            "P2 numeric: on (GLASS_EARTH_P2_NUMERIC): numeric and discrete questions ask for eleven percentiles or "
            "one probability an outcome, with 5% spread evenly (GLASS_EARTH_P2_EVEN_FLOOR); any failure uses the "
            "six-percentile path.",
        )
        for allowance in (None, Decimal("0")):
            with self.subTest(allowance=allowance):
                self.assertEqual(
                    p2_numeric.p2_text("shadow", None, allowance),
                    "P2 numeric: shadow (GLASS_EARTH_P2_NUMERIC): P2 is asked after the run's last live forecast and "
                    "recorded apart, never posted. Its allowance (GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD) is unset or 0, "
                    "so P2 asks nothing and a UTC day spends no more than the daily cap allows.",
                )
        self.assertEqual(
            p2_numeric.p2_text("shadow", 0.05, Decimal("3.00")),
            "P2 numeric: shadow (GLASS_EARTH_P2_NUMERIC): P2 is asked after the run's last live forecast and recorded "
            "apart, never posted. It is paid from its own allowance of US$3.0000 a UTC day "
            "(GLASS_EARTH_P2_SHADOW_ALLOWANCE_USD), never from the daily cap, so a UTC day may spend up to what the "
            "daily cap allows plus US$3.0000.",
        )

    def test_the_bot_keyword_reads_the_environment_when_none(self):
        import main

        for raw, mode in (("", "off"), ("true", "on"), ("shadow", "shadow")):
            with self.subTest(raw=raw):
                self.set_env(GLASS_EARTH_P2_NUMERIC=raw)
                bot = self.make_bot(publish=False)
                self.assertEqual(bot.p2_numeric, mode)
                self.assertEqual(bool(bot._p2_llms), mode != "off")
                for llm in bot._p2_llms.values():
                    self.assertEqual(llm.purpose, "p2_forecaster")
                    self.assertEqual(llm.allowed_tries, 1)
        meter = self.make_meter(dry_run=True)
        with self.assertRaises(TypeError):
            main.GlassEarthBot(run_mode="offline-test", spend_meter=meter, p2_numeric=True)
        with self.assertRaises(ValueError):
            main.GlassEarthBot(run_mode="offline-test", spend_meter=meter, p2_numeric="true")


class PromptTests(P2Case):
    def prompts(self, question):
        """Today's numeric prompt and P2's, for the same question, research and clock."""
        bot = self.bot("true", publish=False)
        captured = {}

        async def keep(question, prompt):
            captured["live"] = prompt
            raise asyncio.CancelledError

        with mock.patch.object(bot, "_numeric_prompt_to_forecast", keep), self.assertRaises(asyncio.CancelledError):
            run_virtual(bot._run_forecast_on_numeric(question, "SYNTHETIC research."), VirtualTimeLoop())
        bounds, _ = p2_numeric.bounds_for(question)
        return captured["live"], bot._p2_forecast_prompt(question, "SYNTHETIC research.", bounds)

    def test_the_p2_prompt_differs_from_the_live_prompt_only_in_its_answer_lines(self):
        live, p2 = self.prompts(numeric_question())
        live_lines, p2_lines = live.splitlines(), p2.splitlines()
        cut = live_lines.index("The last thing you write is your final answer as:")
        p2_cut = p2_lines.index(
            "The last thing you write is your final answer, in exactly these lines, with each probability as a percent such as 3%:"
        )
        self.assertEqual(cut, p2_cut)
        changed = [i for i in range(cut) if live_lines[i] != p2_lines[i]]
        self.assertEqual(len(changed), 1)
        self.assertEqual(
            p2_lines[changed[0]],
            "- Give a value for each percentile below. A value never falls as the percentile rises; the same value at "
            "several percentles means you expect exactly that value.".replace("percentles", "percentiles"),
        )
        self.assertIn("Always start with a smaller number", live_lines[changed[0]])
        self.assertEqual(p2_lines[cut + 1 : cut + 2], ['"'])
        self.assertEqual("\n".join(p2_lines[cut + 2 : -1]), numeric.answer_format(p2_numeric.bounds_for(numeric_question())[0]))
        self.assertEqual(p2_lines[-1], '"')
        self.assertIn("Percentile 99:", p2)
        self.assertNotIn("Percentile 99:", live)

    def test_the_p2_prompt_never_shows_scientific_notation(self):
        question = numeric_question(low=0.0, high=5_000_000.0)
        _, p2 = self.prompts(question)
        self.assertIn("Probability above 5000000: XX%", p2)
        bounds = numeric.Bounds(0.0, 5e6, False, True)
        reask = numeric.reask_text(("units", "the median 0.00000012 is far away"), bounds, latest=1.5e-7, unit="tonnes")
        for text in (p2, reask, numeric.answer_format(numeric.Bounds(-2.5e7, 1e22, True, True))):
            self.assertIsNone(re.search(r"\d[eE][+-]?\d", text), text[-300:])
        self.assertEqual(numeric.plain_number(5e6), "5000000")
        self.assertEqual(numeric.plain_number(1.5e-7), "0.00000015")
        self.assertEqual(numeric.plain_number(-3.0), "-3")
        self.assertEqual(numeric.plain_number(0.1 + 0.2), "0.3")

    def test_the_p2_template_fits_the_template_allowance(self):
        import main

        question = numeric_question()
        question.question_text = ""
        question.background_info = ""
        question.resolution_criteria = ""
        question.fine_print = ""
        _, p2 = self.prompts(question)
        self.assertLessEqual(estimate_tokens(p2), main.FORECAST_TEMPLATE_TOKENS)


class ParserTests(P2Case):
    OPEN = numeric.Bounds(0.0, 100.0, True, True)

    def test_the_parser_reads_the_last_line_of_each_kind(self):
        text = FINE + "\nPercentile 50: 46\nProbability above 100: 4%\nPercentile 42: 7\nUnit: other words"
        answer = numeric.parse_numeric_answer(text, self.OPEN)
        self.assertIsNone(answer.problem)
        self.assertEqual(answer.stated[50], 46.0)
        self.assertEqual(answer.above, 0.04)
        self.assertEqual(sorted(answer.stated), list(numeric.PERCENTILES))

    def test_the_parser_reads_bullets_bold_quotes_commas_and_currency(self):
        lines = [
            "- **Percentile 1:** -4", "* Percentile 5: $2", "• Percentile 10: 8", "**percentile 20**: 18",
            '"Percentile 35: 30"', "`Percentile 50: 45`", "__Percentile 65__: 58", "PERCENTILE 80: $72.0",
            "Percentile 90: 84 units", "Percentile 95: 94", "Percentile 99: 1,004.5", "- Probability below 0: 3%",
            "**Probability above 100:** 2.5%",
        ]
        answer = numeric.parse_numeric_answer("\n".join(lines), self.OPEN)
        self.assertIsNone(answer.problem)
        self.assertEqual([answer.stated[p] for p in numeric.PERCENTILES],
                         [-4, 2, 8, 18, 30, 45, 58, 72, 84, 94, 1004.5])
        self.assertEqual((answer.below, answer.above), (0.03, 0.025))
        self.assertEqual(numeric.parse_numeric_answer(FINE.replace("Percentile 5: 2", "Percentile 5: -$2"), self.OPEN).stated[5], -2)

    def test_words_of_scale_after_a_number_are_invalid(self):
        for value in ("45 million", "45M", "45 bn", "45k", "45 thousand", "45 to 50", "45 (or 46)"):
            with self.subTest(value=value):
                answer = numeric.parse_numeric_answer(FINE.replace("Percentile 50: 45", f"Percentile 50: {value}"), self.OPEN)
                self.assertEqual(
                    answer.problem,
                    ("invalid", "Percentile 50 has words after its number; give plain numbers in the question's unit"),
                )
        self.assertEqual(numeric.parse_numeric_answer(MISSING, self.OPEN).problem, ("invalid", "Percentile 65 is missing"))

    def test_percent_lines_are_read_as_fractions(self):
        answer = numeric.parse_numeric_answer(FINE.replace("below 0: 3%", "below 0: 0.5%"), self.OPEN)
        self.assertEqual((answer.below, answer.above), (0.005, 0.03))
        closed = numeric.Bounds(0.0, 100.0, False, False)
        answer = numeric.parse_numeric_answer(FINE, closed)
        self.assertEqual((answer.below, answer.above), (None, None))

    def test_a_probability_without_a_percent_sign_is_invalid(self):
        for value, message in (("3", "give each probability as a percent such as 3%"),
                               ("0.03", "give each probability as a percent such as 3%"),
                               ("100%", "a probability beyond a bound must be under 100%"),
                               ("150%", "a probability beyond a bound must be under 100%")):
            with self.subTest(value=value):
                answer = numeric.parse_numeric_answer(FINE.replace("below 0: 3%", f"below 0: {value}"), self.OPEN)
                self.assertEqual(answer.problem, ("invalid", message))

    def test_the_unit_line_is_read_and_never_stored(self):
        answer = numeric.parse_numeric_answer(FINE, self.OPEN)
        self.assertIsNone(answer.problem)
        self.assertNotIn(UNIT, repr(answer))
        note = p2_numeric.member_note(1, result="used", answer=answer)
        self.assertNotIn(UNIT, json.dumps(note))


class AdapterTests(P2Case):
    def test_the_adapter_maps_linear_and_log_questions_to_their_actual_bounds(self):
        bounds, why = p2_numeric.bounds_for(numeric_question(low=-5.0, high=250.0, open_lower=False))
        self.assertEqual((bounds, why), (numeric.Bounds(-5.0, 250.0, False, True, None, None), None))
        bounds, why = p2_numeric.bounds_for(numeric_question(low=1.0, high=1000.0, zero_point=0.0))
        self.assertEqual((bounds.lower, bounds.upper, bounds.zero_point, why), (1.0, 1000.0, 0.0, None))
        self.assertEqual(p2_numeric.bounds_for(numeric_question(cdf_size=101)), (None, "grid"))
        self.assertEqual(
            p2_numeric.bounds_for(numeric_question(kind=DiscreteQuestion, cdf_size=12, low=-0.5, high=10.5)),
            (numeric.Bounds(-0.5, 10.5, True, True, None, 11), None),
        )
        self.assertEqual(p2_numeric.bounds_for(numeric_question(low=1.0, high=100.0, zero_point=5.0)), (None, "bounds"))
        date = DateQuestion(
            question_text="When will the SYNTHETIC event happen?", id_of_post=1, id_of_question=2,
            page_url="https://www.metaculus.com/questions/1/", lower_bound=FIXED_NOW,
            upper_bound=datetime(2027, 12, 28, tzinfo=timezone.utc), open_lower_bound=False, open_upper_bound=True, **COMMON,
        )
        self.assertEqual(p2_numeric.bounds_for(date), (None, "date"))
        # The bot's grid is the library's: P2's CDF lies on the same x-axis as a live CDF.
        question = numeric_question(low=1.0, high=1000.0, zero_point=0.0)
        values = guardrails.grid_locations(question, 201)
        self.assertAlmostEqual(values[0], 1.0)
        self.assertAlmostEqual(values[-1], 1000.0)
        grid = numeric.Grid(p2_numeric.bounds_for(question)[0])
        for i in (0, 37, 100, 163, 200):
            self.assertAlmostEqual(grid.value(i / 200), values[i], places=6)

    def test_dates_conditionals_and_the_cheaper_path_stay_on_todays_path(self):
        import main

        bot = self.bot("true", publish=False)
        self.assertIsNotNone(bot._p2_question_bounds(numeric_question()))
        conditional = numeric_question()
        conditional.conditional_type = "child"
        self.assertIsNone(bot._p2_question_bounds(conditional))
        token = main._degraded.set(True)
        try:
            self.assertIsNone(bot._p2_question_bounds(numeric_question()))
        finally:
            main._degraded.reset(token)
        binary = BinaryQuestion(question_text="Will it?", id_of_post=5, id_of_question=6,
                                page_url="https://www.metaculus.com/questions/5/", **COMMON)
        self.assertIsNone(bot._p2_question_bounds(binary))
        off = self.bot("false", publish=False)
        self.assertIsNone(off._p2_question_bounds(numeric_question()))


class FlowTests(P2Case):
    def test_a_p2_answer_is_posted_with_its_floors(self):
        bot, _, [forecast], [comment] = self.run_one("true", script := Script())
        self.assertEqual(script.calls, [("first", 1)])
        grid = numeric.Grid(numeric.Bounds(0.0, 100.0, True, True))
        stated = numeric.parse_numeric_answer(FINE, grid.bounds)
        points = numeric.with_tails(stated.stated, grid.bounds, below=stated.below, above=stated.above)
        expected = numeric.to_submission_p2(numeric.cdf_from_percentiles(points, grid), grid)
        self.assertEqual(len(forecast["continuous_cdf"]), 201)
        for got, want in zip(forecast["continuous_cdf"], expected):
            self.assertAlmostEqual(got, want, places=9)

    def test_the_reask_is_three_messages_and_at_most_one(self):
        seen = []
        real = self.models.acompletion

        async def spy(messages, **kwargs):
            seen.append(messages)
            return await real(messages, **kwargs)

        general_llm.acompletion = spy
        _, _, [forecast], _ = self.run_one("true", script := Script(first=MISSING, again=EQUAL))
        self.assertEqual([k for k, _ in script.calls], ["first", "again", "live"])
        reasks = [m for m in seen if "There is a problem with your answer:" in str(m[-1].get("content"))]
        self.assertEqual(len(reasks), 1)
        self.assertEqual([m["role"] for m in reasks[0]], ["user", "assistant", "user"])
        self.assertEqual(reasks[0][1]["content"], MISSING)
        self.assertTrue(reasks[0][2]["content"].startswith("There is a problem with your answer: Percentile 65 is missing."))

    def test_a_late_run_makes_no_p2_call(self):
        bot = self.bot("true")
        bot._p2_late = lambda: True
        _, _, [forecast], [comment] = self.run_one("true", script := Script(), bot=bot)
        self.assertEqual([k for k, _ in script.calls], ["live"])
        record = self.sealed_records()[-1]
        self.assertEqual([(m["result"], m["reason"]) for m in record["p2"]["members"]], [("skipped", "late")])

    def test_p2_runs_on_the_first_try_only_and_never_on_a_retry(self):
        live = {1: "SYNTHETIC: no percentiles here."}
        script = Script(first=MISSING, again=MISSING, live=live)
        answers = iter(["SYNTHETIC: no percentiles here.", LIVE, LIVE, LIVE])
        script.answers["live"] = None

        def live_then_fine(model, prompt, n):
            if "Percentile 99:" in prompt:
                return script(model, prompt, n)
            script.calls.append(("live", 1))
            return next(answers)

        self.models.forecast_answer = live_then_fine
        bot = self.bot("true")
        [report] = run_virtual(asyncio.wait_for(bot.forecast_questions([numeric_question()], return_exceptions=True),
                                                RUN_LIMIT_SECONDS), VirtualTimeLoop())
        self.assertNotIsInstance(report, BaseException, repr(report))
        kinds = [k for k, _ in script.calls]
        self.assertEqual(kinds[:2], ["first", "again"])
        self.assertNotIn("first", kinds[2:])
        self.assertNotIn("again", kinds[2:])
        self.assertGreaterEqual(kinds.count("live"), 2)

    def test_a_failed_p2_call_stands_p2_down_for_the_run(self):
        bot = self.bot("true")
        _, _, [first_forecast], _ = self.run_one("true", script := Script(first=RuntimeError("SYNTHETIC failure")), bot=bot)
        self.assertIsNotNone(bot._p2_stood_down)
        self.assertEqual(script.count("first"), 1)
        details = [a.detail for a in self.p2_alerts(bot)]
        self.assertEqual(len(details), 1)
        self.assertRegex(details[0], r"^P2 stood down for the run after a failed call \(\w+\)$")
        # The next question makes no P2 call at all.
        self.run_one("true", script2 := Script(first=FINE), numeric_question(91002), bot=bot)
        self.assertEqual([k for k, _ in script2.calls], ["live"])
        record = self.sealed_records()[-1]
        self.assertEqual(record["p2"]["members"][0]["reason"], "stood_down")
        self.assertEqual(self.sealed_records()[-2]["p2"]["members"][0]["reason"], "call")

    def test_a_cap_refusal_goes_to_the_ladder_without_standing_down(self):
        bot = self.bot("true")

        async def refused(prompt):
            raise SpendCapReached("SYNTHETIC: the cap has no room")

        bot._p2_ask = refused
        _, _, [forecast], _ = self.run_one("true", script := Script(), bot=bot)
        self.assertIsNone(bot._p2_stood_down)
        self.assertEqual([k for k, _ in script.calls], ["live"])
        self.assertEqual(self.sealed_records()[-1]["p2"]["members"][0]["reason"], "cap")
        self.assertEqual([a.detail for a in self.p2_alerts(bot)], ["member 1: cap"])

    def test_an_empty_p2_answer_goes_to_the_ladder(self):
        bot = self.bot("true")
        _, _, [forecast], _ = self.run_one("true", script := Script(first="   "), bot=bot)
        self.assertIsNone(bot._p2_stood_down)
        self.assertEqual(self.sealed_records()[-1]["p2"]["members"][0]["reason"], "empty")
        self.assertEqual(script.calls[-1][0], "live")

    def test_cancellation_passes_through(self):
        bot = self.bot("true")

        async def cancelled(prompt):
            raise asyncio.CancelledError

        bot._p2_ask = cancelled
        with self.assertRaises(asyncio.CancelledError):
            run_virtual(bot._p2_member(1, numeric_question(), "SYNTHETIC research."), VirtualTimeLoop())

    def test_each_of_the_four_refusals_ends_in_the_live_paths_cdf(self):
        cases = {
            "almost all beyond the bounds": (1, MOSTLY_ABOVE, MOSTLY_ABOVE, "floors"),
            "eleven equal values given twice": (1, EQUAL, EQUAL, "invalid"),
            "a median ten widths beyond, given twice": (1, UNITS, UNITS, "units"),
            "every member dropped": (2, EQUAL, EQUAL, "invalid"),
        }
        for name, (ensemble, first, again, reason) in cases.items():
            with self.subTest(name):
                _, _, [off_forecast], [off_comment] = self.run_one(None, Script(first=None), ensemble=ensemble)
                bot, _, [on_forecast], [on_comment] = self.run_one("true", script := Script(first=first, again=again),
                                                                   ensemble=ensemble)
                self.assertEqual(json.dumps(on_forecast, sort_keys=True), json.dumps(off_forecast, sort_keys=True))
                self.assertEqual(self.rule_line(on_comment), self.rule_line(off_comment))
                self.assertEqual(script.count("again"), ensemble)
                record = self.sealed_records()[-1]
                self.assertEqual({m["reason"] for m in record["p2"]["members"]}, {reason})
                self.assertFalse(record["p2"]["used"])

    def test_a_contradicting_tail_is_reasked_in_the_wiring(self):
        _, _, [forecast], [comment] = self.run_one("true", script := Script(first=TAIL_CONTRADICTS, again=FINE))
        self.assertEqual([k for k, _ in script.calls], ["first", "again"])
        [member] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((member["asked_again"], member["first_problem"], member["result"]), (True, "invalid", "used"))
        self.assertIn("eleven percentiles", self.rule_line(comment))

    def test_a_valid_first_answer_with_only_a_range_problem_survives_a_bad_reask(self):
        wide = p2_answer([-4, 2, 8, 18, 30, 101, 110, 120, 130, 140, 150], above="60%")
        _, _, [forecast], [comment] = self.run_one("true", script := Script(first=wide, again=MISSING))
        self.assertEqual([k for k, _ in script.calls], ["first", "again"])
        [member] = self.sealed_records()[-1]["p2"]["members"]
        self.assertEqual((member["first_problem"], member["result"]), ("range", "used"))
        self.assertEqual(member["stated"][-1], [99, 150.0])


class GuardedClassTests(P2Case):
    def distribution(self, cdf, even_floor):
        question = numeric_question()
        return p2_numeric.p2_distribution(cdf, question, even_floor=even_floor, member_heights=list(cdf))

    def test_a_p2_forecast_is_held_by_its_own_guarded_class_and_passes_through_guard_numeric(self):
        share = numeric.even_share(0.01)
        # Steps of share / 200 but for one: P2's floor holds; the live check (5% / 200) would refuse it.
        cdf = [0.02 + share * i / 200 for i in range(100)] + [0.02 + share * i / 200 + 0.15 for i in range(100, 201)]
        cdf = [round(v, 10) for v in cdf]
        made = self.distribution(cdf, 0.01)
        self.assertIsInstance(made, guardrails.P2NumericDistribution)
        self.assertEqual(made.even_floor, share)
        self.assertIs(guardrails.guard_numeric(made), made)
        self.assertIs(guardrails.apply_guardrails(made), made)
        self.assertEqual([p.percentile for p in made.get_cdf()], cdf)
        with self.assertRaises(ValueError):
            guardrails.check_cdf(cdf, open_lower=True, open_upper=True)

    def test_the_guarded_class_refuses_a_cdf_under_its_floor(self):
        share = numeric.even_share(0.01)
        thin = [round(0.02 + share * i / 200 * 0.9, 10) for i in range(200)] + [0.9]
        with self.assertRaises(ValueError):
            self.distribution(thin, 0.01)
        low_tail = [round(0.01 + 0.5 * i / 200, 10) for i in range(201)]
        with self.assertRaises(ValueError):
            self.distribution(low_tail, 0.01)
        with self.assertRaises(ValueError):
            guardrails.check_p2_cdf([0.0, 0.5, 0.9], open_lower=False, open_upper=False, even_floor=0.01)


class CombinationTests(P2Case):
    def test_members_combine_by_their_mean_and_the_floors_apply_once(self):
        _, _, [forecast], [comment] = self.run_one("true", Script(first={1: FINE, 2: OTHER_FINE}), ensemble=2)
        grid = numeric.Grid(numeric.Bounds(0.0, 100.0, True, True))
        heights = []
        for text in (FINE, OTHER_FINE):
            answer = numeric.parse_numeric_answer(text, grid.bounds)
            points = numeric.with_tails(answer.stated, grid.bounds, below=answer.below, above=answer.above)
            heights.append(numeric.cdf_from_percentiles(points, grid))
        expected = numeric.to_submission_p2(numeric.mixture(heights), grid)
        for got, want in zip(forecast["continuous_cdf"], expected):
            self.assertAlmostEqual(got, want, places=9)
        self.assertIn("the mean of 2 independent forecasts from", self.rule_line(comment))
        record = self.sealed_records()[-1]
        self.assertTrue(record["p2"]["used"])
        self.assertEqual([m["result"] for m in record["p2"]["members"]], ["used", "used"])

    def test_a_mixed_ensemble_uses_todays_combination(self):
        _, _, [off_forecast], [off_comment] = self.run_one(None, Script(first=None), ensemble=2)
        bot, _, [forecast], [comment] = self.run_one("true", Script(first={1: FINE, 2: EQUAL}, again={2: EQUAL}), ensemble=2)
        self.assertEqual(self.rule_line(comment), self.rule_line(off_comment))
        guardrails.check_cdf(forecast["continuous_cdf"], open_lower=True, open_upper=True)
        record = self.sealed_records()[-1]
        self.assertFalse(record["p2"]["used"])
        self.assertEqual([m["result"] for m in record["p2"]["members"]], ["used", "fell_back"])

    def test_the_comment_states_p2s_rule_and_a_fallback_keeps_todays(self):
        _, _, _, [comment] = self.run_one("true", Script())
        self.assertRegex(
            self.rule_line(comment),
            r"^\*How the final prediction was made\*: 1 forecast from \S+, from eleven percentiles and its chance "
            r"beyond each open bound, submitted as its cumulative distribution, with 5% of the probability spread "
            r"evenly over the range and at least 2% below it and 2% above it\.$",
        )
        closed = numeric_question(91003, open_lower=False, open_upper=False)
        _, _, _, [comment] = self.run_one("true", Script(first=p2_answer(FINE_VALUES[1:-1] + [100, 100], below=None, above=None).replace("Percentile 1: 2", "Percentile 1: 0")), closed)
        self.assertTrue(self.rule_line(comment).endswith(
            "from eleven percentiles, submitted as its cumulative distribution, with 5% of the probability spread "
            "evenly over the range."), self.rule_line(comment))
        _, _, _, [off_comment] = self.run_one(None, Script(first=None))
        _, _, _, [fell_back] = self.run_one("true", Script(first=EQUAL, again=EQUAL))
        self.assertEqual(self.rule_line(fell_back), self.rule_line(off_comment))

    def test_p2_models_stay_out_of_the_comments_llm_line(self):
        _, _, _, [off_comment] = self.run_one(None, Script(first=None))
        _, _, _, [on_comment] = self.run_one("true", Script())
        self.assertEqual(self.llms_line(on_comment), self.llms_line(off_comment))
        self.assertNotIn("p2", self.llms_line(on_comment))


class LedgerTests(P2Case):
    def test_the_ledger_note_holds_numbers_and_codes_only(self):
        self.run_one("true", Script(first=TAIL_CONTRADICTS, again=FINE))
        record = self.sealed_records()[-1]
        note = record["p2"]
        self.assertEqual(set(note), {"version", "mode", "even_floor", "answer", "used", "cdf", "members"})
        self.assertEqual((note["version"], note["mode"], note["answer"], note["used"], note["cdf"]),
                         (1, "on", "percentiles", True, None))
        self.assertEqual(note["even_floor"], 0.05)
        [member] = note["members"]
        self.assertEqual(set(member), {"member", "stated", "pmf", "below", "above", "asked_again", "first_problem",
                                       "result", "reason"})
        self.assertEqual(member["stated"], [[p, float(v)] for p, v in zip(numeric.PERCENTILES, FINE_VALUES)])
        self.assertEqual((member["below"], member["above"]), (0.03, 0.03))
        text = json.dumps(note)
        for words in (TITLE, UNIT, "SYNTHETIC", "contradicts", "Percentile"):
            self.assertNotIn(words, text)

    def test_a_finished_question_leaves_no_p2_note_in_the_bot(self):
        """
        P2's notes are dropped at the end of each question, so none can reach a later forecast of the same
        question in the run (P2's trial merge, survivor T50 of 21 December 2026): one used, one fallen back.
        """
        for name, script in (("used", Script()), ("fell back", Script(first=UNITS, again=UNITS))):
            with self.subTest(name):
                bot = self.bot("true", ensemble=3)
                kept = []
                real = bot._p2_keep_note

                def keep(question, note, real=real, kept=kept):
                    kept.append(question.id_of_question)
                    real(question, note)

                bot._p2_keep_note = keep
                self.run_one("true", script, bot=bot)
                self.assertEqual(sorted(set(kept)), [91001])
                self.assertIn("p2", self.sealed_records()[-1])
                self.assertEqual(bot._p2_notes, {})

    def test_an_off_record_has_no_p2_field(self):
        self.run_one(None, Script(first=None))
        record = self.sealed_records()[-1]
        self.assertNotIn("p2", record)
        self.assertEqual(set(record), {*sl.RECORD_FIELDS, *sl.RECORD_EXTRA_FIELDS})

    def test_an_optional_record_field_is_sealed_and_revealed(self):
        from ledger import ledger_entry

        from support import FAKE_LEDGER_KEY

        note = p2_numeric.question_note("on", 0.01, [p2_numeric.member_note(1, result="fell_back", reason="units")], used=False)
        entry = ledger_entry(question_id=7, final_forecast={"continuous_cdf": [0.0, 1.0]}, context={"p2": note},
                             run_mode="x")
        self.assertEqual(entry["p2"], note)
        self.assertEqual(sl.OPTIONAL_RECORD_FIELDS, ("p2", "parity"))
        bare = ledger_entry(question_id=7, final_forecast={}, context={}, run_mode="x")
        self.assertNotIn("p2", bare)
        self.assertEqual(set(entry) - set(bare), {"p2"})
        sealed = sl.seal_entry(entry, FAKE_LEDGER_KEY)
        opened = sl.open_box(sealed.line["seal_sha256"], sealed.box_line["box"], FAKE_LEDGER_KEY)
        self.assertEqual(opened["p2"], note)
        self.assertEqual(list(sealed.record)[-3:], ["p2", "option_count", "salt"])
        self.assertEqual(list(sl.record_for(bare, sealed.record["salt"])), [*sl.RECORD_FIELDS, *sl.RECORD_EXTRA_FIELDS])
        reveal = sl.reveal_line_for(sealed.line, opened, FIXED_NOW)
        sl.verify_reveal(sealed.line, reveal)
        self.assertEqual(reveal["record"]["p2"], note)


class SpendTests(P2Case):
    def test_the_worst_case_grows_by_one_reask_a_member_only_when_on(self):
        import main

        question = numeric_question()
        binary = BinaryQuestion(question_text="Will it?", id_of_post=5, id_of_question=6,
                                page_url="https://www.metaculus.com/questions/5/", **COMMON)
        for ensemble in (1, 3):
            with self.subTest(ensemble=ensemble):
                bots = {mode: self.bot(mode, ensemble=ensemble, publish=False) for mode in ("false", "shadow", "true")}
                model = main.DEFAULT_FORECASTER
                cost = {mode: bot._worst_case_question_cost(question, model) for mode, bot in bots.items()}
                self.assertEqual(cost["shadow"], cost["false"])
                tokens = estimate_tokens(bots["true"]._get_research_prompt(question, bots["true"].get_llm("researcher"))
                                         + question.background_info)
                one = worst_case_call_cost(
                    model,
                    tokens + -(-main.RESEARCH_MAX_TOKENS * 4 // 3) + main.FORECAST_TEMPLATE_TOKENS
                    + -(-main.FORECASTER_MAX_TOKENS * 4 // 3),
                    main.FORECASTER_MAX_TOKENS,
                )
                self.assertEqual(cost["true"] - cost["false"], ensemble * one)
                self.assertGreater(one, Decimal(0))
                self.assertEqual(bots["true"]._worst_case_question_cost(binary, model),
                                 bots["false"]._worst_case_question_cost(binary, model))
                self.assertEqual(bots["true"]._question_reservation(question), bots["false"]._question_reservation(question))

    def test_the_worst_case_holds_the_reask_and_the_searches_when_p2_and_asknews_are_both_on(self):
        """
        main.py's _worst_case_question_cost keeps one total: P2's re-ask, then the AskNews source's searches. With
        both on, each side's amount is in it, and P2's re-ask, whose prompt holds the research, is priced with the
        AskNews tokens as every other call that reads the research is (_p2_reask_cost).
        """
        import asknews_source
        import main
        from test_asknews_source import CLIENT_ID, SECRET, FakeAskNews

        def bot_with(mode, news, ensemble):
            self.set_env(GLASS_EARTH_ASKNEWS="true" if news else "false", ASKNEWS_CLIENT_ID=CLIENT_ID,
                         ASKNEWS_SECRET=SECRET, GLASS_EARTH_ASKNEWS_USD_PER_CALL="0.01")
            fake = FakeAskNews(lambda: 0.0)
            real, asknews_source._sdk_for = asknews_source._sdk_for, (lambda credentials: fake)
            self.addCleanup(setattr, asknews_source, "_sdk_for", real)
            bot = self.bot(mode, ensemble=ensemble, publish=False)
            self.assertEqual(bot._asknews is not None, news)
            return bot

        question = numeric_question()
        model = main.DEFAULT_FORECASTER
        for ensemble in (1, 3):
            with self.subTest(ensemble=ensemble):
                cost = {
                    (mode, news): bot_with(mode, news, ensemble)._worst_case_question_cost(question, model)
                    for mode in ("false", "true") for news in (False, True)
                }
                p2_adds = cost[("true", False)] - cost[("false", False)]
                news_adds = cost[("false", True)] - cost[("false", False)]
                self.assertGreater(p2_adds, Decimal(0))
                self.assertGreater(news_adds, Decimal(0))
                # Both on: each side's amount, once, and the news tokens of one re-ask a member.
                price, _ = price_for(model).per_token(0)
                reask_news = ensemble * asknews_source.most_tokens() * price
                self.assertGreater(reask_news, Decimal(0))
                self.assertEqual(cost[("true", True)] - cost[("false", True)], p2_adds + reask_news)
                self.assertEqual(cost[("true", True)] - cost[("true", False)], news_adds + reask_news)

    def test_the_alert_on_a_fallback_holds_no_numbers(self):
        bot, _, _, _ = self.run_one("true", Script(first=UNITS, again=UNITS))
        [alert] = self.p2_alerts(bot)
        self.assertEqual(alert.detail, "member 1: units")
        self.assertEqual(alert.level, "warning")
        self.assertNotIn("1500", alert.text())


class ShadowTests(P2Case):
    """
    The shadow on its own allowance (P2 shadow design (B)): P2 is asked after the run's last live forecast, in the
    pass (GlassEarthBot.p2_shadow_pass), and its note goes in a record apart (forecasts/p2_shadow.jsonl), never in
    the live record. Changed on purpose from the shadow inside the question, whose note was in the live record and
    which gave way to the daily cap's room ("room").
    """

    def test_shadow_never_posts_p2_and_keeps_todays_comment_line(self):
        _, _, [off_forecast], [off_comment] = self.run_one(None, Script(first=None))
        bot, _, [forecast], [comment], line = self.run_shadow(script := Script())
        self.assertEqual(json.dumps(forecast, sort_keys=True), json.dumps(off_forecast, sort_keys=True))
        self.assertEqual(self.rule_line(comment), self.rule_line(off_comment))
        self.assertEqual([k for k, _ in script.calls], ["live", "first"])
        live = self.sealed_records()[-1]
        self.assertNotIn("p2", live)
        [record] = self.shadow_records()
        # The live record, word for word, with P2's note added (salt and time aside).
        self.assertEqual(
            {k: v for k, v in record.items() if k not in ("p2", "salt", "recorded_at_utc")},
            {k: v for k, v in live.items() if k not in ("salt", "recorded_at_utc")},
        )
        note = record["p2"]
        self.assertEqual((note["mode"], note["used"]), ("shadow", True))
        self.assertEqual(len(note["cdf"]), 201)
        grid = numeric.Grid(numeric.Bounds(0.0, 100.0, True, True))
        self.assertEqual(numeric.check_site_limits(note["cdf"], grid.bounds), None)
        self.assertEqual(bot._p2_shadow_counts, {"asked": 1, "used": 1, "recorded": 1})
        self.assertEqual(self.p2_alerts(bot), [])
        self.assertTrue(line.startswith("P2 shadow: 1 member(s) asked, 1 would have been used, 0 fell back, 0 skipped;"))

    def test_shadow_skips_a_member_its_allowance_cannot_hold(self):
        bot = self.bot("shadow", allowance="50.00")
        bot._p2_reask_cost = lambda model, tokens: Decimal("1000")
        _, _, [forecast], _, line = self.run_shadow(script := Script(), bot=bot)
        self.assertEqual([k for k, _ in script.calls], ["live"])
        self.assertEqual(bot._p2_shadow_counts["skipped"], 1)
        self.assertEqual(bot._p2_shadow_skips, {"allowance": 1})
        self.assertIn("1 skipped (allowance: 1); 0 of 1 question(s) recorded", line)
        # No member asked: no record, which would only repeat the live forecast.
        self.assertEqual(self.shadow_records(), [])

    def test_shadow_gives_way_when_its_window_has_closed(self):
        bot, _, _, _, line = self.run_shadow(
            script := Script(),
            start_by=FIXED_NOW - timedelta(minutes=1),
            stop_at=FIXED_NOW + timedelta(minutes=4),
        )
        self.assertEqual([k for k, _ in script.calls], ["live"])
        self.assertEqual(
            line,
            "P2 shadow: no pass in this run (1 question(s) handed over): its window closed at 08:59 UTC, 8 minutes "
            "before the next scheduled forecast run.",
        )
        self.assertEqual(self.shadow_records(), [])

    def test_shadow_failures_are_notes_not_alerts(self):
        bot, _, [forecast], _, _ = self.run_shadow(Script(first=RuntimeError("SYNTHETIC failure")))
        self.assertEqual(self.p2_alerts(bot), [])
        self.assertEqual(bot.alerts.alerts, [])
        note = self.shadow_records()[-1]["p2"]
        self.assertEqual(note["members"][0]["reason"], "call")
        self.assertFalse(note["used"])
        # A failed shadow call stands P2 down for the pass and never reaches the live meter.
        self.assertEqual(bot._p2_stood_down, "RuntimeError")
        self.assertEqual(bot.meter.rested, {})
        self.assertFalse(bot.meter.is_rested(bot._p2_llms["forecaster_default"].model))
        bot2, _, _, _, _ = self.run_shadow(Script(first=EQUAL, again=EQUAL))
        self.assertEqual(self.p2_alerts(bot2), [])
        self.assertEqual(self.shadow_records()[-1]["p2"]["members"][0]["reason"], "invalid")
