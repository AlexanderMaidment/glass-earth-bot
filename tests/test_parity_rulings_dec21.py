"""
Alex's rulings of 21 Dec 2026 on parity (parity.py, GLASS_EARTH_PARITY), by
their numbers in his answers of that day
(research/bot/MONDAY_RULINGS_2026-12-21.md in the desk). The tests of each
ruling carry its number in their names. Everything runs on fakes: no
network, no real clock, no money. All questions, answers and costs are
SYNTHETIC.
"""

from __future__ import annotations

from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
from parity_fakes import ParityTestCase, binary, choice

OPUS = "openrouter/anthropic/claude-opus-5.5"


class Ruling4DrawSettingsTests(ParityTestCase):
    """(rule) "Lower the draws' effort to high (what the template's evidence used) and set max_tokens to 16,000." """

    def test_ruling_4_every_draw_asks_for_effort_high_and_at_most_16000_tokens(self):
        import main

        self.assertEqual(main.PARITY_DRAW_MAX_TOKENS, 16000)
        self.assertEqual(set(parity.DRAW_EFFORT.values()), {"high"})
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1), choice(1)])
        draws = self.fakes.of("draw")
        self.assertEqual(len(draws), 10)
        for draw in draws:
            self.assertEqual(
                (draw["model"], draw["kwargs"]["max_tokens"], draw["kwargs"]["extra_body"]),
                (OPUS, 16000, {"reasoning": {"effort": "high"}}),
            )
            # The effort goes in the request body only, where litellm does not rewrite it.
            self.assertNotIn("reasoning_effort", draw["kwargs"])

    def test_ruling_4_todays_single_call_keeps_its_10000_tokens_and_asks_for_no_effort(self):
        import main

        self.assertEqual(main.FORECASTER_MAX_TOKENS, 10000)
        # With parity on: the unposted single forecast beside the draws.
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        [old] = self.fakes.of("forecast")
        self.assertEqual(old["kwargs"]["max_tokens"], 10000)
        self.assertNotIn("extra_body", old["kwargs"])
        self.assertNotIn("reasoning_effort", old["kwargs"])
        # With parity off: the posted single forecast.
        self.tearDown()
        self.setUp()
        self.forecast(self.parity_bot(on=False), [binary(1)])
        [posted] = self.fakes.of("forecast")
        self.assertEqual(posted["kwargs"]["max_tokens"], 10000)
        self.assertNotIn("extra_body", posted["kwargs"])
        self.assertEqual(self.fakes.of("draw"), [])

    def test_ruling_4_every_worst_case_of_a_draw_follows_from_the_16000_tokens(self):
        import main
        from spend import price_for

        bot = self.parity_bot()
        question = binary(1)
        draw_worst = bot._forecast_worst(question, bot.parity.model, main.PARITY_DRAW_MAX_TOKENS)
        old_worst = bot._forecast_worst(question, main.DEFAULT_FORECASTER, main.FORECASTER_MAX_TOKENS)
        # (c) The draw's own call is dearer by 6,000 more tokens out at the model's listed price; its
        # parsing reads a longer answer, so it is dearer too.
        output_price = price_for(OPUS).completion
        self.assertGreater(draw_worst - old_worst, 6000 * output_price)
        self.assertEqual((draw_worst, old_worst), (Decimal("0.3851404"), Decimal("0.2603404")))
        # The plan and the gate count that worst case, and the model's own limit is the same number.
        self.forecast(bot, [question])
        plan = self.notes()[90001]["plan"]
        self.assertEqual(plan["draw_worst_case_usd"], "0.3851404")
        self.assertEqual(bot._parity_llm.max_output_tokens, 16000)
        self.assertEqual(bot._parity_llm.litellm_kwargs["max_tokens"], 16000)

    def test_ruling_4_the_run_and_the_record_name_effort_high(self):
        settings = parity.settings_from_env({parity.PARITY_ENV: "true"})
        self.assertIn("at reasoning effort high", settings.describe())
        self.forecast(self.parity_bot(max_usd="5.00"), [binary(1)])
        self.assertEqual(self.notes()[90001]["effort"], "high")
