"""
Alex's rulings of 20 Dec 2026 on parity (parity.py), each pinned by tests
named for its number in the lead's report:

- 11: the allowance (the busiest day minus those done today) counts every
  run and every tournament in the spend log.
- 14: a low-value question holds back both reserves, their sum.

Fakes only: no network, no real clock, no money.
"""

from __future__ import annotations

from decimal import Decimal

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import parity
from parity_fakes import ParityTestCase, binary, history_lines, write_history


class Ruling14BothReservesTests(ParityTestCase):
    def test_ruling_14_the_room_is_what_is_left_after_both_reserves_added(self):
        # (c) The checker's example: cap 10.00, committed 6.50, worst case 0.20, parity's reserve 2.00 and
        # the high-value reserve 1.50. The larger alone leaves 1.30, room for five draws and the old
        # forecast. Both leave -0.20: today's single call.
        room = parity.room_after_reserves(
            cap=Decimal("10.00"),
            committed=Decimal("6.50"),
            worst_case=Decimal("0.20"),
            reserve=Decimal("2.00"),
            kept=Decimal("1.50"),
        )
        self.assertEqual(room, Decimal("-0.20"))
        self.assertEqual(self.plan(room=room).level, parity.LEVEL_SINGLE)

    def test_ruling_14_a_low_value_question_holds_back_the_high_value_reserve_on_top_of_paritys(self):
        # The busiest day had 10 questions at 0.20: parity's reserve is 10 x 0.20 = 2.00 (c), more than the
        # 1.50 kept for high-value questions, so with the larger alone the 1.50 would change nothing.
        plans = {}
        for kept in ("0", "1.50"):
            self.tearDown()
            self.setUp()
            write_history(history_lines("2026-12-20", 10, "0.20"))
            self.forecast(self.parity_bot(cap="50.00", reserve=kept), [binary(1)])
            plans[kept] = self.notes()[90001]["plan"]
        self.assertEqual(Decimal(plans["0"]["room_usd"]) - Decimal(plans["1.50"]["room_usd"]), Decimal("1.50"))
        for kept, plan in plans.items():
            self.assertEqual(Decimal(plan["reserve_usd"]), Decimal("2.00"))
            # The note says what was kept back, so its room adds up.
            self.assertEqual(Decimal(plan["high_value_reserve_usd"]), Decimal(kept))

    def test_ruling_14_a_high_value_question_keeps_back_parity_reserve_only(self):
        write_history(history_lines("2026-12-20", 10, "0.20"))
        self.forecast(self.parity_bot(cap="50.00", reserve="1.50"), [binary(1, slug="fall-futureeval-2026")])
        plan = self.notes()[90001]["plan"]
        self.assertEqual((Decimal(plan["reserve_usd"]), Decimal(plan["high_value_reserve_usd"])), (Decimal("2.00"), Decimal("0")))
