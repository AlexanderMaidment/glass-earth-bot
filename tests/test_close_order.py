"""
The order the bot forecasts in: the question that closes soonest comes first,
and one that closes during the run costs nothing. Questions, models and costs are
all SYNTHETIC.
"""

import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

import main
from main import _close_time_utc, soonest_to_close_first
from test_bot_batch import TournamentWorkflowBatchTests, binary_post

NOW = datetime.now(timezone.utc)


def question(name, close_time):
    return SimpleNamespace(name=name, close_time=close_time)


class SoonestToCloseFirst(unittest.TestCase):
    def names(self, *questions):
        return [q.name for q, _ in soonest_to_close_first([(q, "first forecast") for q in questions])]

    def test_the_least_time_left_comes_first(self):
        late, soon, mid = (question(n, NOW + timedelta(minutes=m)) for n, m in (("late", 170), ("soon", 5), ("mid", 60)))
        self.assertEqual(self.names(late, mid, soon), ["soon", "mid", "late"])

    def test_no_known_close_comes_last_and_ties_keep_their_order(self):
        when = NOW + timedelta(hours=1)
        listed = [question("none", None), question("a", when), question("b", when), question("c", NOW + timedelta(minutes=1))]
        self.assertEqual(self.names(*listed), ["c", "a", "b", "none"])

    def test_a_close_time_with_no_zone_is_read_as_utc(self):
        naive = question("naive", datetime(2026, 12, 1, 3, 0))
        self.assertEqual(_close_time_utc(naive), datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc))
        other = question("other", datetime(2026, 12, 1, 2, 0, tzinfo=timezone.utc))
        self.assertEqual(self.names(naive, other), ["other", "naive"])

    def test_the_reason_stays_with_its_question(self):
        a, b = question("a", NOW + timedelta(hours=2)), question("b", NOW + timedelta(hours=1))
        self.assertEqual([r for _, r in soonest_to_close_first([(a, "for a"), (b, "for b")])], ["for b", "for a"])


class InTheBot(TournamentWorkflowBatchTests):
    """The real batch, with Metaculus's newest-first listing and close times that run the other way."""

    def setUp(self):
        super().setUp()
        self.posts = [binary_post(n) for n in range(1, 11)]

    def serve(self, minutes):
        for post, m in zip(self.posts, minutes):
            close = (datetime.now(timezone.utc) + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
            post["question"]["scheduled_close_time"] = close
        self.metaculus.posts_page = {"next": None, "previous": None, "results": self.posts}

    def test_the_listing_is_forecast_by_close_time(self):
        self.serve([600 - 30 * n for n in range(10)])  # the first listed closes last
        self.run_workflow()
        self.assertEqual([f["question"] for f in self.metaculus.forecasts()], [70000 + n for n in range(10, 0, -1)])

    def test_the_cap_drops_the_questions_with_the_most_time_left(self):
        # US$1.30 leaves forecast runs US$1.00 (US$0.30 of the cap is kept
        # for side runs, spend.py): room for seven of the ten.
        self.set_env(GLASS_EARTH_DAILY_CAP_USD="1.30")
        # Four days out, so the result does not depend on the time of day the
        # test runs at: a question that closes before the cap resets (00:00
        # UTC, plus a margin) is forecast on the cheaper path and not dropped
        # (tests/test_degrade.py), and with closes 5 to 10 hours out that was
        # true or false by the hour. It passed only from 17:00 to 24:00 UTC.
        self.serve([6000 - 30 * n for n in range(10)])
        self.run_workflow()
        self.assertEqual([f["question"] for f in self.metaculus.forecasts()], [70000 + n for n in range(10, 3, -1)])

    def test_a_question_that_closes_during_the_run_is_not_paid_for(self):
        self.serve([60] * 10)
        with mock.patch.object(main, "_closed_since", lambda q, started, now: q.id_of_question == 70004):
            self.run_workflow()
        self.assertNotIn(70004, [f["question"] for f in self.metaculus.forecasts()])
        self.assertFalse([r for r in self.spend_records() if r["question_id"] == 70004])
        self.assertEqual(len(self.metaculus.forecasts()), 9)

    def test_an_open_question_with_an_old_close_time_is_still_forecast(self):
        self.serve([-60] + [60] * 9)
        self.run_workflow()
        self.assertEqual(len(self.metaculus.forecasts()), 10)


class ClosedDuringTheRun(unittest.TestCase):
    def test_only_a_close_between_the_start_and_now_counts(self):
        started, now = NOW - timedelta(minutes=10), NOW
        for minutes, closed in ((-11, False), (-10, False), (-9, True), (0, True), (1, False)):
            with self.subTest(minutes=minutes):
                self.assertEqual(main._closed_since(question("q", NOW + timedelta(minutes=minutes)), started, now), closed)
        self.assertFalse(main._closed_since(question("q", None), started, now))


# The inherited tests belong to test_bot_batch.py and run there.
for _name in [n for n in dir(TournamentWorkflowBatchTests) if n.startswith("test_")]:
    if _name not in InTheBot.__dict__:
        setattr(InTheBot, _name, None)
del TournamentWorkflowBatchTests

if __name__ == "__main__":
    unittest.main()
