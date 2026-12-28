"""
Comments that did not reach Metaculus, and read-back (comments.py, ledger.py,
main.py): a failed comment never fails its question; it is tried again at the
end of the run, then kept sealed for the next run, and every step is an
alert. Read-back is off unless switched on, and what it cannot read never
posts a comment twice. All questions, answers and replies are SYNTHETIC;
nothing reaches the network.
"""

import contextlib
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import comments
import main
from comments import PendingComments, open_comment, seal_comment
from sealed_ledger import SealError, append_json_line
from support import ACCOUNT_DETAIL, FAKE_LEDGER_KEY, FAKE_LEDGER_KEY_TEXT, OWN_ID, OfflineTestCase
from test_bot_batch import binary_post

PENDING = "forecasts/pending_comments.jsonl"
OTHER_KEY = b"SYNTHETIC-other-key-for-tests!!!"


class PureFunctionTests(OfflineTestCase):
    def test_the_setting_is_off_unless_switched_on(self):
        self.assertFalse(comments.read_back_from_env(""))
        self.assertFalse(comments.read_back_from_env("false"))
        self.assertTrue(comments.read_back_from_env(" TRUE "))
        self.assertFalse(comments.DEFAULT_READ_BACK)
        for bad in ("yes", "1", "on"):
            with self.assertRaises(comments.ReadBackSettingError, msg=bad):
                comments.read_back_from_env(bad)

    def test_a_sealed_comment_opens_only_with_its_key_and_shows_no_text(self):
        text = "SYNTHETIC reasoning that must stay sealed until the question closes."
        line = seal_comment(post_id=7001, question_id=70001, text=text, key=FAKE_LEDGER_KEY)
        self.assertEqual(
            set(line), {"post_id", "question_id", "added_at_utc", "seal_sha256", "box"}
        )
        self.assertNotIn("SYNTHETIC", str(line))
        self.assertEqual(open_comment(line, FAKE_LEDGER_KEY), text)
        with self.assertRaises(SealError):
            open_comment(line, OTHER_KEY)
        with self.assertRaises(SealError):
            open_comment(dict(line, post_id=7002), FAKE_LEDGER_KEY)

    def test_waiting_leaves_out_what_is_settled_and_survives_a_bad_line(self):
        book = PendingComments(PENDING)
        self.assertEqual(book.waiting(), [])
        first = book.add(post_id=7001, question_id=70001, text="SYNTHETIC one", key=FAKE_LEDGER_KEY)
        second = book.add(post_id=7002, question_id=70002, text="SYNTHETIC two", key=FAKE_LEDGER_KEY)
        book.settle(first, "posted")
        self.assertEqual([line["post_id"] for line in book.waiting()], [second["post_id"]])
        with open(PENDING, "a", encoding="utf-8") as file:
            file.write("{not json\n")
        # One unreadable line loses nothing else.
        self.assertEqual([line["post_id"] for line in book.waiting()], [second["post_id"]])

    def test_what_a_post_shows_of_our_forecast(self):
        post = {"question": {"id": 5, "my_forecasts": {"latest": {"forecast_values": [0.7, 0.3]}}}}
        self.assertEqual(comments.forecast_values_in_post(post, 5), [0.7, 0.3])
        self.assertIsNone(
            comments.forecast_values_in_post({"question": {"id": 5, "my_forecasts": {"latest": None}}}, 5)
        )
        group = {"group_of_questions": {"questions": [{"id": 6, "my_forecasts": {"latest": {"forecast_values": [0.1, 0.9]}}}]}}
        self.assertEqual(comments.forecast_values_in_post(group, 6), [0.1, 0.9])
        # Not there, or another shape: nothing can be said.
        for unknown in (None, [], {"question": {"id": 9}}, {"question": {"id": 5}},
                        {"question": {"id": 5, "my_forecasts": {"latest": {"forecast_values": "x"}}}}):
            self.assertIs(comments.forecast_values_in_post(unknown, 5), False, unknown)

    def test_the_same_forecast_within_rounding_and_in_any_order_of_options(self):
        self.assertEqual(comments.sent_values({"probability_yes": 0.3}), [0.7, 0.3])
        self.assertEqual(
            comments.sent_values({"probability_yes_per_category": {"A": 0.2, "B": 0.8}}), [0.2, 0.8]
        )
        self.assertEqual(comments.sent_values({"continuous_cdf": [0.0, 0.5, 1.0]}), [0.0, 0.5, 1.0])
        self.assertIsNone(comments.sent_values({"something_else": 1}))
        self.assertTrue(comments.same_forecast([0.7, 0.3], [0.7000000001, 0.3]))
        self.assertTrue(comments.same_forecast([0.2, 0.8], [0.8, 0.2]))
        self.assertFalse(comments.same_forecast([0.7, 0.3], [0.6, 0.4]))
        self.assertFalse(comments.same_forecast([0.7, 0.3], [0.7, 0.2, 0.1]))

    def test_a_comment_is_found_only_in_a_listing_of_the_shape_expected(self):
        text = "SYNTHETIC comment\n\nwith   two paragraphs"
        self.assertTrue(
            comments.comment_in_listing({"results": [{"text": "SYNTHETIC comment with two paragraphs"}]}, text)
        )
        self.assertFalse(comments.comment_in_listing({"results": []}, text))
        self.assertFalse(comments.comment_in_listing({"results": [{"text": "SYNTHETIC other"}]}, text))
        for unknown in (None, [], {"comments": []}, {"results": "x"}, {"results": [{"body": "x"}]}):
            self.assertIsNone(comments.comment_in_listing(unknown, text), unknown)

    def test_a_comment_waits_at_most_seven_days(self):
        now = datetime(2026, 12, 6, tzinfo=timezone.utc)
        fresh = seal_comment(post_id=1, question_id=1, text="SYNTHETIC", key=FAKE_LEDGER_KEY, now=now - timedelta(days=6))
        old = seal_comment(post_id=1, question_id=1, text="SYNTHETIC", key=FAKE_LEDGER_KEY, now=now - timedelta(days=8))
        self.assertFalse(comments.waited_too_long(fresh, now))
        self.assertTrue(comments.waited_too_long(old, now))
        self.assertTrue(comments.waited_too_long({"added_at_utc": "not a time"}, now))


class RunCase(OfflineTestCase):
    """main.py as the tournament workflow runs it, on three SYNTHETIC questions."""

    def setUp(self):
        super().setUp()
        self.set_env(
            GITHUB_ACTIONS="true",
            OPENROUTER_API_KEY="sk-or-synthetic-comments-key",
            GLASS_EARTH_LEDGER_KEY=FAKE_LEDGER_KEY_TEXT,
            GLASS_EARTH_ALERTS="false",
        )
        self.open_questions(3)

    def open_questions(self, count):
        self.metaculus.posts_page = {
            "next": None,
            "previous": None,
            "results": [binary_post(n) for n in range(1, count + 1)],
        }

    def run_main(self):
        with contextlib.redirect_stdout(io.StringIO()) as console:
            try:
                main.run([])
                stop = None
            except SystemExit as error:
                stop = error
        return console.getvalue(), stop

    def alerts(self, kind):
        path = Path("forecasts/alerts.jsonl")
        if not path.exists():
            return []
        return [a for a in self.read_jsonl(path) if a["kind"] == kind]

    def comment_posts(self):
        return [c["on_post"] for c in self.metaculus.comments_accepted]


class FailedCommentTests(RunCase):
    def test_a_failed_comment_does_not_fail_its_question_and_is_posted_at_the_end_of_the_run(self):
        self.metaculus.fail_comment_posts = 1
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertEqual(self.alerts("question_failed"), [])
        self.assertEqual(self.metaculus.comment_posts_refused, 1)
        # All three comments are there, the refused one last, each once.
        posts = self.comment_posts()
        self.assertEqual(sorted(posts), [7001, 7002, 7003])
        first_forecast = self.metaculus.forecasts()[0]["question"]
        self.assertEqual(posts[-1], first_forecast - 70000 + 7000)
        reposted = self.alerts("comment_reposted")
        self.assertEqual(len(reposted), 1)
        self.assertEqual(reposted[0]["level"], "warning")
        self.assertEqual(reposted[0]["question_id"], posts[-1] - 7000 + 70000)
        self.assertIn("posted at the end of the run", reposted[0]["detail"])
        self.assertEqual(self.alerts("comment_missing"), [])
        # It was sealed into the waiting file the moment its post failed (a
        # run stopped before its end would still leave it for the next run),
        # and marked as posted when the end-of-run try got it there.
        lines = self.read_jsonl(PENDING)
        self.assertEqual([("box" in line, line.get("settled")) for line in lines], [(True, None), (False, "posted")])
        self.assertEqual(lines[0]["seal_sha256"], lines[1]["seal_sha256"])
        self.assertEqual(PendingComments(PENDING).waiting(), [])
        self.assertNotIn("SYNTHETIC", Path(PENDING).read_text(encoding="utf-8"))
        self.assertIn("Read-back: off (GLASS_EARTH_READ_BACK).", console)
        # The next run posts nothing more.
        self.open_questions(0)
        self.run_main()
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_a_failed_comment_is_kept_before_the_end_of_the_run(self):
        # The run is stopped (SYNTHETIC: the workflow's time limit) after the
        # comment failed and before the end-of-run try. The comment is not
        # lost: it is in the waiting file, and the next run posts it.
        self.metaculus.fail_comment_posts = 1
        with mock.patch.object(main.GlassEarthBot, "_retry_failed_comments", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_main()
        waiting = PendingComments(PENDING).waiting()
        self.assertEqual(len(waiting), 1)
        owed = waiting[0]["post_id"]
        self.assertNotIn(owed, self.comment_posts())
        self.open_questions(0)
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.comment_posts().count(owed), 1)
        self.assertEqual(PendingComments(PENDING).waiting(), [])

    def test_a_comment_that_fails_twice_waits_sealed_and_a_later_run_posts_it_once(self):
        self.metaculus.refuse_comments_on = {7001}
        console, stop = self.run_main()
        self.assertIsNone(stop)
        # The forecast is in and sealed; only its comment is owed.
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertEqual(len(self.sealed_records()), 3)
        self.assertEqual(sorted(self.comment_posts()), [7002, 7003])
        self.assertEqual(self.metaculus.comment_posts_refused, 2, "the first try and one more, no others")
        missing = self.alerts("comment_missing")
        self.assertEqual([(a["level"], a["question_id"]) for a in missing], [("error", 70001)])
        self.assertIn("the forecast is in", missing[0]["detail"])
        self.assertIn(PENDING, missing[0]["detail"])
        waiting = PendingComments(PENDING).waiting()
        self.assertEqual([(w["post_id"], w["question_id"]) for w in waiting], [(7001, 70001)])
        text = open_comment(waiting[0], FAKE_LEDGER_KEY)
        self.assertGreater(len(text), 100)
        raw = Path(PENDING).read_text(encoding="utf-8")
        self.assertNotIn(text[:40], raw)
        self.assertNotIn("SYNTHETIC", raw, "the waiting file is public: no comment text in it")

        # A later run with no open question still posts it.
        self.metaculus.refuse_comments_on = set()
        self.open_questions(0)
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])
        self.assertEqual(self.metaculus.comments_accepted[-1]["text"], text)
        self.assertEqual(PendingComments(PENDING).waiting(), [])
        self.assertIn("posted by a later run", self.alerts("comment_reposted")[-1]["detail"])

        # And the run after that posts nothing more.
        self.run_main()
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_one_comment_the_site_refuses_does_not_hold_up_the_ones_behind_it(self):
        book = PendingComments(PENDING)
        book.add(post_id=7001, question_id=70001, text="SYNTHETIC first comment", key=FAKE_LEDGER_KEY)
        book.add(post_id=7002, question_id=70002, text="SYNTHETIC second comment", key=FAKE_LEDGER_KEY)
        # The site says no to the first (a 403): quick, and about that comment only.
        self.metaculus.refuse_comments_on = {7001}
        self.open_questions(0)
        self.run_main()
        self.assertEqual(self.comment_posts(), [7002])
        self.assertEqual([w["post_id"] for w in PendingComments(PENDING).waiting()], [7001])
        self.assertIn("still waiting: the post failed again", self.alerts("comment_missing")[-1]["detail"])

    def test_in_a_group_the_alert_names_the_question_whose_comment_failed(self):
        # Two questions of one group share a post (SYNTHETIC). The comment of
        # the first failed; by the end of the run the post is filed under the
        # second. The alert must still name the first.
        from test_bot_batch import binary_question

        first = binary_question(1)
        second = binary_question(2).model_copy(update={"id_of_post": first.id_of_post, "page_url": first.page_url})
        bot = self.make_bot(publish=False, skip=False)
        bot._questions_by_post[first.id_of_post] = second
        bot._comments_to_retry.append((first.id_of_post, "SYNTHETIC comment", "HTTPError", None, first))
        with contextlib.redirect_stdout(io.StringIO()):
            bot._retry_failed_comments()
        (alert,) = bot.alerts.alerts
        # The SYNTHETIC site takes the comment on this second try.
        self.assertEqual((alert.kind, alert.question_id), ("comment_reposted", first.id_of_question))
        self.assertNotEqual(first.id_of_question, second.id_of_question)

    def test_only_a_plain_refusal_lets_the_waiting_queue_go_on(self):
        def http_error(status):
            response = mock.Mock()
            response.status_code = status
            error = RuntimeError("SYNTHETIC")
            error.response = response
            return error

        for status, expected in ((400, True), (403, True), (404, True), (429, False), (500, False), (503, False)):
            with self.subTest(status=status):
                self.assertEqual(main._refused_outright(http_error(status)), expected)
        # No response at all (a timeout, no connection): it may be the site.
        self.assertFalse(main._refused_outright(TimeoutError("SYNTHETIC")))
        # A wrapper is read through to what caused it.
        wrapped = RuntimeError("SYNTHETIC wrapper")
        wrapped.__cause__ = http_error(404)
        self.assertTrue(main._refused_outright(wrapped))
        wrapped.__cause__ = http_error(503)
        self.assertFalse(main._refused_outright(wrapped))

    def test_a_waiting_comment_that_fails_again_keeps_waiting_and_fails_the_run_once_a_day(self):
        self.metaculus.refuse_comments_on = {7001}
        self.run_main()
        self.set_env(GLASS_EARTH_ALERTS="true")
        self.open_questions(0)
        console, stop = self.run_main()
        self.assertEqual(len(PendingComments(PENDING).waiting()), 1)
        self.assertIn("still waiting: the post failed again", self.alerts("comment_missing")[-1]["detail"])
        # The first run recorded the alert with alerts off; today's is not new, so no failing exit.
        self.assertIsNone(stop)

    def test_with_alerts_on_a_missing_comment_ends_the_run_with_a_failing_exit(self):
        self.set_env(GLASS_EARTH_ALERTS="true")
        self.metaculus.refuse_comments_on = {7002}
        console, stop = self.run_main()
        self.assertIsNotNone(stop)
        self.assertTrue(str(stop.code).startswith("Alert:"), stop.code)
        self.assertEqual(len(self.metaculus.forecasts()), 3, "the run still forecast everything")

    def test_a_comment_that_waited_too_long_or_does_not_open_is_given_up_with_an_alert(self):
        long_ago = datetime.now(timezone.utc) - timedelta(days=8)
        append_json_line(
            PENDING,
            seal_comment(post_id=7001, question_id=70001, text="SYNTHETIC old comment", key=FAKE_LEDGER_KEY, now=long_ago),
        )
        append_json_line(
            PENDING,
            seal_comment(post_id=7002, question_id=70002, text="SYNTHETIC other key", key=OTHER_KEY),
        )
        self.open_questions(0)
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(self.comment_posts(), [])
        self.assertEqual(PendingComments(PENDING).waiting(), [])
        details = sorted(a["detail"] for a in self.alerts("comment_missing"))
        self.assertEqual(len(details), 2)
        self.assertIn("given up after waiting 7 days", details[0])
        self.assertIn("does not open with the ledger key", details[1])

    def test_a_waiting_file_that_cannot_be_written_or_read_never_fails_the_run(self):
        # SYNTHETIC damage: a folder where the file should be.
        Path(PENDING).mkdir(parents=True)
        self.metaculus.refuse_comments_on = {7001}
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertEqual(self.alerts("question_failed"), [])
        details = [a["detail"] for a in self.alerts("comment_missing")]
        self.assertTrue(any("the waiting comments could not be handled" in d for d in details), details)
        self.assertTrue(any("could not be kept for the next run" in d for d in details), details)

    def test_a_dry_run_posts_no_waiting_comment(self):
        PendingComments(PENDING).add(post_id=7001, question_id=70001, text="SYNTHETIC waiting", key=FAKE_LEDGER_KEY)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                main.run(["--dry-run"])
            except SystemExit:
                pass
        self.assertEqual(self.comment_posts(), [])
        self.assertEqual(len(PendingComments(PENDING).waiting()), 1)


class ReadBackTests(RunCase):
    def setUp(self):
        super().setUp()
        self.set_env(GLASS_EARTH_READ_BACK="true")
        self.metaculus.show_my_forecasts = True

    def comment_gets(self):
        return [url for url, params in self.metaculus.gets if url.endswith("/comments/")]

    def test_off_by_default_it_reads_nothing_back(self):
        self.set_env(GLASS_EARTH_READ_BACK="")
        self.run_main()
        self.assertEqual(self.comment_gets(), [])

    def test_when_everything_is_there_it_says_nothing(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertIn("Read-back: on (GLASS_EARTH_READ_BACK)", console)
        self.assertEqual(len(self.comment_gets()), 3)
        for kind in ("forecast_mismatch", "read_back_unavailable", "comment_missing", "comment_reposted"):
            self.assertEqual(self.alerts(kind), [], kind)
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_our_own_id_is_read_once_and_nothing_else_of_the_account_is_kept(self):
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len([url for url, _ in self.metaculus.gets if url.endswith("/users/me/")]), 1)
        asked = [params for url, params in self.metaculus.gets if url.endswith("/comments/")]
        self.assertEqual({params["author"] for params in asked}, {OWN_ID})
        self.assertNotIn(ACCOUNT_DETAIL, console)
        for path in Path("forecasts").rglob("*"):
            if path.is_file():
                self.assertNotIn(ACCOUNT_DETAIL, path.read_text(encoding="utf-8"), path)

    def test_with_no_id_read_back_stops_and_posts_nothing_again(self):
        for user, status in (({"email": ACCOUNT_DETAIL}, 200), ({}, 403)):
            with self.subTest(status=status):
                self.metaculus.own_user, self.metaculus.own_user_status = user, status
                for kept in (self.metaculus.gets, self.metaculus.posts, self.metaculus.comments_accepted):
                    kept.clear()
                for name in ("alerts", "ledger", "sealed_boxes"):
                    Path(f"forecasts/{name}.jsonl").unlink(missing_ok=True)
                console, stop = self.run_main()
                self.assertIsNone(stop)
                self.assertEqual(self.comment_gets(), [])
                self.assertEqual(len(self.alerts("read_back_unavailable")), 1)
                self.assertEqual(self.alerts("question_failed"), [])
                self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_a_comment_that_is_not_there_is_posted_one_more_time_and_no_more(self):
        # Two posts of each comment in all. If the listing never shows our
        # comments at all, this is every comment posted twice: the reason
        # read-back stays off until the listing is checked against the site.
        self.metaculus.comments_listing = {"results": []}
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(sorted(self.comment_posts()), [7001, 7001, 7002, 7002, 7003, 7003])
        reposted = self.alerts("comment_reposted")
        self.assertEqual(len(reposted), 3)
        self.assertIn("not there on read-back", reposted[0]["detail"])

    def test_a_listing_it_cannot_understand_stops_read_back_and_posts_nothing_again(self):
        self.metaculus.comments_listing = {"comments": []}
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])
        unavailable = self.alerts("read_back_unavailable")
        self.assertEqual(len(unavailable), 1)
        self.assertEqual(unavailable[0]["level"], "warning")
        self.assertIn("not in the shape expected", unavailable[0]["detail"])
        self.assertEqual(len(self.comment_gets()), 1, "off for the rest of the run")
        self.assertEqual(len(self.metaculus.forecasts()), 3)

    def test_a_refused_read_back_stops_it_for_the_run_and_fails_nothing(self):
        for status in (403, 429):
            with self.subTest(status=status):
                self.metaculus.fail_read_back_status = status
                self.metaculus.gets.clear()
                self.metaculus.posts.clear()
                self.metaculus.comments_accepted.clear()
                Path("forecasts/alerts.jsonl").unlink(missing_ok=True)
                Path("forecasts/ledger.jsonl").unlink(missing_ok=True)
                Path("forecasts/sealed_boxes.jsonl").unlink(missing_ok=True)
                console, stop = self.run_main()
                self.assertIsNone(stop)
                self.assertEqual(len(self.comment_gets()), 1)
                self.assertEqual(len(self.alerts("read_back_unavailable")), 1)
                self.assertEqual(self.alerts("question_failed"), [])
                self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_read_back_that_breaks_never_fails_a_question(self):
        def broken(listing, text):
            raise RuntimeError("SYNTHETIC failure inside read-back")

        original = main.comment_in_listing
        main.comment_in_listing = broken
        try:
            console, stop = self.run_main()
        finally:
            main.comment_in_listing = original
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        self.assertEqual(self.alerts("question_failed"), [])
        unavailable = self.alerts("read_back_unavailable")
        self.assertEqual(len(unavailable), 1)
        self.assertIn("read-back itself failed (RuntimeError)", unavailable[0]["detail"])
        self.assertNotIn("SYNTHETIC", unavailable[0]["detail"])
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_a_different_or_absent_forecast_is_an_error_alert_with_no_number_in_it(self):
        self.metaculus._my_forecasts = lambda question_id: (
            {"latest": None} if question_id == 70001 else {"latest": {"forecast_values": [0.5, 0.5]}}
        )
        console, stop = self.run_main()
        mismatches = {a["question_id"]: a for a in self.alerts("forecast_mismatch")}
        self.assertEqual(set(mismatches), {70001, 70002, 70003})
        self.assertEqual(mismatches[70001]["level"], "error")
        self.assertIn("shows none of ours", mismatches[70001]["detail"])
        self.assertIn("not the one sent", mismatches[70002]["detail"])
        for alert in mismatches.values():
            self.assertNotRegex(alert["detail"], r"\d", "the forecast stays sealed")
        self.assertEqual(sorted(self.comment_posts()), [7001, 7002, 7003])

    def test_a_setting_the_bot_cannot_use_stops_the_run(self):
        self.set_env(GLASS_EARTH_READ_BACK="maybe")
        console, stop = self.run_main()
        self.assertTrue(str(stop.code).startswith("Stopped before forecasting: GLASS_EARTH_READ_BACK"))
        self.assertEqual(self.models.calls, [])


class KeyLikeStringTests(OfflineTestCase):
    """L5: nothing that looks like a key leaves in a comment. Every key here is SYNTHETIC."""

    def test_key_like_strings_and_secret_values_are_replaced(self):
        key = "sk-or-v1-" + "0a" * 32
        token = "ghp_" + "S" * 36
        secret = "SYNTHETIC-secret-value-42"
        text = f"SYNTHETIC reasoning. A key {key}, a token {token}, a header Token {'f' * 40}, and {secret}."
        cleaned, removed = comments.without_key_like_strings(text, [secret])
        self.assertEqual(removed, 4)
        for gone in (key, token, "f" * 40, secret):
            self.assertNotIn(gone, cleaned)
        self.assertEqual(cleaned.count(comments.REMOVED), 4)
        self.assertTrue(cleaned.startswith("SYNTHETIC reasoning. A key [removed"))
        self.assertEqual(comments.without_key_like_strings(cleaned, [secret]), (cleaned, 0))

    def test_ordinary_text_is_left_alone(self):
        for text in (
            "A risk-adjusted-probability-estimate-for-the-question",
            "Token economics and Bearer bonds",
            "https://example.org/sk-short and AKIA alone",
            "The 2026-12-14 MiniBench round has 60 questions",
        ):
            self.assertEqual(comments.without_key_like_strings(text), (text, 0), text)

    def test_the_secrets_are_the_long_values_of_secret_names(self):
        environ = {
            "OPENROUTER_API_KEY": "sk-or-synthetic-value-1234",
            "METACULUS_TOKEN": "f" * 40,
            "DB_PASSWORD": "  SYNTHETIC-password-1  ",
            "ASKNEWS_CLIENT_ID": "SYNTHETIC-client-id-0000",
            "SHORT_KEY": "abc",
            "GLASS_EARTH_ALERTS": "true-and-long-enough",
        }
        self.assertEqual(
            comments.known_secrets(environ),
            ["f" * 40, "sk-or-synthetic-value-1234", "SYNTHETIC-client-id-0000", "SYNTHETIC-password-1"],
        )

    def test_comments_are_counted_only_in_a_listing_filtered_as_asked(self):
        def ours(post, **extra):
            return {"on_post": post, "is_private": True, "text": "SYNTHETIC comment", **extra}

        self.assertEqual(comments.comment_count({"results": []}, 7), 0)
        self.assertEqual(comments.comment_count({"results": [ours(7), ours(7)]}, 7), 2)
        self.assertEqual(comments.comment_count({"results": [{"text": "SYNTHETIC comment"}]}, 7), 1)
        self.assertEqual(comments.comment_count({"results": [ours(7, is_soft_deleted=True), ours(7, text=" ")]}, 7), 0)
        for unknown in (
            None,
            {"comments": []},
            {"results": [{"body": "x"}]},
            {"results": [ours(8)]},
            {"results": [ours(7, is_private=False)]},
        ):
            self.assertIsNone(comments.comment_count(unknown, 7), unknown)

    def test_the_listing_names_our_own_author_id(self):
        self.assertEqual(
            comments.comments_listing_params(7, 4242),
            {"post": 7, "author": 4242, "is_private": "true", "limit": 20, "sort": "-created_at"},
        )
        self.assertEqual(
            comments.comments_listing_params(7, 4242, private=False),
            {"post": 7, "author": 4242, "limit": 20, "sort": "-created_at"},
        )
        with self.assertRaises(TypeError):
            comments.comments_listing_params(7)

    def test_only_a_real_id_is_taken_from_the_account_answer(self):
        self.assertEqual(comments.own_user_id({"id": 4242, "email": "SYNTHETIC"}), 4242)
        for answer in (None, [], "4242", {}, {"id": None}, {"id": "4242"}, {"id": True}, {"id": 0}, {"id": -1}):
            self.assertIsNone(comments.own_user_id(answer), answer)

    def test_an_archived_comment_is_told_by_its_flag_or_its_notice(self):
        self.assertFalse(comments.cut_by_archive({"text": "SYNTHETIC whole", "is_text_archived": False}))
        self.assertTrue(comments.cut_by_archive({"text": "SYNTHETIC", "is_text_archived": True}))
        notice = comments.ARCHIVE_NOTICE
        self.assertTrue(comments.cut_by_archive({"text": "SYNTHETIC... \n\n" + notice}))
        self.assertTrue(comments.cut_by_archive({"text": "SYNTHETIC... \r\n" + notice.replace("\n", "\r\n")}))

    def test_a_text_cut_short_is_never_taken_for_the_whole(self):
        whole = "SYNTHETIC " * 40
        self.assertEqual(comments.whole_text({"id": 5, "text": whole, "is_text_archived": True}, 5), whole)
        for answer in (
            None,
            {"id": 6, "text": whole},
            {"id": 5},
            {"id": 5, "text": "S" * 200},
            {"id": 5, "text": whole + "\n" + comments.ARCHIVE_NOTICE + " SYNTHETIC."},
        ):
            self.assertIsNone(comments.whole_text(answer, 5), answer)


class CommentSafetyTests(RunCase):
    def test_a_key_in_the_reasoning_never_reaches_the_comment_and_the_comment_is_still_posted(self):
        leaked = "sk-or-synthetic-comments-key"  # the OPENROUTER_API_KEY value RunCase sets
        token = "ghp_" + "S" * 36
        self.models.forecast_answer = lambda model, prompt, n: (
            f"SYNTHETIC reasoning that quotes {leaked} and {token}.\nProbability: 35%"
        )
        console, stop = self.run_main()
        self.assertIsNone(stop)
        self.assertEqual(len(self.metaculus.forecasts()), 3)
        texts = [c["text"] for c in self.metaculus.comments_accepted]
        self.assertEqual(len(texts), 3)
        for text in texts:
            self.assertNotIn(leaked, text)
            self.assertNotIn(token, text)
            self.assertIn(comments.REMOVED, text)
        found = self.alerts("key_in_comment")
        self.assertEqual(len(found), 3)
        self.assertEqual({a["level"] for a in found}, {"error"})
        self.assertEqual(sorted(a["post_id"] for a in found), [7001, 7002, 7003])
        alert_file = Path("forecasts/alerts.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(leaked, alert_file)
        self.assertNotIn(leaked, console)

    def test_a_comment_without_a_key_raises_no_alert(self):
        self.run_main()
        self.assertEqual(self.alerts("key_in_comment"), [])
        self.assertNotIn(comments.REMOVED, " ".join(c["text"] for c in self.metaculus.comments_accepted))

    def test_every_comment_is_private_whatever_the_caller_asks(self):
        from ledger import LedgerClient

        self.run_main()
        client = LedgerClient()
        client.post_question_comment(7001, "SYNTHETIC comment asked public", is_private=False)
        client.post_comment_now(7002, "SYNTHETIC comment posted later")
        self.assertEqual(len(self.metaculus.comments_accepted), 5)
        self.assertEqual({c["is_private"] for c in self.metaculus.comments_accepted}, {True})


class WorkflowTests(OfflineTestCase):
    def test_the_workflows_pass_the_setting_and_commit_the_waiting_file(self):
        workflows = Path(main.__file__).resolve().parent / ".github" / "workflows"
        text = (workflows / "run_bot_on_tournament.yaml").read_text(encoding="utf-8")
        self.assertIn("GLASS_EARTH_READ_BACK: ${{ vars.GLASS_EARTH_READ_BACK }}", text)
        for name in ("run_bot_on_tournament.yaml", "run_bot_on_metaculus_cup.yaml", "test_bot.yaml"):
            raw = (workflows / name).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), name)
            self.assertIn(b"forecasts/alerts.jsonl forecasts/pending_comments.jsonl", raw, name)
        attributes = (workflows.parent.parent / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("forecasts/pending_comments.jsonl merge=union", attributes)
