"""
The optional AskNews source (asknews_source.py, GLASS_EARTH_ASKNEWS) on a
fake AskNews client and a virtual clock: off by default, its key from the
environment only and never shown, each search booked, and no failure on one
question leaving a later question without its search.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import types
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import support  # noqa: F401  First: it blocks the network and keeps litellm on its local price list.

import asknews_source
from asknews_source import HEADING, MODEL, PURPOSE, AskNewsSettingError, AskNewsSource, Credentials
from parity_fakes import ParityTestCase, binary
from spend import SpendCapReached
from support import OfflineTestCase
from virtual_time import VirtualTimeLoop, run_virtual

SECRET = "synthetic-asknews-secret-9f3b"
CLIENT_ID = "synthetic-asknews-client-id"
NOW = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
OPUS = "openrouter/anthropic/claude-opus-5.5"


# Named as AskNews's own errors are: the source tells a refusal by its name.
class UnauthorizedError(Exception):
    pass


class ForbiddenError(Exception):
    pass


class RateLimitExceededError(Exception):
    pass


def article(search: int, k: int, **fields: Any) -> dict[str, Any]:
    return {
        "article_url": f"https://news.example/{search}/{k}",
        "eng_title": f"SYNTHETIC headline {search}.{k}",
        "summary": f"SYNTHETIC summary {search}.{k}.",
        "pub_date": datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc),
        **fields,
    }


class FakeAskNews:
    """Stands in for AskNews's client: keeps each search with the time it came, and answers from a script."""

    def __init__(self, time, seconds: float = 0.0) -> None:
        self.time = time
        self.seconds = seconds
        self.calls: list[dict[str, Any]] = []
        # By the search's number (1 is the first made): an error it raises, or its articles.
        self.script: dict[int, Any] = {}
        # By the search's number: how long it takes, when not `seconds`.
        self.delays: dict[int, float] = {}
        self.news = self

    async def search_news(self, **kwargs: Any) -> Any:
        self.calls.append({**kwargs, "at": self.time()})
        number = len(self.calls)
        seconds = self.delays.get(number, self.seconds)
        if seconds:
            await asyncio.sleep(seconds)
        answer = self.script.get(number)
        if isinstance(answer, BaseException):
            raise answer
        return types.SimpleNamespace(as_dicts=answer if answer is not None else [article(number, 1), article(number, 2)])


class AskNewsTestCase(OfflineTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loop = VirtualTimeLoop()
        self.news = FakeAskNews(lambda: self.loop.time())
        self.given: list[Credentials] = []

    def factory(self, credentials: Credentials) -> FakeAskNews:
        self.given.append(credentials)
        return self.news

    def source(self, *, price: str = "0", meter=None, **kwargs: Any) -> AskNewsSource:
        return AskNewsSource(
            meter=meter or self.make_meter(cap="5.00", reserve="0", clock=lambda: NOW + timedelta(seconds=self.loop.time())),
            price_usd=Decimal(price),
            credentials=Credentials(client_id=CLIENT_ID, secret=SECRET),
            sdk_factory=self.factory,
            **kwargs,
        )

    def run_all(self, *coroutines: Any) -> list[Any]:
        """The coroutines side by side on the virtual loop. run_virtual closes a loop, so a later run gets a new one, its clock going on."""

        async def together():
            return await asyncio.gather(*coroutines)

        if self.loop.is_closed():
            self.loop = VirtualTimeLoop(start=self.loop.time())
        return run_virtual(together(), self.loop)

    def lines(self) -> list[dict[str, Any]]:
        return [line for line in self.read_jsonl("forecasts/spend.jsonl") if line.get("purpose") == PURPOSE]


class SettingsTests(AskNewsTestCase):
    def test_the_source_is_off_unless_set_to_true(self):
        for raw in (None, "", " ", "false", "False"):
            env = {} if raw is None else {"GLASS_EARTH_ASKNEWS": raw}
            self.assertFalse(asknews_source.settings_from_env(env).on, raw)
        self.assertIsNone(asknews_source.build(asknews_source.settings_from_env({}), self.make_meter()))
        on = asknews_source.settings_from_env({"GLASS_EARTH_ASKNEWS": "true", "ASKNEWS_API_KEY": SECRET})
        self.assertEqual((on.on, on.has_key, on.price_usd), (True, True, Decimal("0")))
        with self.assertRaises(AskNewsSettingError):
            asknews_source.settings_from_env({"GLASS_EARTH_ASKNEWS": "yes"})

    def test_with_the_switch_off_the_bot_has_no_source(self):
        self.set_env(ASKNEWS_CLIENT_ID=CLIENT_ID, ASKNEWS_SECRET=SECRET)
        self.assertIsNone(self.make_bot(publish=False)._asknews)

    def test_the_key_is_read_from_the_environment_only(self):
        for env in (
            {"ASKNEWS_API_KEY": SECRET},
            {"ASKNEWS_CLIENT_ID": CLIENT_ID, "ASKNEWS_SECRET": SECRET},
        ):
            with self.subTest(names=sorted(env)):
                self.assertTrue(asknews_source.credentials_from_env(env).usable)
        # Half a key is no key.
        self.assertFalse(asknews_source.credentials_from_env({"ASKNEWS_CLIENT_ID": CLIENT_ID}).usable)
        self.assertFalse(asknews_source.credentials_from_env({}).usable)
        # The source a run builds holds the environment's key and nothing else gives it one.
        self.set_env(GLASS_EARTH_ASKNEWS="true", ASKNEWS_CLIENT_ID=CLIENT_ID, ASKNEWS_SECRET=SECRET)
        real, asknews_source._sdk_for = asknews_source._sdk_for, self.factory
        self.addCleanup(setattr, asknews_source, "_sdk_for", real)
        source = asknews_source.build(asknews_source.settings_from_env(), self.make_meter())
        self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        [given] = self.given
        self.assertEqual((given.client_id, given.secret, given.api_key), (CLIENT_ID, SECRET, None))

    def test_on_with_no_key_in_the_environment_stays_off_says_so_and_never_stops_the_run(self):
        settings = asknews_source.settings_from_env({"GLASS_EARTH_ASKNEWS": "true"})
        self.assertEqual((settings.on, settings.has_key), (True, False))
        self.assertIsNone(asknews_source.build(settings, self.make_meter()))
        self.assertIn("AskNews source: off.", settings.describe())
        self.assertIn("no AskNews key", settings.describe())

    def test_the_price_of_a_search_is_a_setting_and_zero_unless_set(self):
        on = {"GLASS_EARTH_ASKNEWS": "true", "ASKNEWS_API_KEY": SECRET}
        self.assertEqual(asknews_source.settings_from_env(on).price_usd, Decimal("0"))
        priced = asknews_source.settings_from_env({**on, "GLASS_EARTH_ASKNEWS_USD_PER_CALL": "0.02"})
        self.assertEqual(priced.price_usd, Decimal("0.02"))
        self.assertIn("US$0.02", priced.describe())
        for raw in ("-0.01", "a little"):
            with self.assertRaises(AskNewsSettingError):
                asknews_source.settings_from_env({**on, "GLASS_EARTH_ASKNEWS_USD_PER_CALL": raw})
        # With the switch off the price is not read, so a value left there cannot stop a run.
        self.assertFalse(asknews_source.settings_from_env({"GLASS_EARTH_ASKNEWS_USD_PER_CALL": "nonsense"}).on)

    def test_a_price_set_to_zero_is_taken_as_zero(self):
        # Zero or more: an explicit zero never stops a run.
        on = {"GLASS_EARTH_ASKNEWS": "true", "ASKNEWS_API_KEY": SECRET}
        for raw in ("0", "0.00"):
            with self.subTest(raw=raw):
                settings = asknews_source.settings_from_env({**on, "GLASS_EARTH_ASKNEWS_USD_PER_CALL": raw})
                self.assertEqual((settings.on, settings.price_usd), (True, Decimal("0")))

    def test_an_unusable_setting_stops_the_run_before_anything_is_fetched_or_spent(self):
        import main

        self.set_env(GLASS_EARTH_ASKNEWS="perhaps", OPENROUTER_API_KEY="sk-or-synthetic-key")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                main.run(["--mode", "test_questions", "--dry-run"])
        self.assertIn("Stopped before forecasting", str(stop.exception))
        self.assertEqual((self.models.calls, self.metaculus.gets), ([], []))

    def test_a_run_says_whether_the_source_is_on_and_never_shows_the_key(self):
        import main

        real, asknews_source._sdk_for = asknews_source._sdk_for, self.factory
        self.addCleanup(setattr, asknews_source, "_sdk_for", real)
        # main.run runs on a real event loop: with no gap, the source never sleeps on its clock.
        gap, asknews_source.GAP_S = asknews_source.GAP_S, 0.0
        self.addCleanup(setattr, asknews_source, "GAP_S", gap)
        for env, words in (
            ({}, None),
            ({"GLASS_EARTH_ASKNEWS": "true"}, "AskNews source: off."),
            ({"GLASS_EARTH_ASKNEWS": "true", "ASKNEWS_CLIENT_ID": CLIENT_ID, "ASKNEWS_SECRET": SECRET}, "AskNews source: on"),
        ):
            with self.subTest(env=sorted(env)):
                self.set_env(**{"OPENROUTER_API_KEY": "sk-or-synthetic-key", "GLASS_EARTH_ASKNEWS": "", **env})
                with contextlib.redirect_stdout(io.StringIO()) as console:
                    main.run(["--mode", "test_questions", "--dry-run", "--max-questions", "1"])
                text = console.getvalue()
                if words is None:
                    self.assertNotIn("AskNews", text)
                else:
                    self.assertIn(words, text)
                self.assertNotIn(SECRET, text)
                self.assertNotIn(CLIENT_ID, text)


class SourceTests(AskNewsTestCase):
    def test_a_question_gets_the_templates_two_searches_twelve_seconds_apart(self):
        self.news.seconds = 3.0
        source = self.source()
        [research] = self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(
            [(c["query"], c["strategy"], c["n_articles"], c["return_type"], c["bad_domain_url"]) for c in self.news.calls],
            [
                ("SYNTHETIC query", "latest news", 6, "dicts", ["metaculus.com"]),
                ("SYNTHETIC query", "news knowledge", 10, "dicts", ["metaculus.com"]),
            ],
        )
        # The second starts 12 seconds after the first ended (3 seconds in).
        self.assertEqual([c["at"] for c in self.news.calls], [0.0, 15.0])
        self.assertTrue(research.startswith("SYNTHETIC research.\n\n" + HEADING + "\n"))
        for search in (1, 2):
            self.assertIn(f"**SYNTHETIC headline {search}.1** (2026-12-20, https://news.example/{search}/1)", research)
            self.assertIn(f"SYNTHETIC summary {search}.2.", research)

    def test_pages_from_metaculus_and_repeats_are_left_out_and_the_text_has_a_limit(self):
        self.news.script = {
            1: [article(1, 1), article(1, 1), article(1, 2, article_url="https://www.metaculus.com/questions/1/")],
            2: [article(2, k, summary="SYNTHETIC " + "x" * 3000) for k in range(1, 30)],
        }
        [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(research.count("SYNTHETIC headline 1.1"), 1)
        self.assertNotIn("metaculus.com", research)
        added = research.removeprefix("SYNTHETIC research.")
        self.assertLessEqual(len(added), asknews_source.MAX_CHARS + len(HEADING) + 3)
        self.assertLessEqual(len(added) / 3, asknews_source.most_tokens())
        self.assertGreater(research.count("SYNTHETIC headline 2."), 3)

    def test_an_address_on_metaculus_is_left_out_whatever_its_case(self):
        articles = [
            {"article_url": "https://www.Metaculus.com/questions/1/", "eng_title": "T", "summary": "s"},
            {"article_url": "https://METACULUS.COM/questions/2/", "eng_title": "T", "summary": "s"},
        ]
        self.assertEqual(asknews_source.format_articles(articles), "")

    def test_the_articles_and_the_lines_between_them_stay_within_the_limit(self):
        # Each article's text is 25 characters, and a blank line (2 characters) parts it from the next.
        articles = [{"article_url": f"u{k}", "eng_title": "T", "summary": "ab", "pub_date": "2026-12-20"} for k in range(1, 9)]
        self.assertEqual(len(asknews_source.format_articles(articles[:1])), 25)
        text = asknews_source.format_articles(articles, limit=100)
        # Three fit with the two blank lines between them (79 characters); a fourth would make 106.
        self.assertLessEqual(len(text), 100)
        self.assertEqual(len(text), 79)

    def test_no_articles_leaves_the_research_as_it_was(self):
        self.news.script = {1: [], 2: []}
        [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(research, "SYNTHETIC research.")

    def test_a_refusal_on_one_question_does_not_leave_later_questions_without_a_search(self):
        for refusal in (UnauthorizedError("SYNTHETIC 401"), ForbiddenError("SYNTHETIC 403")):
            with self.subTest(refusal=type(refusal).__name__):
                self.tearDown()
                self.setUp()
                self.news.script = {1: refusal}
                source = self.source()
                [first] = self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
                # The refused question keeps its research and makes no second search.
                self.assertEqual(first, "SYNTHETIC research A.")
                self.assertEqual(len(self.news.calls), 1)
                later = [
                    self.run_all(source.add_to(f"SYNTHETIC research {n}.", f"SYNTHETIC query {n}"))[0]
                    for n in ("B", "C")
                ]
                # Every later question searches again, and gets its articles.
                self.assertEqual([c["query"] for c in self.news.calls[1:]], ["SYNTHETIC query B"] * 2 + ["SYNTHETIC query C"] * 2)
                for research in later:
                    self.assertIn(HEADING, research)

    def test_a_rate_limit_gets_one_more_try_after_the_gap_and_then_only_that_question_goes_without(self):
        self.news.script = {1: RateLimitExceededError("SYNTHETIC 429"), 2: RateLimitExceededError("SYNTHETIC 429")}
        source = self.source()
        [first] = self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
        self.assertEqual(first, "SYNTHETIC research A.")
        self.assertEqual([c["at"] for c in self.news.calls], [0.0, 12.0])
        [second] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertIn(HEADING, second)
        self.assertEqual(len(self.news.calls), 4)

    def test_a_rate_limit_that_passes_on_the_second_try_gives_the_articles(self):
        self.news.script = {1: RateLimitExceededError("SYNTHETIC 429")}
        [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(len(self.news.calls), 3)
        self.assertIn("SYNTHETIC headline 2.1", research)
        self.assertIn("SYNTHETIC headline 3.1", research)

    def test_a_rate_limit_wrapped_in_another_error_still_gets_its_second_try(self):
        wrapped = RuntimeError("SYNTHETIC: the search failed")
        wrapped.__cause__ = RateLimitExceededError("SYNTHETIC 429")
        self.news.script = {1: wrapped}
        [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(len(self.news.calls), 3)
        self.assertIn(HEADING, research)
        self.assertIn("SYNTHETIC headline 2.1", research)

    def test_any_failure_leaves_the_question_its_research_and_never_raises(self):
        for failure in (RuntimeError("SYNTHETIC outage"), TimeoutError(), ValueError("SYNTHETIC bad answer")):
            with self.subTest(failure=type(failure).__name__):
                self.tearDown()
                self.setUp()
                self.news.script = {1: failure}
                [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
                self.assertEqual(research, "SYNTHETIC research.")

    def test_the_first_searchs_articles_are_kept_when_the_second_fails(self):
        self.news.script = {2: RuntimeError("SYNTHETIC outage")}
        [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertIn("SYNTHETIC headline 1.1", research)
        self.assertNotIn("SYNTHETIC headline 2.1", research)

    def test_a_cancelled_question_cancels_its_search_and_leaves_nothing_in_flight(self):
        self.news.seconds = 50.0
        source = self.source(price="0.02")

        async def scenario():
            task = asyncio.ensure_future(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
            await asyncio.sleep(5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        run_virtual(scenario(), self.loop)
        self.assertEqual(source.meter.in_flight, Decimal("0"))
        self.assertEqual([line["cap_basis_usd"] for line in self.lines()], ["0.02"])
        # The next question is not held up by the cancelled one.
        [research] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertIn(HEADING, research)

    def test_a_search_that_never_answers_is_given_up_and_holds_up_no_later_question(self):
        # D3: the first search would take 116 days. It is given up, and the next question still searches.
        self.news.delays = {1: 10.0**7}
        source = self.source(price="0.02")

        async def scenario():
            first = asyncio.ensure_future(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
            second = asyncio.ensure_future(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
            _, pending = await asyncio.wait({first, second}, timeout=600)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            return first, second, pending

        first, second, pending = run_virtual(scenario(), self.loop)
        self.assertEqual(pending, set())
        self.assertEqual(first.result(), "SYNTHETIC research A.")
        self.assertIn(HEADING, second.result())
        self.assertEqual([c["query"] for c in self.news.calls], ["SYNTHETIC query A"] + ["SYNTHETIC query B"] * 2)
        self.assertEqual(self.news.calls[1]["at"], asknews_source.SEARCH_TIMEOUT_S + asknews_source.GAP_S)
        # The search given up is booked at its price as no result, never as a failed call.
        self.assertEqual([(line["outcome"], line["cap_basis_usd"]) for line in self.lines()][0],
                         ("no result (TimeoutError)", "0.02"))
        self.assertEqual(source.meter.in_flight, Decimal("0"))

    def test_the_key_is_in_no_repr_no_log_line_and_no_spend_line(self):
        # A failure whose message repeats the key: only its type is logged.
        self.news.script = {1: RuntimeError(f"SYNTHETIC failure for {CLIENT_ID} with {SECRET}")}
        source = self.source(price="0.02")
        with self.assertLogs(level=logging.DEBUG) as logs:
            self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        seen = "\n".join(
            [*logs.output, repr(source), repr(source._credentials), str(source._credentials), repr(vars(source)["_credentials"])]
            + [str(line) for line in self.read_jsonl("forecasts/spend.jsonl")]
            + [asknews_source.AskNewsSettings(on=True, has_key=True).describe()]
        )
        for secret in (SECRET, CLIENT_ID):
            self.assertNotIn(secret, seen)
        self.assertIn("RuntimeError", seen)

    def test_the_api_key_is_in_no_repr_no_log_line_and_no_spend_line(self):
        api_key = "synthetic-asknews-api-key-77c1"
        self.assertNotIn(api_key, repr(Credentials(api_key=api_key)))
        # A run's source, its key from the environment, and a failure whose message repeats the key.
        self.set_env(GLASS_EARTH_ASKNEWS="true", ASKNEWS_API_KEY=api_key)
        real, asknews_source._sdk_for = asknews_source._sdk_for, self.factory
        self.addCleanup(setattr, asknews_source, "_sdk_for", real)
        self.news.script = {1: RuntimeError(f"SYNTHETIC failure with {api_key}")}
        settings = asknews_source.settings_from_env()
        source = asknews_source.build(settings, self.make_meter(cap="5.00", reserve="0"))
        with self.assertLogs(level=logging.DEBUG) as logs:
            self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        [given] = self.given
        self.assertEqual(given.api_key, api_key)
        seen = "\n".join(
            [*logs.output, repr(source), repr(source._credentials), str(source._credentials), repr(vars(source)), settings.describe()]
            + [str(line) for line in self.read_jsonl("forecasts/spend.jsonl")]
        )
        self.assertNotIn(api_key, seen)
        self.assertIn("RuntimeError", seen)

    def test_a_failure_after_the_searches_is_logged_by_its_type_only(self):
        class Unprintable:
            def __str__(self) -> str:
                raise RuntimeError(f"SYNTHETIC field holding {SECRET}")

        self.news.script = {1: [article(1, 1, summary=Unprintable())]}
        with self.assertLogs("asknews_source", level=logging.WARNING) as logs:
            [research] = self.run_all(self.source().add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(research, "SYNTHETIC research.")
        self.assertEqual(len(self.news.calls), 2)
        self.assertNotIn(SECRET, "\n".join(logs.output))
        self.assertIn("(RuntimeError)", "\n".join(logs.output))

    def test_the_most_tokens_cover_the_longest_articles_add_to_can_add(self):
        from spend import estimate_tokens

        first = article(1, 1)
        head = f"**{first['eng_title']}** (2026-12-20, {first['article_url']})\n"
        self.news.script = {1: [article(1, 1, summary="x" * (asknews_source.MAX_CHARS - len(head)))], 2: []}
        [research] = self.run_all(self.source().add_to("", "SYNTHETIC query"))
        # The articles reach their limit, so this is the longest text add_to adds.
        self.assertEqual(len(research.removeprefix(f"\n\n{HEADING}\n")), asknews_source.MAX_CHARS)
        for before in ("", "S", "SY"):
            added = estimate_tokens(before + research) - estimate_tokens(before)
            self.assertLessEqual(added, asknews_source.most_tokens(), repr(before))

    def test_a_question_with_exactly_the_longest_wait_ahead_of_it_still_searches(self):
        # 10 searches ahead at 12 seconds each is 120 seconds: the limit, not past it.
        source = self.source()
        self.assertEqual((source.gap_s, source.max_wait_s), (12.0, 120.0))
        source._queued = 10
        [research] = self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
        self.assertIn(HEADING, research)
        self.assertEqual(len(self.news.calls), 2)
        # One more ahead is past the limit: that question goes without.
        source._queued = 11
        [later] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertEqual(later, "SYNTHETIC research B.")
        self.assertEqual(len(self.news.calls), 2)

    def test_a_call_at_a_set_price_is_never_booked_as_failed(self):
        meter = self.make_meter(cap="5.00", reserve="0")
        reservation = meter.reserve_call(Decimal("0.02"), MODEL, PURPOSE)
        with self.assertRaises(ValueError):
            meter.settle_at_price(reservation, Decimal("0.02"), outcome="failed (RuntimeError)")
        self.assertEqual(self.lines(), [])
        self.assertFalse(meter.is_failing(MODEL))

    def test_each_search_is_booked_under_asknews_and_the_daily_cap_counts_it(self):
        source = self.source(price="0.02")
        self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual(
            [(line["event"], line["model"], line["purpose"], line["outcome"], line["cost_usd"], line["cap_basis_usd"])
             for line in self.lines()],
            [("model_call", MODEL, PURPOSE, "ok", "0.02", "0.02")] * 2,
        )
        self.assertEqual(source.meter.spent_today, Decimal("0.04"))
        self.assertEqual(source.worst_case_usd, Decimal("0.08"))

    def test_at_no_price_a_search_is_still_a_line_in_the_spend_log(self):
        source = self.source()
        self.run_all(source.add_to("SYNTHETIC research.", "SYNTHETIC query"))
        self.assertEqual([(line["outcome"], Decimal(line["cap_basis_usd"])) for line in self.lines()], [("ok", Decimal("0"))] * 2)
        self.assertEqual(source.meter.spent_today, Decimal("0"))

    def test_a_search_that_gives_nothing_is_booked_at_its_price_and_never_rests_the_source(self):
        meter = self.make_meter(cap="5.00", reserve="0", clock=lambda: NOW + timedelta(seconds=self.loop.time()))
        # Failed model calls have already booked over a quarter of the cap: the meter now rests any model whose last call failed.
        meter.settle_failed(meter.reserve_call(Decimal("2.00"), OPUS, "forecaster"), "RuntimeError")
        self.assertTrue(meter.is_rested(OPUS))
        self.news.script = {1: ForbiddenError("SYNTHETIC 403")}
        source = self.source(price="0.02", meter=meter)
        self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
        [line] = self.lines()
        self.assertEqual((line["outcome"], line["cap_basis_usd"]), ("no result (ForbiddenError)", "0.02"))
        self.assertFalse(meter.is_rested(MODEL))
        [research] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertIn(HEADING, research)

    def test_the_meter_can_refuse_a_search_and_the_next_question_asks_again(self):
        meter = self.make_meter(cap="0.03", reserve="0", clock=lambda: NOW + timedelta(seconds=self.loop.time()))
        source = self.source(price="0.02", meter=meter)
        [research] = self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
        # One search fitted under the cap; the second was refused, and nothing was raised.
        self.assertEqual(len(self.news.calls), 1)
        self.assertIn("SYNTHETIC headline 1.1", research)
        self.assertLessEqual(meter.spent_today, Decimal("0.03"))
        # A refusal is not remembered: the next question asks the meter again.
        [later] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertEqual(later, "SYNTHETIC research B.")
        self.assertEqual(len(self.news.calls), 1)
        refused = [line for line in self.read_jsonl("forecasts/spend.jsonl") if line["event"] == "call_refused"]
        self.assertEqual(len(refused), 2)

    def test_questions_side_by_side_share_the_gap(self):
        self.news.seconds = 1.0
        source = self.source()
        done = self.run_all(*(source.add_to(f"SYNTHETIC research {n}.", f"SYNTHETIC query {n}") for n in range(4)))
        times = [c["at"] for c in self.news.calls]
        self.assertEqual(len(times), 8)
        # One search at a time, each at least the gap after the one before ended.
        self.assertTrue(all(later - earlier >= 13.0 for earlier, later in zip(times, times[1:])), times)
        self.assertTrue(all(HEADING in research for research in done))

    def test_a_question_too_far_back_in_the_queue_goes_without_and_is_not_held_up(self):
        self.news.seconds = 1.0
        source = self.source(max_wait_s=30.0)
        done = self.run_all(*(source.add_to(f"SYNTHETIC research {n}.", f"SYNTHETIC query {n}") for n in range(8)))
        without = [research for research in done if HEADING not in research]
        self.assertGreater(len(without), 0)
        self.assertLess(len(without), 8)
        # Nobody waited for more searches than the limit lets queue ahead (3 at 12 seconds a search).
        self.assertLessEqual(len(self.news.calls), 8)
        self.assertEqual(source._queued, 0)

    def test_a_second_event_loop_can_use_the_source(self):
        source = self.source()
        self.run_all(source.add_to("SYNTHETIC research A.", "SYNTHETIC query A"))
        self.loop = VirtualTimeLoop()
        self.news.time = lambda: self.loop.time()
        [research] = self.run_all(source.add_to("SYNTHETIC research B.", "SYNTHETIC query B"))
        self.assertIn(HEADING, research)
        # The new loop's clock starts again: the wait before its first search is never more than the gap.
        self.assertLessEqual(self.news.calls[2]["at"], 12.0)
        # A client for each loop: one loop's connections are never used in another.
        self.assertEqual(len(self.given), 2)

    def test_questions_side_by_side_in_a_later_event_loop_all_get_their_articles(self):
        # U1. A run forecasts each tournament in its own event loop. Two questions side by side in the first
        # loop, then two in the next: the next loop has its own lock for the gap, so no search fails there.
        source = self.source()
        first = self.run_all(*(source.add_to(f"SYNTHETIC research {n}.", f"SYNTHETIC query {n}") for n in ("A", "B")))
        later = self.run_all(*(source.add_to(f"SYNTHETIC research {n}.", f"SYNTHETIC query {n}") for n in ("C", "D")))
        self.assertEqual([HEADING in research for research in first + later], [True] * 4)
        self.assertEqual(len(self.news.calls), 8)


class BotTests(ParityTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.news = FakeAskNews(lambda: self.loop.time())

    def bot_with_source(self, *, price: str = "0.02", **kwargs: Any):
        import main

        bot = self.parity_bot(**kwargs)
        source = AskNewsSource(
            meter=bot.meter, price_usd=Decimal(price), credentials=Credentials(api_key=SECRET), sdk_factory=lambda c: self.news
        )
        return main.GlassEarthBot(
            run_mode="tournament",
            spend_meter=bot.meter,
            clock=self.now,
            asknews=source,
            research_reports_per_question=1,
            publish_reports_to_metaculus=False,
            skip_previously_forecasted_questions=False,
            extra_metadata_in_explanation=True,
        )

    def test_with_the_source_on_the_forecast_reads_the_articles_after_the_research(self):
        bot = self.bot_with_source(on=False)
        [report] = self.forecast(bot, [binary(1)])
        self.assertFalse(isinstance(report, BaseException))
        [forecast] = self.fakes.of("forecast")
        self.assertIn(HEADING, forecast["prompt"])
        self.assertIn("SYNTHETIC headline 1.1", forecast["prompt"])
        self.assertLess(forecast["prompt"].index("SYNTHETIC research"), forecast["prompt"].index(HEADING))
        self.assertEqual(self.news.calls[0]["query"], binary(1).question_text)
        searches = [line for line in self.spend() if line["purpose"] == PURPOSE]
        self.assertEqual([(line["question_id"], line["cap_basis_usd"]) for line in searches], [(90001, "0.02")] * 2)
        # The question's cost in the ledger counts its searches.
        [line] = self.read_jsonl("forecasts/dry_run/ledger.jsonl")
        self.assertEqual(Decimal(line["cost_by_model_usd"][MODEL]), Decimal("0.04"))

    def test_every_parity_draw_reads_the_same_research_with_the_articles(self):
        bot = self.bot_with_source(on=True)
        self.forecast(bot, [binary(1)])
        prompts = {draw["prompt"] for draw in self.fakes.of("draw")}
        self.assertEqual(len(self.fakes.of("draw")), 5)
        self.assertEqual(len(prompts), 1)
        self.assertIn("SYNTHETIC headline 2.2", prompts.pop())
        self.assertEqual(len(self.news.calls), 2)

    def test_a_question_whose_searches_fail_is_forecast_on_its_research_alone(self):
        self.news.script = {1: ForbiddenError("SYNTHETIC 403")}
        bot = self.bot_with_source(on=False)
        reports = self.forecast(bot, [binary(1), binary(2)])
        self.assertTrue(all(not isinstance(report, BaseException) for report in reports))
        first, second = self.fakes.of("forecast")
        self.assertNotIn(HEADING, first["prompt"])
        # The refusal on the first question did not switch the search off for the second.
        self.assertIn(HEADING, second["prompt"])

    def test_the_worst_case_of_a_question_counts_the_articles_and_the_searches(self):
        import main

        with_source = self.bot_with_source(on=False)
        without = self.parity_bot(on=False)
        question = binary(1)
        extra_tokens = asknews_source.most_tokens()
        from spend import price_for

        opus, luna = price_for(OPUS), price_for(main.HELPER_MODEL)
        # The articles lengthen what the summary and the forecast read; the searches are booked at their price.
        expected = extra_tokens * (opus.prompt + luna.prompt) + Decimal("0.08")
        self.assertEqual(
            with_source._worst_case_question_cost(question, OPUS) - without._worst_case_question_cost(question, OPUS),
            expected,
        )
        self.assertEqual(
            with_source._forecast_worst(question, OPUS, 10000) - without._forecast_worst(question, OPUS, 10000),
            extra_tokens * opus.prompt,
        )
