"""
An optional AskNews source for a question's research (GLASS_EARTH_ASKNEWS,
off by default).

The public bot template researches with AskNews: the latest news and a
search of its news archive, for the question's text. With the switch on, the
same two searches run for each question and their articles follow the
research the bot already does, under their own heading, in the one research
text every forecast of the question reads.

What it must never do:

- Fail or skip a question. Any failure leaves the question with the research
  it already has.
- Switch itself off for later questions. The shadow loop's search_news
  (web_tools.NewsSearch) turns off for the whole UTC day when AskNews
  refuses one question, so every later question goes without. Nothing here
  outlasts a question: a refusal ends the searches of that question only,
  and the next question searches again. The one thing shared between
  questions is the gap between calls, which AskNews's rate limit needs.
  A search not answered within SEARCH_TIMEOUT_S is given up for its
  question, so no search holds the gap's turn from later questions.
- Show its key. The key is read from the environment only
  (ASKNEWS_API_KEY, or ASKNEWS_CLIENT_ID with ASKNEWS_SECRET), kept out of
  every repr, and never logged or printed; a failure is logged by its type
  and status only, since a message could repeat a request.

Each search is booked in the spend log (model asknews/search_news, purpose
asknews) at GLASS_EARTH_ASKNEWS_USD_PER_CALL, US$0 unless set, so the daily
cap counts it at whatever a search costs. A search that gives nothing is
booked at its price too, as "no result", never as a failed model call: the
meter rests a model whose last call failed, and that would leave later
questions without a search. The meter can refuse a search like any call
(the cap); that question then goes without, and the next asks again.

A question's worst case (main.py) counts the articles at their longest
(most_tokens) in what the summary and each forecast read, and the searches
at their price with a second try each (worst_case_usd).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Awaitable, Callable, Mapping

from spend import CHARS_PER_TOKEN_ESTIMATE, ZERO, SpendMeter, amount_setting, money_text

logger = logging.getLogger(__name__)

SWITCH_ENV = "GLASS_EARTH_ASKNEWS"
PRICE_ENV = "GLASS_EARTH_ASKNEWS_USD_PER_CALL"
API_KEY_ENV = "ASKNEWS_API_KEY"
CLIENT_ID_ENV = "ASKNEWS_CLIENT_ID"
SECRET_ENV = "ASKNEWS_SECRET"
# How the spend log names an AskNews search. It is not a model.
MODEL = "asknews/search_news"
PURPOSE = "asknews"
# (m) forecasting-tools' AskNewsSearcher waits this long between calls: the
# free tier allows one call every 10 seconds.
GAP_S = 12.0
# The template's two searches: (strategy, articles).
SEARCHES: tuple[tuple[str, int], ...] = (("latest news", 6), ("news knowledge", 10))
# A search asked too fast (429) gets one more try after the gap.
TRIES = 2
# A question waits at most this long for its turn. With many questions at
# once the queue for the gap grows; one that would wait longer goes without.
MAX_WAIT_S = 120.0
# (e) A search not answered by then is given up for its question, as "no
# result", so it never holds the gap's turn from later questions. The same
# limit as a web search (web_tools.SEARCH_TIMEOUT_S).
SEARCH_TIMEOUT_S = 60.0
MAX_CHARS = 24000
HEADING = "## News articles (AskNews)"
_STATUS_BY_ERROR = {
    "UnauthorizedError": 401,
    "ForbiddenError": 403,
    "RateLimitExceededError": 429,
    "ConcurrencyLimitExceededError": 429,
}


class AskNewsSettingError(ValueError):
    """An AskNews setting the bot cannot use, so the run stops before anything is fetched or spent."""


@dataclass(frozen=True)
class Credentials:
    """AskNews's key, from the environment. Its values are in no repr."""

    api_key: str | None = field(default=None, repr=False)
    client_id: str | None = field(default=None, repr=False)
    secret: str | None = field(default=None, repr=False)

    @property
    def usable(self) -> bool:
        return bool(self.api_key) or bool(self.client_id and self.secret)


def credentials_from_env(environ: Mapping[str, str] | None = None) -> Credentials:
    env = os.environ if environ is None else environ
    return Credentials(
        api_key=(env.get(API_KEY_ENV) or "").strip() or None,
        client_id=(env.get(CLIENT_ID_ENV) or "").strip() or None,
        secret=(env.get(SECRET_ENV) or "").strip() or None,
    )


@dataclass(frozen=True)
class AskNewsSettings:
    on: bool = False
    price_usd: Decimal = ZERO
    # Whether the environment holds a key. With the switch on and no key the
    # source stays off and says so: a missing key must not stop forecasting.
    has_key: bool = False

    def describe(self) -> str:
        """One line for the run log. It holds settings only, never the key."""
        if not self.has_key:
            return (
                f"AskNews source: off. {SWITCH_ENV} is on, but the environment has no AskNews key "
                f"({API_KEY_ENV}, or {CLIENT_ID_ENV} with {SECRET_ENV}), so questions use today's research alone."
            )
        return (
            f"AskNews source: on ({SWITCH_ENV}). Each question's research gets AskNews's articles as well, "
            f"{len(SEARCHES)} searches a question, each booked at US${money_text(self.price_usd)} ({PRICE_ENV})."
        )


def settings_from_env(environ: Mapping[str, str] | None = None) -> AskNewsSettings:
    """GLASS_EARTH_ASKNEWS: true or false, off when unset. The price is read only when it is on."""
    env = os.environ if environ is None else environ
    raw = env.get(SWITCH_ENV)
    # GitHub passes an unset repository variable as an empty string.
    if raw is None or raw.strip() == "" or raw.strip().lower() == "false":
        return AskNewsSettings()
    if raw.strip().lower() != "true":
        raise AskNewsSettingError(f"{SWITCH_ENV} must be true or false, but it is {raw!r}. Leave it unset for off.")
    price = ZERO
    price_raw = env.get(PRICE_ENV)
    if price_raw is not None and price_raw.strip() != "":
        try:
            price = amount_setting(price_raw, PRICE_ENV)
        except ValueError as error:
            raise AskNewsSettingError(str(error)) from error
        if price < ZERO:
            raise AskNewsSettingError(f"{PRICE_ENV} must be zero or more, but it is {price_raw!r}.")
    return AskNewsSettings(on=True, price_usd=price, has_key=credentials_from_env(env).usable)


def most_tokens() -> int:
    """
    The most tokens the articles add to a question's research text, as
    spend.estimate_tokens counts them: the heading and at most MAX_CHARS of
    articles (add_to).
    """
    return -(-(MAX_CHARS + len(HEADING) + 3) // CHARS_PER_TOKEN_ESTIMATE)


def _sdk_for(credentials: Credentials) -> Any:
    """
    AskNews's own client, made as the template's AskNewsSearcher makes it.
    Imported here, so a run with the source off never loads it.
    """
    from asknews_sdk import AsyncAskNewsSDK

    return AsyncAskNewsSDK(
        client_id=credentials.client_id,
        client_secret=credentials.secret,
        api_key=credentials.api_key,
        scopes={"news"},
    )


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _status(error: BaseException) -> int | None:
    item: BaseException | None = error
    while item is not None:
        status = _STATUS_BY_ERROR.get(type(item).__name__)
        if status is None:
            status = getattr(item, "status_code", None)
        if isinstance(status, int):
            return status
        item = item.__cause__
    return None


def format_articles(articles: list[Any], limit: int = MAX_CHARS) -> str:
    """
    The articles as text for the research: title, date, source and summary,
    each address once, nothing from metaculus.com, at most `limit` characters.
    """
    seen: set[str] = set()
    parts: list[str] = []
    size = 0
    for article in articles:
        url = str(_field(article, "article_url") or "")
        if not url or url in seen or "metaculus.com" in url.lower():
            continue
        seen.add(url)
        published = _field(article, "pub_date")
        day = published.date().isoformat() if isinstance(published, datetime) else str(published or "")[:10]
        title = str(_field(article, "eng_title") or _field(article, "title") or "").strip()
        summary = str(_field(article, "summary") or "").strip()
        part = f"**{title}** ({day or 'no date'}, {url})\n{summary}"
        if size + len(part) > limit:
            break
        parts.append(part)
        size += len(part) + 2
    return "\n\n".join(parts)


class AskNewsSource:
    def __init__(
        self,
        *,
        meter: SpendMeter,
        price_usd: Decimal = ZERO,
        credentials: Credentials | None = None,
        sdk_factory: Callable[[Credentials], Any] | None = None,
        timer: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        gap_s: float = GAP_S,
        max_wait_s: float = MAX_WAIT_S,
        timeout_s: float = SEARCH_TIMEOUT_S,
    ) -> None:
        if not isinstance(price_usd, Decimal) or not price_usd.is_finite() or price_usd < ZERO:
            raise ValueError("The price of an AskNews search must be a Decimal amount, zero or more")
        self.timeout_s = timeout_s
        self.meter = meter
        self.price_usd = price_usd
        self._credentials = credentials if credentials is not None else credentials_from_env()
        self._sdk_factory = sdk_factory
        # A client for each event loop: its connections belong to the loop that made them.
        self._sdk: Any = None
        self._sdk_loop: Any = None
        self._timer = timer
        self._sleep = sleep
        self.gap_s = gap_s
        self.max_wait_s = max_wait_s
        # Shared between questions: only the spacing of calls. Never a switch.
        self._gate: asyncio.Lock | None = None
        self._gate_loop: Any = None
        self._last_end: float | None = None
        self._queued = 0

    def __repr__(self) -> str:
        return f"AskNewsSource(price_usd={self.price_usd})"

    @property
    def worst_case_usd(self) -> Decimal:
        """The most one question's searches can book: each search at its price, with its second try."""
        return self.price_usd * len(SEARCHES) * TRIES

    def _now(self) -> float:
        return self._timer() if self._timer is not None else asyncio.get_running_loop().time()

    async def add_to(self, research: str, query: str) -> str:
        """The research with AskNews's articles after it, or the research as it was. Never raises an error."""
        try:
            articles = await self.articles_for(query)
        except Exception as error:
            # The type only. This question goes on; the next one asks again.
            logger.warning(f"AskNews: no articles for this question ({type(error).__name__})")
            return research
        if not articles:
            return research
        return f"{research}\n\n{HEADING}\n{articles}"

    async def articles_for(self, query: str) -> str:
        """The articles of this question's searches. A search that fails ends this question's searches only."""
        found: list[Any] = []
        for strategy, n_articles in SEARCHES:
            hits = await self._search(query, strategy, n_articles)
            if hits is None:
                break
            found.extend(hits)
        return format_articles(found)

    async def _search(self, query: str, strategy: str, n_articles: int) -> list[Any] | None:
        """One search in its turn, the gap after the last one. None when it gave nothing for this question."""
        loop = asyncio.get_running_loop()
        if self._gate is None or self._gate_loop is not loop:
            # A run forecasts each tournament in its own event loop, and a lock belongs to one.
            self._gate, self._gate_loop = asyncio.Lock(), loop
        # Each call ahead takes about the gap. A question that would wait too long goes without.
        if self._queued * self.gap_s > self.max_wait_s:
            logger.info("AskNews: the queue is too long, so this question goes without its articles")
            return None
        self._queued += 1
        try:
            async with self._gate:
                return await self._search_in_turn(query, strategy, n_articles)
        finally:
            self._queued -= 1

    async def _search_in_turn(self, query: str, strategy: str, n_articles: int) -> list[Any] | None:
        loop = asyncio.get_running_loop()
        for attempt in range(1, TRIES + 1):
            if self._last_end is not None:
                # Never more than the gap: a new event loop's clock can start again at 0.
                wait = min(self.gap_s, self.gap_s - (self._now() - self._last_end))
                if wait > 0:
                    await self._sleep(wait)
            try:
                reservation = self.meter.reserve_call(self.price_usd, MODEL, PURPOSE)
            except Exception as error:
                logger.info(f"AskNews: the meter refused this search ({type(error).__name__})")
                return None
            try:
                if self._sdk is None or self._sdk_loop is not loop:
                    # Looked up when first needed, not when the source is made.
                    factory = self._sdk_factory or _sdk_for
                    self._sdk, self._sdk_loop = factory(self._credentials), loop
                response = await asyncio.wait_for(
                    self._sdk.news.search_news(
                        query=query,
                        n_articles=n_articles,
                        return_type="dicts",
                        strategy=strategy,
                        bad_domain_url=["metaculus.com"],
                    ),
                    timeout=self.timeout_s,
                )
            except BaseException as error:
                # At its price, as "no result": never a failed call, which the meter could rest the source for.
                self.meter.settle_at_price(reservation, self.price_usd, outcome=f"no result ({type(error).__name__})")
                self._last_end = self._now()
                if not isinstance(error, Exception):
                    raise
                status = _status(error)
                if status == 429 and attempt < TRIES:
                    # Asked too fast: once more after the gap, then leave it for this question.
                    continue
                logger.warning(f"AskNews: a search failed for this question ({type(error).__name__}, status {status})")
                return None
            self.meter.settle_at_price(reservation, self.price_usd)
            self._last_end = self._now()
            return list(_field(response, "as_dicts") or [])
        return None


def build(settings: AskNewsSettings, meter: SpendMeter) -> AskNewsSource | None:
    """The source for a run, or None when it is off or the environment has no key."""
    if not settings.on or not settings.has_key:
        return None
    # GAP_S is read now, not when the class was made, so a test can set it.
    return AskNewsSource(meter=meter, price_usd=settings.price_usd, gap_s=GAP_S)
