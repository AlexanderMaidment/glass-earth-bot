"""
The season as settings: which tournaments the bot forecasts and what a
question in each is worth.

Before this, the tournaments came from ids held inside the forecasting-tools
library (the Fall 2026 tournament, Market Pulse 26Q4) and the prize values
from a table in routing.py. On the first day of a new season the bot would
have listed the old tournament, found nothing, and said nothing; and once the
library moved on, the new season's questions would have ranked as low value
behind the daily cap. A new season is now a change of repository variables:

- GLASS_EARTH_SEASON_TOURNAMENT: the bot tournament, by its number or its
  slug (for example spring-futureeval-2027). Default: the library's current
  one.
- GLASS_EARTH_MINIBENCH_TOURNAMENT: MiniBench. Default: the slug minibench,
  which Metaculus moves to the current round.
- GLASS_EARTH_MARKET_PULSE_TOURNAMENT: Market Pulse, by number or slug (for
  example market-pulse-27q1). Default: the library's current one. It joins a
  run only while GLASS_EARTH_MARKET_PULSE is true, as before.
- GLASS_EARTH_MINIBENCH_FULL_VALUE: true while MiniBench is the live test.
  Its questions then count as high value (routing.py), so the reserve kept
  for high-value questions never shuts them out: as low-value questions, 26
  were lost to that rule in one round (measured, loss audit). Default: off.
- GLASS_EARTH_PRIZE_VALUES: prize money per question by tournament slug,
  added to the built-in table. Entries are separated by commas, semicolons
  or new lines; each is slug=amount or slug=pool/questions, in US dollars. A
  slug ending in * matches every slug that starts with it. For example:
      spring-futureeval-2027=50000/350, market-pulse-27q1=7500/65

A value the bot cannot use stops the run before it spends, like every other
setting. The day-1 listing test (python main.py --list-only, or the "Day-1
listing test" workflow) lists each tournament with these settings, calls no
model, posts nothing, and fails unless the season tournament returns open
questions that carry a prize value and the newest of them opened in the last
STALE_AFTER_DAYS days (L6: an older one means the setting most likely still
names last season). SEASON_DAY1.md has the whole day-1 checklist.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Iterable, Mapping, Sequence

SEASON_ENV = "GLASS_EARTH_SEASON_TOURNAMENT"
MINIBENCH_ENV = "GLASS_EARTH_MINIBENCH_TOURNAMENT"
MARKET_PULSE_TOURNAMENT_ENV = "GLASS_EARTH_MARKET_PULSE_TOURNAMENT"
PRIZES_ENV = "GLASS_EARTH_PRIZE_VALUES"
# main.py's switch: Market Pulse joins a tournament run only when true.
MARKET_PULSE_ENV = "GLASS_EARTH_MARKET_PULSE"
# MiniBench questions count as high value while this is true (H1).
MINIBENCH_FULL_VALUE_ENV = "GLASS_EARTH_MINIBENCH_FULL_VALUE"
# Any tournament slug holding this is MiniBench: its round slugs change.
MINIBENCH_MARK = "minibench"

DEFAULT_MINIBENCH = "minibench"
# Prize pool and planned question count, as the tournament pages and the
# FutureEval announcement stated them when read on 2026-11-03 (observed):
# - Fall 2026 FutureEval: US$50,000, 300 to 400 questions (350 used).
# - Market Pulse 26Q4: US$7,500, 65 questions planned.
# - MiniBench: US$1,000 per two-week round of about 60 questions. Its
#   questions sit in a series whose slug changes each round, so they match no
#   entry here and count as low value unless GLASS_EARTH_PRIZE_VALUES names
#   them (minibench*=1000/60).
DEFAULT_PRIZE_PER_QUESTION_USD: dict[str, Decimal] = {
    "fall-futureeval-2026": Decimal(50000) / Decimal(350),
    "market-pulse-26q4": Decimal(7500) / Decimal(65),
}
# Tournament families whose rules allow one forecast per question, and the
# one whose forecasts must be kept up to date. A slug belongs to a family by
# how it starts or what it holds, so next season's slug needs no code change.
MARKET_PULSE_PREFIX = "market-pulse-"
ONE_FORECAST_MARKS = ("futureeval", "minibench", "-aib-")

_SLUG = re.compile(r"[a-z0-9][a-z0-9-]*")
_AMOUNT = re.compile(r"[0-9]+(\.[0-9]+)?")
ZERO = Decimal("0")


class SeasonSettingError(ValueError):
    """A season setting has a value the bot cannot use, so the run stops."""


def _unset(raw: str | None) -> bool:
    # GitHub passes an unset repository variable as an empty string.
    return raw is None or raw.strip() == ""


def tournament_setting(raw: str | None, name: str, default: int | str) -> int | str:
    """A tournament by number or slug, or the default when unset."""
    if _unset(raw):
        return default
    assert raw is not None
    text = raw.strip()
    if re.fullmatch(r"[0-9]+", text):
        number = int(text)
        if number <= 0:
            raise SeasonSettingError(f"{name} must be a tournament's number or slug, but it is {raw!r}.")
        return number
    if _SLUG.fullmatch(text):
        return text
    raise SeasonSettingError(
        f"{name} must be a tournament's number (33121) or its slug in lower case "
        f"(spring-futureeval-2027), but it is {raw!r}. Leave it unset for the default ({default})."
    )


def switch_setting(raw: str | None, name: str) -> bool:
    """A switch: true or false, any case; off when unset."""
    if _unset(raw):
        return False
    assert raw is not None
    text = raw.strip().lower()
    if text in ("true", "false"):
        return text == "true"
    raise SeasonSettingError(f"{name} must be true or false, but it is {raw!r}. Leave it unset for off.")


def _amount(text: str, entry: str) -> Decimal:
    if not _AMOUNT.fullmatch(text):
        raise SeasonSettingError(
            f"{PRIZES_ENV}: {entry!r} needs an amount in US dollars such as 143 or 50000/350."
        )
    try:
        return Decimal(text)
    except InvalidOperation:  # the pattern allows nothing Decimal refuses; kept as a guard
        raise SeasonSettingError(f"{PRIZES_ENV}: {entry!r} is not an amount.") from None


def prize_values_setting(raw: str | None) -> dict[str, Decimal]:
    """The prize per question by slug (or by slug* prefix) from the setting; empty when unset."""
    if _unset(raw):
        return {}
    assert raw is not None
    found: dict[str, Decimal] = {}
    for entry in (part.strip() for part in re.split(r"[,;\n]", raw)):
        if not entry:
            continue
        key, separator, value = (piece.strip() for piece in entry.partition("="))
        slug = key[:-1] if key.endswith("*") else key
        if not separator or not _SLUG.fullmatch(slug):
            raise SeasonSettingError(
                f"{PRIZES_ENV}: {entry!r} must be slug=amount or slug=pool/questions, "
                "for example spring-futureeval-2027=50000/350."
            )
        pool_text, slash, count_text = (piece.strip() for piece in value.partition("/"))
        amount = _amount(pool_text, entry)
        if slash:
            count = _amount(count_text, entry)
            if count <= ZERO:
                raise SeasonSettingError(f"{PRIZES_ENV}: {entry!r} divides by zero questions.")
            amount = amount / count
        if key in found:
            raise SeasonSettingError(f"{PRIZES_ENV}: {key!r} is listed twice.")
        found[key] = amount
    return found


@dataclass(frozen=True)
class Season:
    tournament: int | str
    minibench: int | str
    market_pulse: int | str
    prize_per_question: Mapping[str, Decimal]
    # GLASS_EARTH_MINIBENCH_FULL_VALUE: MiniBench questions count as high
    # value (routing.prize_value_usd).
    minibench_full_value: bool = False

    # ------------------------------------------------------------ targets

    def targets(self, market_pulse_on: bool) -> list[tuple[str, int | str]]:
        """The tournaments a tournament run forecasts, in order of prize value, as (name, id or slug)."""
        found: list[tuple[str, int | str]] = [
            ("FutureEval", self.tournament),
            ("MiniBench", self.minibench),
        ]
        if market_pulse_on:
            found.append(("Market Pulse", self.market_pulse))
        return found

    @staticmethod
    def url_for(target: int | str) -> str:
        return f"https://www.metaculus.com/tournament/{target}/"

    # ------------------------------------------------------------ prize values

    def prize_for(self, tournament_slugs: Iterable[str]) -> Decimal:
        """The largest prize per question among the question's tournaments; zero when none has one."""
        best = ZERO
        for slug in tournament_slugs:
            for key, amount in self.prize_per_question.items():
                matches = slug.startswith(key[:-1]) if key.endswith("*") else slug == key
                if matches and amount > best:
                    best = amount
        return best

    def is_minibench(self, tournament_slugs: Iterable[str]) -> bool:
        """Whether the question is in MiniBench: the season's MiniBench slug, or a round slug."""
        return any(slug == self.minibench or MINIBENCH_MARK in slug for slug in tournament_slugs)

    # ------------------------------------------------------------ re-forecasting

    def _season_slugs(self) -> set[str]:
        return {t for t in (self.tournament, self.minibench) if isinstance(t, str)}

    def forecast_once(self, tournament_slugs: Sequence[str]) -> bool:
        """Whether any of the question's tournaments allows one forecast per question."""
        named = self._season_slugs()
        return any(
            slug in named or any(mark in slug for mark in ONE_FORECAST_MARKS)
            for slug in tournament_slugs
        )

    def is_market_pulse(self, tournament_slugs: Sequence[str]) -> bool:
        return any(
            slug.startswith(MARKET_PULSE_PREFIX) or slug == self.market_pulse
            for slug in tournament_slugs
        )


def season_from_env(environ: Mapping[str, str] | None = None) -> Season:
    """The season from the repository variables, or the defaults. Read on each call: it is cheap."""
    environ = os.environ if environ is None else environ
    # Here, not at the top: the library is heavy, and reforecast.py and
    # routing.py import this module.
    from forecasting_tools import MetaculusClient

    prizes = dict(DEFAULT_PRIZE_PER_QUESTION_USD)
    prizes.update(prize_values_setting(environ.get(PRIZES_ENV)))
    return Season(
        tournament=tournament_setting(
            environ.get(SEASON_ENV), SEASON_ENV, MetaculusClient.CURRENT_AI_COMPETITION_ID
        ),
        minibench=tournament_setting(environ.get(MINIBENCH_ENV), MINIBENCH_ENV, DEFAULT_MINIBENCH),
        market_pulse=tournament_setting(
            environ.get(MARKET_PULSE_TOURNAMENT_ENV),
            MARKET_PULSE_TOURNAMENT_ENV,
            MetaculusClient.CURRENT_MARKET_PULSE_ID,
        ),
        prize_per_question=prizes,
        minibench_full_value=switch_setting(environ.get(MINIBENCH_FULL_VALUE_ENV), MINIBENCH_FULL_VALUE_ENV),
    )


def market_pulse_on(environ: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if environ is None else environ
    return environ.get(MARKET_PULSE_ENV, "").strip().lower() == "true"


def describe(season: Season, pulse_on: bool) -> str:
    """The season in one line, for the run log: ids and slugs only."""
    pulse = f"{season.market_pulse}" if pulse_on else f"{season.market_pulse}, off ({MARKET_PULSE_ENV})"
    full = (
        f" at full value ({MINIBENCH_FULL_VALUE_ENV})" if season.minibench_full_value else ""
    )
    return (
        f"Season: FutureEval {season.tournament} ({SEASON_ENV}), MiniBench {season.minibench}{full}, "
        f"Market Pulse {pulse}; {len(season.prize_per_question)} tournament(s) with a prize value "
        f"({PRIZES_ENV})."
    )


@dataclass(frozen=True)
class ListingLine:
    name: str
    target: int | str
    open_questions: int | None  # None: the listing failed
    with_prize_value: int
    already_forecast: int
    slugs: tuple[str, ...]
    error_kind: str | None = None

    def text(self) -> str:
        if self.open_questions is None:
            return f"Listing {self.name} ({self.target}): FAILED ({self.error_kind})."
        slugs = ", ".join(self.slugs) if self.slugs else "none"
        return (
            f"Listing {self.name} ({self.target}): {self.open_questions} open question(s), "
            f"{self.with_prize_value} with a prize value, {self.already_forecast} already forecast; "
            f"tournament slugs seen: {slugs}."
        )


# The day-1 listing test's check for a past season's tournament (L6): while a
# season runs, new questions open every few days, so a season tournament
# whose newest open question opened longer ago than this most likely belongs
# to last season.
STALE_AFTER_DAYS = 7


def _newest_open_time(questions: Sequence[Any]) -> datetime | None:
    """The latest open time among the questions (a time without a zone is UTC), or None."""
    times = [
        moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
        for moment in (getattr(question, "open_time", None) for question in questions)
        if isinstance(moment, datetime)
    ]
    return max(times) if times else None


def listing_test(
    season: Season,
    list_open: Callable[[int | str], Sequence[Any]],
    *,
    pulse_on: bool,
    error_kind: Callable[[BaseException], str] = lambda error: type(error).__name__,
    now: datetime | None = None,
) -> tuple[list[ListingLine], list[str]]:
    """
    The day-1 listing test: list each tournament once and count. Returns the
    lines and the problems (empty when the test passes). It fails when a
    listing fails, when the season tournament has no open question, when its
    questions carry no prize value, or when its newest open question opened
    more than STALE_AFTER_DAYS before now (L6). MiniBench and Market Pulse may
    be between rounds, so an empty listing there is said and is not a
    failure.
    """
    lines: list[ListingLine] = []
    problems: list[str] = []
    for name, target in season.targets(pulse_on):
        try:
            questions = list(list_open(target))
        except Exception as error:  # the test reports a failed listing; it never raises
            kind = error_kind(error)
            lines.append(ListingLine(name, target, None, 0, 0, (), kind))
            problems.append(f"{name} ({target}) could not be listed ({kind})")
            continue
        slugs: set[str] = set()
        priced = forecast = 0
        for question in questions:
            question_slugs = list(getattr(question, "tournament_slugs", None) or [])
            slugs.update(question_slugs)
            if season.prize_for(question_slugs) > ZERO:
                priced += 1
            if getattr(question, "already_forecasted", False):
                forecast += 1
        lines.append(ListingLine(name, target, len(questions), priced, forecast, tuple(sorted(slugs))))
        if name == "FutureEval":
            if not questions:
                problems.append(
                    f"the season tournament ({target}) has no open question: check {SEASON_ENV}"
                )
            elif priced < len(questions):
                problems.append(
                    f"{len(questions) - priced} of {len(questions)} season questions have no prize value, "
                    f"so they rank as low value behind the daily cap: add their slug to {PRIZES_ENV}"
                )
            newest = _newest_open_time(questions)
            if newest is not None:
                age = (now if now is not None else datetime.now(timezone.utc)) - newest
                if age > timedelta(days=STALE_AFTER_DAYS):
                    problems.append(
                        f"the season tournament's newest open question opened {age.days} days ago, "
                        f"so {SEASON_ENV} may name a past season"
                    )
    return lines, problems
